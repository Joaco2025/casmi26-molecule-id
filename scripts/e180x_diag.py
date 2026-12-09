"""E180X diagnostic: how many of our rank-1 answers are synthetic screening structures whose only spectral source in
train is a synthetic library (enveda-180 and similar) and that are not in COCONUT, and what the harness says if those
candidates are sent to the bottom of each list (rank 1 free, or rank 1 locked).

  e180x_diag.py --scores runs/2250563/oof.parquet --library data/artifacts/library \
      --candidates data/artifacts/candidates.parquet --out reports/lessons/e180x_diag_<job>.json

Reads OOF engine-1 scores (columns variant, seed, molecule_id, cname, ident, smiles, truth, cv). Writes nothing else.
Note: c2'' truths are enveda-180 structures by construction, so the rule must hurt there; np2 is the NP proxy."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.metric import std_ik14  # noqa: E402

SYNTHETIC_LIBS = ('enveda-180', 'enveda_180', 'pluskal_ms2', 'drug_plus')


def demote(flags, lock_first: bool) -> np.ndarray:
    """Permutation of a ranked list (index order) with flagged items moved to the end, stable otherwise.
    With lock_first, position 0 stays where it is."""
    flags = np.asarray(flags, bool)
    idx = np.arange(len(flags))
    head, rest = (idx[:1], idx[1:]) if lock_first else (idx[:0], idx)
    return np.concatenate([head, rest[~flags[rest]], rest[flags[rest]]])


def rr(order_ident, truth_ident, k: int = 25) -> float:
    for r, i in enumerate(order_ident[:k]):
        if i == truth_ident:
            return 1.0 / (r + 1)
    return 0.0


def synthetic_only(lib_meta: pd.DataFrame, synth: tuple) -> set:
    """Identities whose every library row comes from a synthetic library."""
    is_syn = lib_meta['ingest_lib'].str.lower().isin([s.lower() for s in synth])
    g = is_syn.groupby(lib_meta['ik']).all()
    return set(g.index[g.to_numpy()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--library', required=True)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--top', type=int, default=25)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    meta = pd.read_parquet(Path(args.library) / 'meta.parquet', columns=['ik', 'ingest_lib'])
    lib_counts = meta['ingest_lib'].value_counts().to_dict()
    syn = synthetic_only(meta, SYNTHETIC_LIBS)
    print(f'library rows by ingest_lib: {lib_counts}; synthetic-only identities: {len(syn):,}', flush=True)

    df = pd.read_parquet(args.scores, columns=['variant', 'seed', 'molecule_id', 'cname', 'ident', 'smiles', 'truth',
                                               'cv'])
    df = df.sort_values(['variant', 'seed', 'molecule_id', 'cv'], ascending=[True, True, True, False], kind='stable')
    df = df.groupby(['variant', 'seed', 'molecule_id'], sort=False).head(args.top).reset_index(drop=True)
    smi = df['smiles'].drop_duplicates()
    std = dict(zip(smi, map(std_ik14, smi)))
    df['ik14_std'] = df['smiles'].map(std)
    want, coco = set(df['ik14_std'].dropna()), set()
    for b in pq.ParquetFile(args.candidates).iter_batches(columns=['ik14', 'in_coconut'], batch_size=2_000_000):
        d = b.to_pandas()
        coco.update(d.loc[d['in_coconut'] & d['ik14'].isin(want), 'ik14'])
    df['flag'] = df['ident'].isin(syn) & ~df['ik14_std'].isin(coco)

    rows = []
    for (v, s, m), g in df.groupby(['variant', 'seed', 'molecule_id'], sort=False):
        ids, fl = g['ident'].to_numpy(), g['flag'].to_numpy()
        truth = g['truth'].iat[0]
        t_flag = bool(fl[ids == truth].any()) if (ids == truth).any() else None
        rows.append({'variant': v, 'cname': g['cname'].iat[0], 'top1_flag': bool(fl[0]), 'truth_flag': t_flag,
                     'rr_base': rr(ids, truth), 'rr_free': rr(ids[demote(fl, False)], truth),
                     'rr_lock': rr(ids[demote(fl, True)], truth)})
    r = pd.DataFrame(rows)
    rep = {'scores': args.scores, 'synthetic_libs': SYNTHETIC_LIBS, 'library_rows_by_ingest_lib': lib_counts,
           'synthetic_only_identities': len(syn), 'by_class': {}}
    rng = np.random.default_rng(0)
    for (v, c), g in r.groupby(['variant', 'cname']):
        d_free, d_lock = (g['rr_free'] - g['rr_base']).to_numpy(), (g['rr_lock'] - g['rr_base']).to_numpy()
        boot = rng.integers(0, len(g), (2000, len(g)))
        ci = {k: [float(np.quantile(x[boot].mean(1), 0.025)), float(np.quantile(x[boot].mean(1), 0.975))]
              for k, x in (('free', d_free), ('lock', d_lock))}
        tf = g['truth_flag'].dropna()
        rep['by_class'][f'{v}/{c}'] = {
            'n': int(len(g)), 'top1_synthetic_only': float(g['top1_flag'].mean()),
            'truth_in_list': int(len(tf)), 'truth_synthetic_only': float(tf.mean()) if len(tf) else None,
            'mrr_base': float(g['rr_base'].mean()), 'delta_free': float(d_free.mean()), 'ci_free': ci['free'],
            'delta_lock': float(d_lock.mean()), 'ci_lock': ci['lock']}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    for k, x in rep['by_class'].items():
        print(f"{k:28s} n={x['n']:5d} top1_syn={x['top1_synthetic_only']:.3f} truth_syn={x['truth_synthetic_only']} "
              f"mrr={x['mrr_base']:.3f} free {x['delta_free']:+.4f} {x['ci_free']} lock {x['delta_lock']:+.4f} "
              f"{x['ci_lock']}", flush=True)
    print(json.dumps(Counter(r['cname']).most_common()), flush=True)


if __name__ == '__main__':
    main()
