"""Offline value of a new per-candidate signal: fuse it with the ranker score of an exported top-N and measure
MRR@25 per class, always without the library prefix.

  signal_fusion_eval.py --topn runs/<id>/topn --signal runs/<job>/aprior.parquet --cols ap_pos ap_full \
      [--base-scores runs/x/oof.parquet] [--lams 0.1 0.25 0.5 1.0] --out reports/x.json

The signal file has one row per (seed, molecule_id, base_rank). Variants per column and lambda:
  free   z(base) + lam * z(signal) over the molecule's rows with a signal (casmi.atlas.fuse), whole list re-ordered
  lock1  the same, but the base ranker's first row stays first (leader-safe composition)
plus `alone`: the signal alone among the rows that have it (ties by base rank). --base-scores replaces the export's
scores by out-of-fold ones (ltr_offline_cv.py --dump-oof) when the exported ranker was trained on these molecules.
Paired cluster bootstrap against the base, clusters = truth identity."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.aprior import lock_top1  # noqa: E402
from casmi.atlas import fuse  # noqa: E402
from casmi.validation import CLASS_KEYS_V31, paired_bootstrap  # noqa: E402
from ltr_offline_cv import list_rr  # noqa: E402


def order_rr(idents, order, truth) -> float:
    seq = [idents[i] for i in order]
    return list_rr([], seq, -np.arange(len(seq), dtype=float), truth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--signal', required=True)
    ap.add_argument('--cols', nargs='+', required=True)
    ap.add_argument('--base-scores', default=None)
    ap.add_argument('--lams', type=float, nargs='+', default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    d = Path(args.topn)
    mols = pd.read_parquet(d / 'molecules.parquet')[['seed', 'molecule_id', 'cls', 'truth']]
    cands = pd.read_parquet(d / 'cands.parquet', columns=['seed', 'molecule_id', 'ident', 'base_score', 'base_rank'])
    sig = pd.read_parquet(args.signal)
    cands = cands.merge(sig, on=['seed', 'molecule_id', 'base_rank'], how='inner').merge(mols, on=['seed', 'molecule_id'])
    if args.base_scores:
        cands = cands.merge(pd.read_parquet(args.base_scores), on=['seed', 'molecule_id', 'base_rank'], how='left')
        cands['base_score'] = cands['cv'].fillna(cands['cv'].min() - 1.0)
    print(f'{cands.groupby(["seed", "molecule_id"]).ngroups} molecules, {len(cands)} rows', flush=True)
    rr, cname, cluster = {}, {}, {}
    for (seed, mid), g in cands.groupby(['seed', 'molecule_id'], sort=False):
        g = g.sort_values('base_rank', kind='stable')
        key, truth, ids = f'{seed}:{mid}', g['truth'].iat[0], g['ident'].tolist()
        base = g['base_score'].to_numpy(float)
        v = {'base': list_rr([], ids, base, truth)}
        for c in args.cols:
            s = g[c].to_numpy(float)
            has = np.isfinite(s)
            idx = np.flatnonzero(has)
            v[f'{c}|alone'] = list_rr([], [ids[i] for i in idx], s[idx], truth) if len(idx) else 0.0
            for lam in args.lams:
                f = fuse(base, s, has, lam)
                v[f'{c}|free@{lam}'] = list_rr([], ids, f, truth)
                v[f'{c}|lock1@{lam}'] = order_rr(ids, lock_top1(base, f), truth)
        rr[key], cname[key], cluster[key] = v, CLASS_KEYS_V31.get(int(g['cls'].iat[0]), str(g['cls'].iat[0])), truth or key
    variants = [v for v in next(iter(rr.values())) if v != 'base']
    res = {'topn': str(d), 'signal': args.signal, 'base_scores': args.base_scores, 'by_class': {}}
    for c in sorted(set(cname.values())):
        keys = [k for k in rr if cname[k] == c]
        a = {k: rr[k]['base'] for k in keys}
        r = {'n': len(keys), 'base': float(np.mean(list(a.values())))}
        print(f'== class {c} (n={len(keys)}): base {r["base"]:.4f}')
        for v in variants:
            b = {k: rr[k][v] for k in keys}
            r[v] = {'mrr': float(np.mean(list(b.values()))), **paired_bootstrap(a, b, clusters=cluster)}
            x = r[v]
            print(f'   {v:<22} {x["mrr"]:.4f}  {x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}]')
        res['by_class'][c] = r
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
