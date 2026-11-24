"""Train a LambdaRank on the dumped rows of one export and apply it to another export (both made by
export_topn_v31.py --dump-cols <all model features>): how does a ranker with a chosen feature set / row set /
class mix do on a panel it never saw?

  ltr_transfer.py --train-topn runs/A/topn --apply-topn runs/B/topn --model-features <features.json> \
      --train-cls 3,5 --rows np --drop pop,log_nsid,log_npmid,pop_rel,rule_score,rule_rank --out reports/x.json

--rows np keeps only the natural-product channel (COCONUT members + generated rows) in training and in the applied
lists (the other rows are dropped from the list, i.e. the channel is evaluated on its own). Truth identities of the
applied panel are removed from the training groups. Reports MRR of the applied panel with and without the library
prefix, next to the base scores on the same rows."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.validation import CLASS_KEYS_V31  # noqa: E402
from ltr_offline_cv import list_rr  # noqa: E402


def load(topn, rows):
    d = Path(topn)
    mols = pd.read_parquet(d / 'molecules.parquet')
    df = pd.read_parquet(d / 'cands.parquet').merge(mols[['seed', 'molecule_id', 'cls', 'truth', 'first']],
                                                    on=['seed', 'molecule_id'], how='left')
    if rows == 'np':
        df = df[(np.nan_to_num(df['in_coconut'].to_numpy(float)) > 0) | (df['is_generated'].to_numpy() > 0)]
    df = df.reset_index(drop=True)
    df['label'] = df['is_truth'].astype(int)
    df['variant'] = 'x'
    return mols, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-topn', required=True)
    ap.add_argument('--apply-topn', required=True)
    ap.add_argument('--model-features', required=True)
    ap.add_argument('--train-cls', default='3,5')
    ap.add_argument('--rows', choices=['all', 'np'], default='all')
    ap.add_argument('--drop', default='')
    ap.add_argument('--rounds', type=int, default=250)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    from casmi.ltr import train_lambdarank
    _, tr = load(args.train_topn, args.rows)
    mols, ap_df = load(args.apply_topn, args.rows)
    drop = {c for c in args.drop.split(',') if c}
    feats = [f for f in json.loads(Path(args.model_features).read_text())['features']
             if f in tr.columns and f in ap_df.columns and f not in drop]
    held = set(mols['truth'].dropna())
    tr = tr[tr['cls'].isin([int(c) for c in args.train_cls.split(',')]) & ~tr['truth'].isin(held)]
    print(f'train rows {len(tr)} ({tr.groupby(["seed", "molecule_id"]).ngroups} groups), apply rows {len(ap_df)}, '
          f'{len(feats)} features, dropped {sorted(drop)}', flush=True)
    booster = train_lambdarank(tr, feats, num_threads=args.threads, es_key=tr['truth'].to_numpy(), num_rounds=args.rounds)
    ap_df['new'] = booster.predict(ap_df[feats].to_numpy(float), num_threads=args.threads)
    imp = sorted(zip(booster.feature_importance('gain'), feats), reverse=True)[:12]
    rr = {}
    for (seed, mid), g in ap_df.groupby(['seed', 'molecule_id'], sort=False):
        first, truth, ids = json.loads(g['first'].iat[0]), g['truth'].iat[0], g['ident'].tolist()
        rr[(seed, mid)] = {'cls': int(g['cls'].iat[0]),
                           'base': list_rr(first, ids, g['base_score'].to_numpy(float), truth),
                           'base_none': list_rr([], ids, g['base_score'].to_numpy(float), truth),
                           'new': list_rr(first, ids, g['new'].to_numpy(float), truth),
                           'new_none': list_rr([], ids, g['new'].to_numpy(float), truth)}
    res = {'train': args.train_topn, 'apply': args.apply_topn, 'rows': args.rows, 'train_cls': args.train_cls,
           'dropped': sorted(drop), 'n_molecules': int(len(mols)), 'top_gain': [(f, float(g)) for g, f in imp], 'by_class': {}}
    for c in sorted({v['cls'] for v in rr.values()}):
        n = int((mols['cls'] == c).sum())     # molecules without any row in the channel count as 0
        res['by_class'][CLASS_KEYS_V31.get(c, str(c))] = {
            'n': n, **{k: float(sum(v[k] for v in rr.values() if v['cls'] == c) / max(n, 1))
                       for k in ('base', 'base_none', 'new', 'new_none')}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res['by_class'], indent=1))
    print('top gain:', ', '.join(f'{f}' for _, f in imp))


if __name__ == '__main__':
    main()
