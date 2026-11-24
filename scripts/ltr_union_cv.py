"""Grouped CV of the ranker over SEVERAL dumped exports (export_topn_v31.py --dump-cols <all model features>), e.g.
the v2h holdouts (what the packaged ranker is trained on: popular class-2 truths) and the v3.1 holdouts (the
realistic mix), to decide the training mix of the next ranker with every class out of fold, c2 popular included.

  ltr_union_cv.py --topn v2h=runs/A/topn v31=runs/B/topn --model-features <features.json> \
      [--train-classes v2h:c1,v2h:c2,v2h:c3,v2h:c2b] [--drop f1,f2] --out reports/ltr_union_<tag>.json

Folds are by truth identity over everything (the class-1 molecules are the same in both families, so they share a
fold). For each fold a LambdaRank (fixed rounds) is trained on the rows of the other folds whose class is in
--train-classes (default: all) and scores the held-out rows. Per class (family:class): MRR of base (the export's
ranker with the library prefix), base_none, cv (out-of-fold ranker with the prefix) and cv_none, and the paired
cluster bootstrap of cv_none against cv_ref (see --ref) when given, else against base."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.validation import CLASS_KEYS_V31, paired_bootstrap  # noqa: E402
from ltr_offline_cv import list_rr  # noqa: E402


def load(specs):
    parts = []
    for spec in specs:
        fam, _, d = spec.partition('=')
        d = Path(d)
        mols = pd.read_parquet(d / 'molecules.parquet')[['seed', 'molecule_id', 'cls', 'truth', 'first']]
        df = pd.read_parquet(d / 'cands.parquet').merge(mols, on=['seed', 'molecule_id'], how='left')
        df['variant'] = fam
        df['cname'] = fam + ':' + df['cls'].map(lambda c: CLASS_KEYS_V31.get(int(c), str(c)))
        parts.append(df)
        print(f'{fam}: {len(mols)} molecules, {len(df)} rows', flush=True)
    df = pd.concat(parts, ignore_index=True)
    df['label'] = df['is_truth'].astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', nargs='+', required=True)
    ap.add_argument('--model-features', required=True)
    ap.add_argument('--train-classes', default='')
    ap.add_argument('--drop', default='')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--rounds', type=int, default=250)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--ref', default=None, help='a previous output of this script: per-molecule cv_none to pair against')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    from casmi.ltr import group_kfold, train_lambdarank
    df = load(args.topn)
    drop = {c for c in args.drop.split(',') if c}
    feats = [f for f in json.loads(Path(args.model_features).read_text())['features'] if f in df.columns and f not in drop]
    keep = {c for c in args.train_classes.split(',') if c} or set(df['cname'].unique())
    trainable = df['cname'].isin(keep).to_numpy()
    fold = group_kfold(df['truth'].fillna('?').to_numpy(), args.folds, args.seed)
    df['cv'] = np.nan
    for f in range(args.folds):
        tr = (fold != f) & trainable
        booster = train_lambdarank(df[tr], feats, seed=args.seed, num_threads=args.threads,
                                   es_key=df.loc[tr, 'truth'].to_numpy(), num_rounds=args.rounds)
        te = fold == f
        df.loc[te, 'cv'] = booster.predict(df.loc[te, feats].to_numpy(float), num_threads=args.threads)
        print(f'  fold {f}: {int(tr.sum())} train rows', flush=True)
    rr, cname, cluster = {}, {}, {}
    for (fam, seed, mid), g in df.groupby(['variant', 'seed', 'molecule_id'], sort=False):
        key = f'{fam}:{seed}:{mid}'
        first, truth, ids = json.loads(g['first'].iat[0]), g['truth'].iat[0], g['ident'].tolist()
        base, cv = g['base_score'].to_numpy(float), g['cv'].to_numpy(float)
        rr[key] = {'base': list_rr(first, ids, base, truth), 'base_none': list_rr([], ids, base, truth),
                   'cv': list_rr(first, ids, cv, truth), 'cv_none': list_rr([], ids, cv, truth)}
        cname[key], cluster[key] = g['cname'].iat[0], truth or key
    ref = json.loads(Path(args.ref).read_text())['rr'] if args.ref else None
    res = {'topn': args.topn, 'train_classes': sorted(keep), 'dropped': sorted(drop), 'features': len(feats),
           'by_class': {}, 'rr': {k: v['cv_none'] for k, v in rr.items()}}
    for c in sorted(set(cname.values())):
        keys = [k for k in rr if cname[k] == c]
        r = {'n': len(keys), 'trained_on': c in keep, **{v: float(np.mean([rr[k][v] for k in keys]))
                                                        for v in ('base', 'base_none', 'cv', 'cv_none')}}
        r['cv_none_vs_base'] = paired_bootstrap({k: rr[k]['base'] for k in keys}, {k: rr[k]['cv_none'] for k in keys},
                                                clusters=cluster)
        if ref is not None:
            r['cv_none_vs_ref'] = paired_bootstrap({k: ref[k] for k in keys if k in ref},
                                                   {k: rr[k]['cv_none'] for k in keys if k in ref}, clusters=cluster)
        res['by_class'][c] = r
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print(f'{"class":<12} {"n":>5} {"base":>7} {"b_none":>7} {"cv":>7} {"cv_none":>8}  cv_none vs ' + ('ref' if ref else 'base'))
    for c, r in res['by_class'].items():
        x = r.get('cv_none_vs_ref', r['cv_none_vs_base'])
        print(f'{c:<12} {r["n"]:>5} {r["base"]:>7.4f} {r["base_none"]:>7.4f} {r["cv"]:>7.4f} {r["cv_none"]:>8.4f}  '
              f'{x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}]' + ('' if r['trained_on'] else '  (not in training)'))


if __name__ == '__main__':
    main()
