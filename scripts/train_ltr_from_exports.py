"""Final ranker trained on every scored row of one or more dumped exports (export_topn_v31.py --dump-cols <all model
features>): the rows are exactly what inference scores (selection + generated candidates, fragment features of the
first-stage top-N), the label is is_truth and the groups are (family, seed, molecule).

  train_ltr_from_exports.py --topn v2h=runs/A/topn v31=runs/B/topn --like data/artifacts/<packaged model> \
      --rounds 500 --prior '{"prefix": "none"}' --out data/artifacts/<new model dir>

--like is the packaged model whose features, k and companion files (frag.json, gen.json, select.json, judge.json,
topn_ranker/) the new model keeps: the companions are hard-linked, model.txt and features.json are new, prior.json
is written from --prior (omitted when empty). The mix and the number of rounds are chosen beforehand with
scripts/ltr_union_cv.py (out of fold); this script only fits the chosen configuration on everything. Refuses an
existing --out; never writes into --like."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def link_companions(src, dst, skip=('model.txt', 'features.json', 'prior.json')) -> list:
    """Hard-link every file of `src` (recursively) into `dst`, except the top-level names in `skip`. Returns the
    relative paths linked. Raises FileExistsError if a target already exists (nothing is ever overwritten)."""
    src, dst, done = Path(src), Path(dst), []
    for p in sorted(src.rglob('*')):
        rel = p.relative_to(src)
        if p.is_dir() or (len(rel.parts) == 1 and rel.name in skip):
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(p, target)                                     # FileExistsError if it is already there
        done.append(str(rel))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', nargs='+', required=True)
    ap.add_argument('--like', required=True)
    ap.add_argument('--train-classes', default='')
    ap.add_argument('--rounds', type=int, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--prior', default='')
    ap.add_argument('--side', default=None, help='side table (ik14 + feature columns; casmi.sidefeat): its columns '
                    'are added to the features (the exports must carry them) and it is written into the model dir')
    ap.add_argument('--side-zero', default='', help='side columns whose missing value is 0')
    ap.add_argument('--drop-libhit-decoys', default='', help='fam:class,... drop the non-truth rows with a library hit '
                    'of cosine >= --decoy-min-cos of these classes from training (ltr_union_cv.libhit_decoy_mask)')
    ap.add_argument('--decoy-min-cos', type=float, default=0.8)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out, like = Path(args.out), Path(args.like)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    prior = json.loads(args.prior) if args.prior else None
    from casmi.ltr import LTR_PARAMS, LTRModel, train_lambdarank
    from ltr_union_cv import load
    meta = json.loads((like / 'features.json').read_text())
    df = load(args.topn)
    feats = list(meta['features'])
    side = None
    if args.side:
        import pandas as pd
        side = pd.read_parquet(args.side)
        feats += [c for c in side.columns if c != 'ik14' and c not in feats]
    missing = [f for f in feats if f not in df.columns]
    if missing:
        sys.exit(f'features missing in the exports: {missing}')
    keep = {c for c in args.train_classes.split(',') if c} or set(df['cname'].unique())
    tr = df[df['cname'].isin(keep)]
    decoy_classes = [c for c in args.drop_libhit_decoys.split(',') if c]
    if decoy_classes:
        from ltr_union_cv import libhit_decoy_mask
        dm = libhit_decoy_mask(tr['lib_cos'], tr['label'], tr['cname'], set(decoy_classes), args.decoy_min_cos)
        print(f'library-hit decoys (lib_cos >= {args.decoy_min_cos}) of {decoy_classes} dropped: {int(dm.sum())} rows',
              flush=True)
        tr = tr[~dm]
    print(f'{len(tr)} rows, {tr.groupby(["variant", "seed", "molecule_id"]).ngroups} molecules, classes '
          f'{sorted(keep)}, {len(feats)} features, {args.rounds} rounds', flush=True)
    booster = train_lambdarank(tr, feats, params=LTR_PARAMS, seed=args.seed, num_threads=args.threads,
                               num_rounds=args.rounds)
    out.mkdir(parents=True)
    LTRModel(booster, feats, meta['k']).save(out, train_variant='exports:' + '+'.join(sorted(keep)),
                                             weights=meta.get('weights'), tau=meta.get('tau'),
                                             analogs=meta.get('analogs'), params={'num_rounds': args.rounds})
    linked = link_companions(like, out, skip=('model.txt', 'features.json', 'prior.json', 'side.parquet', 'side.json'))
    if side is not None:
        side.to_parquet(out / 'side.parquet', index=False)
        (out / 'side.json').write_text(json.dumps({'zero': [c for c in args.side_zero.split(',') if c], 'key': 'ik14',
                                                   'source': str(args.side)}) + '\n')
    if prior:
        (out / 'prior.json').write_text(json.dumps(prior) + '\n')
    (out / 'train_from_exports.json').write_text(json.dumps(
        {'topn': args.topn, 'like': str(like), 'train_classes': sorted(keep), 'rounds': args.rounds,
         'seed': args.seed, 'rows': int(len(tr)), 'drop_libhit_decoys': decoy_classes,
         'decoy_min_cos': args.decoy_min_cos if decoy_classes else None, 'trees': booster.num_trees(), 'linked': linked, 'prior': prior},
        indent=1))
    print(f'saved {out}: {booster.num_trees()} trees; linked {linked}; prior {prior}', flush=True)


if __name__ == '__main__':
    main()
