"""Copy of an export (scripts/export_topn_v31.py) whose cands.parquet carries extra per-identity feature columns, so
a new candidate feature can be measured with scripts/ltr_union_cv.py against the production features on the same
rows and folds. The other files of the export are symlinked. Optionally writes a features.json = an existing one plus
the new columns.

  augment_export.py --topn runs/2248346/topn --side runs/X/np_side.parquet --out runs/X/v31/topn \
      [--zero lotus_org,lotus_ref,lotus_trip] [--on seed,molecule_id,smiles --variant v31] [--features-in A/features.json --features-out runs/X/features.json]

--zero: columns whose missing value means 0 (counts); the others stay NaN. Refuses to overwrite."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def augment(cands: pd.DataFrame, side: pd.DataFrame, zero=(), on=('ident',)) -> pd.DataFrame:
    """Left join on the key columns `on` (default: the identity); the row count and order of `cands` are kept."""
    on = list(on)
    new = [c for c in side.columns if c not in on]
    clash = [c for c in new if c in cands.columns]
    if clash:
        raise ValueError(f'columns already in the export: {clash}')
    if side.duplicated(on).any():
        raise ValueError('side table has duplicated keys')
    out = cands.merge(side, on=on, how='left', sort=False)
    assert len(out) == len(cands)
    for c in zero:
        out[c] = out[c].fillna(0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--side', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--zero', default='')
    ap.add_argument('--on', default='ident', help='key columns of the join, comma separated')
    ap.add_argument('--variant', default=None, help='keep only the side rows of this variant (and drop the column)')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--mask-where', default=None, help='export column; where it is true the new columns are blanked')
    ap.add_argument('--features-in', default=None)
    ap.add_argument('--features-out', default=None)
    args = ap.parse_args()
    src, out = Path(args.topn).resolve(), Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    side = pd.read_parquet(args.side)
    if args.variant is not None:
        side = side[side['variant'] == args.variant].drop(columns=['variant'])
    on = [c for c in args.on.split(',') if c]
    zero = [c for c in args.zero.split(',') if c]
    cands = pd.read_parquet(src / 'cands.parquet')
    if 'ik14' in on and 'ik14' not in cands.columns:      # the key the pool carries at inference
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
        from multiprocessing import Pool
        from casmi.metric import std_ik14
        uniq = cands['smiles'].dropna().unique().tolist()
        with Pool(args.workers) as pool:
            cands['ik14'] = cands['smiles'].map(dict(zip(uniq, pool.map(std_ik14, uniq, chunksize=5000))))
    cands = augment(cands, side, zero, on)
    if args.mask_where:                       # e.g. is_generated: a harness truth that was removed from the pool is
        hide = cands[args.mask_where].fillna(0).astype(bool).to_numpy()   # still "known" to an identity-keyed table
        for c in [c for c in side.columns if c not in on]:
            cands.loc[hide, c] = float('nan')   # inference: rows outside the pool carry no table value at all
        print(f'masked on {args.mask_where}: {int(hide.sum())} rows', flush=True)
    out.mkdir(parents=True)
    cands.to_parquet(out / 'cands.parquet', index=False)
    for f in src.iterdir():
        if f.name != 'cands.parquet':
            (out / f.name).symlink_to(f)
    new = [c for c in side.columns if c not in on]
    print(f'{out}: {len(cands)} rows; non-missing share ' + ', '.join(f'{c} {cands[c].notna().mean():.3f}' for c in new)
          + '; truth rows: ' + ', '.join(f'{c} {cands.loc[cands["is_truth"].astype(bool), c].notna().mean():.3f}' for c in new),
          flush=True)
    if args.features_out:
        fo = Path(args.features_out)
        if not fo.exists():
            feats = json.loads(Path(args.features_in).read_text())
            feats['features'] = feats['features'] + [c for c in new if c not in feats['features']]
            fo.write_text(json.dumps(feats, indent=1))


if __name__ == '__main__':
    main()
