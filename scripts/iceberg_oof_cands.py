"""Candidate rows of the production ranker's out-of-fold order, for scripts/iceberg_score.py (K beyond the export's 50).

The ICEBERG scores of the harness (jobs 2250580, 2250583) cover the first 50 rows of the *export's* order, which is an
older ranker: only 0.446 of the production OOF head is scored. This writes, per molecule of one variant of an
ltr_union_cv.py --dump-scores parquet, the rows whose OOF rank (by `cv`, descending) is in [lo, hi) and that no given
scores parquet already attempted, as a `cands.parquet` (seed, molecule_id, smiles, base_rank = OOF rank) next to a
link to the export's `spectra.parquet`. ICEBERG scores each candidate on its own, so scores of a subset are the
scores of the full list.

  iceberg_oof_cands.py --scores runs/2250563/oof.parquet --variant v31 --spectra runs/2248346/topn/spectra.parquet \
      --lo 0 --hi 100 --skip runs/2250580/iceberg/scores.parquet --out runs/X/cands_v31_0_100"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ['seed', 'molecule_id', 'smiles']


def attempted_keys(frames) -> set:
    """(seed, molecule_id, smiles) of every row of the given score tables, scored or not (NaN means ICEBERG cannot)."""
    out = set()
    for f in frames:
        out.update(zip(f['seed'], f['molecule_id'], f['smiles']))
    return out


def select_rows(oof: pd.DataFrame, variant: str, lo: int, hi: int, attempted: set) -> pd.DataFrame:
    """Rows of `variant` with OOF rank in [lo, hi) not in `attempted`, ranked by cv (descending, stable)."""
    d = oof[oof['variant'] == variant]
    d = d.sort_values(['seed', 'molecule_id', 'cv'], ascending=[True, True, False], kind='stable')
    d = d.assign(base_rank=d.groupby(['seed', 'molecule_id'], sort=False).cumcount())
    d = d[(d['base_rank'] >= lo) & (d['base_rank'] < hi)]
    if attempted:
        keep = [k not in attempted for k in zip(d['seed'], d['molecule_id'], d['smiles'])]
        d = d[np.asarray(keep, bool)]
    return d[['seed', 'molecule_id', 'smiles', 'base_rank']].reset_index(drop=True)


def merge_scores(frames) -> pd.DataFrame:
    """One row per (seed, molecule_id, smiles): the first table with a finite ice_ent wins, else the first seen."""
    d = pd.concat(frames, ignore_index=True)
    d = d.assign(_nan=~np.isfinite(d['ice_ent'].astype(float)), _ord=np.arange(len(d)))
    d = d.sort_values(['_nan', '_ord'], kind='stable').drop_duplicates(KEY, keep='first')
    return d.sort_values('_ord').drop(columns=['_nan', '_ord']).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True, help='ltr_union_cv.py --dump-scores parquet (column cv)')
    ap.add_argument('--variant', required=True)
    ap.add_argument('--spectra', required=True, help="the export's spectra.parquet (linked, not copied)")
    ap.add_argument('--lo', type=int, default=0)
    ap.add_argument('--hi', type=int, required=True)
    ap.add_argument('--skip', nargs='*', default=[], help='scores parquets whose rows are not written again')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    oof = pd.read_parquet(args.scores, columns=['variant', *KEY, 'cv'])
    att = attempted_keys(pd.read_parquet(p, columns=KEY) for p in args.skip)
    rows = select_rows(oof, args.variant, args.lo, args.hi, att)
    n_mol = rows.groupby(['seed', 'molecule_id']).ngroups
    per = oof[oof['variant'] == args.variant].groupby(['seed', 'molecule_id']).size()
    out.mkdir(parents=True)
    rows.to_parquet(out / 'cands.parquet', index=False)
    os.symlink(Path(args.spectra).resolve(), out / 'spectra.parquet')
    print(f'{args.variant}: {len(rows)} rows of {n_mol} molecules, OOF ranks [{args.lo}, {args.hi}), '
          f'{len(att)} attempted rows skipped; OOF rows per molecule min {per.min()} median {int(per.median())} '
          f'max {per.max()}', flush=True)


if __name__ == '__main__':
    main()
