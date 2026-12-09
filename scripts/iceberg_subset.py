"""Small slice of an exported top-N (scripts/export_topn_v31.py) for ICEBERG timing and CPU-vs-GPU parity.

Keeps the first `--n` molecules of one seed that have query spectra (export order), their rows with base_rank <
`--top`, and their spectra. Writes <out>/cands.parquet and <out>/spectra.parquet in the same schema, so
scripts/iceberg_score.py reads it as it reads the full export.

  iceberg_subset.py --topn runs/2248346/topn --seed 0 --n 50 --top 50 --out runs/$ID/subset"""
import argparse
from pathlib import Path

import pandas as pd


def subset(cands: pd.DataFrame, spectra: pd.DataFrame, seed: int, n: int, top: int):
    c = cands[cands['seed'] == seed]
    s = spectra[spectra['seed'] == seed]
    have = set(s['molecule_id'])
    mols = [m for m in pd.unique(c['molecule_id']) if m in have][:n]
    c = c[c['molecule_id'].isin(mols) & (c['base_rank'] < top)].reset_index(drop=True)
    s = s[s['molecule_id'].isin(mols)].reset_index(drop=True)
    return c, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--top', type=int, default=50)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    cands = pd.read_parquet(Path(args.topn) / 'cands.parquet', columns=None)
    spectra = pd.read_parquet(Path(args.topn) / 'spectra.parquet')
    c, s = subset(cands, spectra, args.seed, args.n, args.top)
    out.mkdir(parents=True)
    c.to_parquet(out / 'cands.parquet', index=False)
    s.to_parquet(out / 'spectra.parquet', index=False)
    print(f'{c["molecule_id"].nunique()} molecules, {len(c)} candidate rows, {len(s)} spectra -> {out}', flush=True)


if __name__ == '__main__':
    main()
