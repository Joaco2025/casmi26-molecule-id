"""CPU (yuca) vs GPU (Kaggle) parity of the ICEBERG stage (docs/gcons_apuesta_gpu.md, step 4).

Scores: two scripts/iceberg_score.py outputs over the same candidates -> coverage of both, same-NaN pattern, max and
p99 absolute difference of ice_ent, Pearson r, and per molecule whether the ICEBERG order of the candidates agrees
(Spearman, and the same best candidate). Submissions (optional): fraction of identical lists, same first guess,
mean overlap of the 25 guesses.

  iceberg_parity.py --a runs/2250575/iceberg/scores.parquet --b runs/K/kernel_output/out/x/scores.parquet \
      [--sub-a runs/L/submission_test.csv --sub-b runs/K/kernel_output/submission.csv] --out reports/x.json"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ['molecule_id', 'smiles']


def score_parity(a: pd.DataFrame, b: pd.DataFrame, col: str = 'ice_ent') -> dict:
    m = a[KEY + [col]].merge(b[KEY + [col]], on=KEY, how='outer', suffixes=('_a', '_b'))
    xa, xb = m[f'{col}_a'].to_numpy(float), m[f'{col}_b'].to_numpy(float)
    both = np.isfinite(xa) & np.isfinite(xb)
    d = np.abs(xa[both] - xb[both])
    rho, same_best = [], []
    for _, g in m[both].groupby('molecule_id'):
        if len(g) < 2:
            continue
        ra, rb = g[f'{col}_a'].rank(), g[f'{col}_b'].rank()
        rho.append(float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else 1.0)
        same_best.append(bool(g[f'{col}_a'].idxmax() == g[f'{col}_b'].idxmax()))
    return {'rows': int(len(m)), 'scored_a': int(np.isfinite(xa).sum()), 'scored_b': int(np.isfinite(xb).sum()),
            'scored_both': int(both.sum()), 'same_nan_pattern': float(np.mean(np.isfinite(xa) == np.isfinite(xb))),
            'max_abs_diff': float(d.max()) if len(d) else None, 'p99_abs_diff': float(np.quantile(d, 0.99)) if len(d) else None,
            'mean_abs_diff': float(d.mean()) if len(d) else None,
            'pearson': float(np.corrcoef(xa[both], xb[both])[0, 1]) if both.sum() > 2 else None,
            'molecules': len(rho), 'median_spearman': float(np.median(rho)) if rho else None,
            'min_spearman': float(np.min(rho)) if rho else None, 'same_best': float(np.mean(same_best)) if same_best else None}


def sub_parity(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    m = a.merge(b, on='molecule_id', suffixes=('_a', '_b'))
    la, lb = m['smiles_a'].str.split(';'), m['smiles_b'].str.split(';')
    return {'molecules': int(len(m)), 'identical': float(np.mean([x == y for x, y in zip(la, lb)])),
            'same_top1': float(np.mean([x[0] == y[0] for x, y in zip(la, lb)])),
            'mean_overlap25': float(np.mean([len(set(x) & set(y)) / max(len(x), 1) for x, y in zip(la, lb)]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a')
    ap.add_argument('--b')
    ap.add_argument('--sub-a')
    ap.add_argument('--sub-b')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; refusing to overwrite')
    rep = {'args': vars(args)}
    if args.a and args.b:
        rep['scores'] = score_parity(pd.read_parquet(args.a), pd.read_parquet(args.b))
    if args.sub_a and args.sub_b:
        rep['submission'] = sub_parity(pd.read_csv(args.sub_a), pd.read_csv(args.sub_b))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == '__main__':
    main()
