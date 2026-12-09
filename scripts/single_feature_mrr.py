"""How well does each score column rank the truth on its own? For an out-of-fold dump of ltr_union_cv.py
(--dump-scores with --dump-cols), per class: the share of molecules whose truth is among the rows, and MRR@25 when the
candidates of each molecule are ordered by one column, or by the mean of several columns z-scored within the molecule
(`a+b`).

  single_feature_mrr.py --oof runs/X/oof.parquet --scores cv enc_cos dfp_cos enc_cos+dfp_cos --out reports/x.json

Rows are deduplicated by (molecule, ident) keeping the best score; missing scores rank last. Refuses to overwrite."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ['variant', 'seed', 'molecule_id']


def zscore(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Per-group z-score ignoring NaN; a constant group gives 0, NaN stays NaN."""
    s = pd.Series(values).groupby(codes)
    mu, sd = s.transform('mean').to_numpy(), s.transform('std', ddof=0).to_numpy()
    return (values - mu) / np.where(sd > 0, sd, 1.0)


def reciprocal_ranks(score: np.ndarray, codes: np.ndarray, ident: np.ndarray, truth: np.ndarray, k: int = 25) -> np.ndarray:
    """One value per group code (0..max): 1/rank of the best-ranked truth row among the group's distinct idents
    ordered by descending score (NaN last, ties broken pessimistically for the truth), 0 beyond k or without truth."""
    d = pd.DataFrame({'g': codes, 'i': ident, 's': np.where(np.isnan(score), -np.inf, score), 't': truth.astype(bool)})
    d = d.groupby(['g', 'i'], sort=False).agg(s=('s', 'max'), t=('t', 'max')).reset_index()
    d = d.sort_values(['g', 's', 't'], ascending=[True, False, True], kind='stable')
    d['r'] = d.groupby('g').cumcount() + 1
    best = d[d['t']].groupby('g')['r'].min()
    out = np.zeros(int(codes.max()) + 1 if len(codes) else 0)
    out[best.index.to_numpy()] = np.where(best.to_numpy() <= k, 1.0 / best.to_numpy(), 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', required=True)
    ap.add_argument('--scores', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    df = pd.read_parquet(args.oof)
    codes = df.groupby(KEY, sort=False).ngroup().to_numpy()
    fam = (df['variant'].astype(str) + ':' + df['cname'].astype(str)).groupby(codes).first().to_numpy()
    has = df['is_truth'].astype(bool).groupby(codes).max().to_numpy()
    rr = {}
    for name in args.scores:
        cols = name.split('+')
        s = df[cols[0]].to_numpy(float) if len(cols) == 1 else np.nanmean(
            np.stack([zscore(df[c].to_numpy(float), codes) for c in cols]), axis=0)
        rr[name] = reciprocal_ranks(s, codes, df['ident'].to_numpy(), df['is_truth'].to_numpy())
    res = {}
    print(f'{"class":<10}{"n":>6}{"truth":>7}' + ''.join(f'{n[:18]:>19}' for n in args.scores))
    for c in sorted(set(fam)):
        m = fam == c
        res[c] = {'n': int(m.sum()), 'truth_present': float(has[m].mean()), **{n: float(rr[n][m].mean()) for n in args.scores}}
        print(f'{c:<10}{int(m.sum()):>6}{has[m].mean():>7.3f}' + ''.join(f'{rr[n][m].mean():>19.4f}' for n in args.scores), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'oof': args.oof, 'classes': res}, indent=1) + '\n')


if __name__ == '__main__':
    main()
