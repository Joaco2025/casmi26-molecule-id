"""Pairwise accuracy of forward-model scorers on make_iso_pairs.py pairs: share of pairs where the model's score
(iceberg_score.py ice_ent / ice_cos) prefers the truth over its isomer, per class, and the paired difference between
two models (bootstrap over pairs) on the pairs both scored.

  iso_pairs_eval.py --pairs runs/J/pairs_v2h --scores msg=runs/A/iceberg/scores.parquet ft=runs/B/iceberg/scores.parquet
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from isomer_pairs import pair_accuracy  # noqa: E402


def votes(pairs: pd.DataFrame, scores: pd.DataFrame, col: str) -> pd.Series:
    """Per pair: 1 if the truth scores higher, 0 if lower, 0.5 on ties, NaN if either side is missing."""
    s = scores.set_index(['seed', 'molecule_id', 'smiles'])[col]
    t = pd.Series([s.get((a, b, c), np.nan) for a, b, c in zip(pairs['seed'], pairs['molecule_id'], pairs['truth_smiles'])])
    c = pd.Series([s.get((a, b, x), np.nan) for a, b, x in zip(pairs['seed'], pairs['molecule_id'], pairs['comp_smiles'])])
    v = np.where(t > c, 1.0, np.where(t < c, 0.0, 0.5))
    return pd.Series(np.where(t.notna() & c.notna(), v, np.nan), index=pairs.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--scores', nargs='+', required=True, help='name=scores.parquet')
    ap.add_argument('--col', default='ice_ent')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    pairs = pd.read_parquet(Path(args.pairs) / 'pairs.parquet')
    v = {}
    for spec in args.scores:
        name, path = spec.split('=', 1)
        sc = pd.read_parquet(path)
        v[name] = votes(pairs, sc, args.col)
    res = {}
    names = list(v)
    for cls in sorted(pairs['cls'].unique()) + ['all']:
        m = (pairs['cls'] == cls) if cls != 'all' else np.ones(len(pairs), bool)
        r = {n: pair_accuracy(v[n][m].to_numpy(), np.full(int(m.sum()), 0.5)) for n in names}
        # pair_accuracy against 0.5 reproduces the vote mean: vote 1 > 0.5, 0 < 0.5, ties 0.5
        if len(names) >= 2:
            a, b = v[names[0]][m], v[names[1]][m]
            ok = a.notna() & b.notna()
            d = (b[ok] - a[ok]).to_numpy()
            bs = np.random.default_rng(0).choice(d, (2000, len(d))).mean(1) if len(d) else np.array([np.nan])
            r['diff'] = {'n': int(ok.sum()), 'diff': float(d.mean()) if len(d) else np.nan,
                         'lo': float(np.quantile(bs, 0.025)), 'hi': float(np.quantile(bs, 0.975))}
        res[str(cls)] = r
        line = '  '.join(f'{n} {r[n]["acc"]:.3f} [{r[n]["lo"]:.3f}, {r[n]["hi"]:.3f}] n={r[n]["n"]}' for n in names)
        if 'diff' in r:
            line += f'   {names[1]}-{names[0]} {r["diff"]["diff"]:+.3f} [{r["diff"]["lo"]:+.3f}, {r["diff"]["hi"]:+.3f}]'
        print(f'cls {cls}: {line}')
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
