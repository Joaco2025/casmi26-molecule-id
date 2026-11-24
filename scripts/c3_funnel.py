"""Class-3 funnel on an exported top-N (scripts/export_topn_v31.py, ideally with --n 800 so every scored row is
there): is the truth among the scored rows at all, is it a generated row, where does it stand among the generated
rows and in the whole list, and what would each fix be worth.

  c3_funnel.py --topn runs/X/topn [--cls 3]

Upper bounds (MRR of the class): 'generated first' = every generated row above the pool rows, generated order kept;
'truth first among generated' = the truth moved to the head of the generated rows, generated block where it is now;
'oracle' = the truth at the first free position whenever it is among the scored rows."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_topn_v31 import offline_rr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--cls', type=int, default=3)
    args = ap.parse_args()
    topn = Path(args.topn)
    cands = pd.read_parquet(topn / 'cands.parquet')
    mols = pd.read_parquet(topn / 'molecules.parquet')
    mols = mols[mols['cls'] == args.cls]
    groups = {k: g.sort_values('base_rank') for k, g in cands.groupby(['seed', 'molecule_id'], sort=False)}
    rec = []
    for m in mols.itertuples(index=False):
        g = groups.get((m.seed, m.molecule_id))
        first = json.loads(m.first)
        r = {'rr': m.rr_base, 'n_rows': 0 if g is None else len(g), 'n_gen': 0, 'in_rows': False, 'truth_gen': False}
        if g is not None:
            gen = g['is_generated'].to_numpy() == 1
            t = g['is_truth'].to_numpy()
            ident, excl = g['ident'].tolist(), g['excluded'].to_numpy()
            rank = g['base_rank'].to_numpy()
            r['n_gen'] = int(gen.sum())
            if t.any():
                i = int(np.flatnonzero(t)[0])
                r.update(in_rows=True, truth_gen=bool(gen[i]), rank=int(rank[i]),
                         rank_among_gen=int(gen[:i].sum()) if gen[i] else -1)
                base = -rank.astype(float)
                r['ub_gen_first'] = offline_rr(first, ident, np.where(gen, base + 1e6, base), excl, m.truth)
                if gen[i]:
                    first_gen = rank[gen].min()
                    s = base.copy()
                    s[i] = -first_gen + 0.5
                    r['ub_truth_first_gen'] = offline_rr(first, ident, s, excl, m.truth)
                s = base.copy()
                s[i] = 1e9
                r['ub_oracle'] = offline_rr(first, ident, s, excl, m.truth)
        rec.append(r)
    d = pd.DataFrame(rec).fillna({'ub_gen_first': 0.0, 'ub_truth_first_gen': 0.0, 'ub_oracle': 0.0})
    n = len(d)
    print(f'class {args.cls}: {n} molecules; MRR {d["rr"].mean():.4f}; rows per molecule median '
          f'{d["n_rows"].median():.0f}, generated rows median {d["n_gen"].median():.0f}')
    print(f'truth among the scored rows: {d["in_rows"].mean():.3f}  (generated row: {d["truth_gen"].mean():.3f}; '
          f'pool row, e.g. tautomer: {(d["in_rows"] & ~d["truth_gen"]).mean():.3f})')
    h = d[d['truth_gen']]
    if len(h):
        for name, col in (('whole list', 'rank'), ('generated rows only', 'rank_among_gen')):
            q = h[col].quantile([0.25, 0.5, 0.75, 0.9]).round(0).tolist()
            share = {k: float((h[col] < k).sum() / n) for k in (1, 5, 10, 25, 100)}
            print(f'rank of a generated truth in the {name}: q25/q50/q75/q90 {q}; share of the class with rank '
                  f'< 1/5/10/25/100: ' + ' / '.join(f'{share[k]:.3f}' for k in (1, 5, 10, 25, 100)))
    print('upper bounds (class MRR): generated rows first {:.4f}; truth first among generated {:.4f}; '
          'oracle over the scored rows {:.4f}'.format(
              np.where(d['in_rows'], d['ub_gen_first'], d['rr']).mean(),
              np.where(d['truth_gen'], d['ub_truth_first_gen'], d['rr']).mean(),
              np.where(d['in_rows'], d['ub_oracle'], d['rr']).mean()))


if __name__ == '__main__':
    main()
