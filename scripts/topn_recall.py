"""Where is the ceiling? Recall and oracle MRR of an exported top-N (scripts/export_topn_v31.py) per class.

  topn_recall.py --topn runs/X/topn [--scores name=parquet:col ...]

Per class: share of molecules whose truth is in the library prefix, in the top 1/5/25/50/100 candidates of the base
ranker, or nowhere in the export; the MRR an oracle would reach by moving every reachable truth within the top
N to the first free position (upper bound of any re-ranker limited to that window); and, for each extra signal, the
MRR of ordering the top 50 by that signal alone."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.validation import CLASS_KEYS_V31  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    args = ap.parse_args()
    topn = Path(args.topn)
    cands = pd.read_parquet(topn / 'cands.parquet')
    mols = pd.read_parquet(topn / 'molecules.parquet')
    truth_rank = cands[cands['is_truth']].groupby(['seed', 'molecule_id'])['base_rank'].min()
    n_c = cands.groupby(['seed', 'molecule_id']).size()
    rows = []
    for m in mols.itertuples(index=False):
        first = [f for f in dict.fromkeys(json.loads(m.first)) if f is not None]
        in_first = m.truth in first
        r = truth_rank.get((m.seed, m.molecule_id), np.nan)
        rows.append({'cls': CLASS_KEYS_V31[int(m.cls)], 'rr': m.rr_base, 'in_first': in_first, 'rank': r,
                     'n_first': len(first), 'n_cands': int(n_c.get((m.seed, m.molecule_id), 0)),
                     'lib_cos_max': m.lib_cos_max})
    d = pd.DataFrame(rows)
    print('| class | n | MRR | truth in prefix | top1 | top5 | top25 | top50 | top100 | not in export | '
          'oracle@25 | oracle@50 | oracle@100 | median n_first | median n_cands |')
    print('|---' * 15 + '|')
    for cls, g in d.groupby('cls'):
        def share(k):
            return float(((g['rank'] < k) | g['in_first']).mean())

        def oracle(k):   # reachable truth moved right behind the prefix (or kept in the prefix)
            pos = np.where(g['in_first'], 1.0 / np.maximum(g['rr'], 1e-9), g['n_first'] + 1.0)
            ok = g['in_first'] | (g['rank'] < k)
            return float(np.where(ok & (pos <= 25), 1.0 / pos, 0.0).mean())
        print(f'| {cls} | {len(g)} | {g["rr"].mean():.4f} | {g["in_first"].mean():.3f} | {share(1):.3f} | '
              f'{share(5):.3f} | {share(25):.3f} | {share(50):.3f} | {share(100):.3f} | '
              f'{float((g["rank"].isna() & ~g["in_first"]).mean()):.3f} | {oracle(25):.4f} | {oracle(50):.4f} | '
              f'{oracle(100):.4f} | {g["n_first"].median():.0f} | {g["n_cands"].median():.0f} |', flush=True)
    hit = d[d['rank'].notna() & ~d['in_first']]
    print('\ntruth rank quantiles among molecules whose truth is in the export (not in prefix), by class:')
    for cls, g in hit.groupby('cls'):
        q = g['rank'].quantile([0.25, 0.5, 0.75, 0.9]).round(1).tolist()
        print(f'  {cls}: n {len(g)} q25/q50/q75/q90 {q}', flush=True)


if __name__ == '__main__':
    main()
