"""Compare two ICEBERG score files (scripts/iceberg_score.py scores.parquet) row by row: coverage, NaN pattern,
max |diff|, Pearson, and per molecule whether the best-scored smiles agrees. Read-only.

  compare_ice_scores.py --a runs/X/iceberg_out_*/scores.parquet --b runs/Y/iceberg_out_*/scores.parquet"""
import argparse
import json

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    a = ap.parse_args()
    k = ['molecule_id', 'smiles']
    x = pd.read_parquet(a.a, columns=k + ['ice_ent']).drop_duplicates(k)
    y = pd.read_parquet(a.b, columns=k + ['ice_ent']).drop_duplicates(k)
    j = x.merge(y, on=k, how='outer', suffixes=('_a', '_b'))
    fa, fb = np.isfinite(j['ice_ent_a'].to_numpy(float)), np.isfinite(j['ice_ent_b'].to_numpy(float))
    both = fa & fb
    d = np.abs(j['ice_ent_a'].to_numpy(float) - j['ice_ent_b'].to_numpy(float))[both]
    best = lambda c: j[np.isfinite(j[c])].sort_values(c, ascending=False).drop_duplicates('molecule_id').set_index('molecule_id')['smiles']  # noqa: E731
    ba, bb = best('ice_ent_a'), best('ice_ent_b')
    common = ba.index.intersection(bb.index)
    print(json.dumps({'rows_a': len(x), 'rows_b': len(y), 'rows_joined': len(j), 'finite_a': int(fa.sum()),
                      'finite_b': int(fb.sum()), 'nan_pattern_same': int((fa == fb).sum()),
                      'max_abs_diff': float(d.max()) if len(d) else None, 'n_diff_gt_1e-6': int((d > 1e-6).sum()),
                      'pearson': float(np.corrcoef(j['ice_ent_a'][both], j['ice_ent_b'][both])[0, 1]),
                      'same_best': int((ba[common] == bb[common]).sum()), 'molecules': len(common)}, indent=1))


if __name__ == '__main__':
    main()
