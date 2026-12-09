"""Descriptive counts of a virtual_tier_rows.py output dir: per family and class, tier rows per molecule, products
whose only parents are hidden (hidden_only), rows with fragment features, and the per-molecule timing.

  virtual_tier_rows_stats.py runs/<job>/tier_rows"""
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
for fam in ('v31', 'v2h'):
    m = pd.read_parquet(d / f'mols_{fam}.parquet')
    r = pd.read_parquet(d / f'rows_{fam}.parquet', columns=['seed', 'molecule_id', 'hidden_only', 'frag_selected',
                                                            'is_truth'])
    r = r.merge(m[['seed', 'molecule_id', 'cls']], on=['seed', 'molecule_id'])
    g = r.groupby('cls').agg(rows=('is_truth', 'size'), hidden_only=('hidden_only', 'sum'),
                             frag=('frag_selected', 'sum'), truth_rows=('is_truth', 'sum'))
    g['molecules'] = m.groupby('cls').size()
    g['rows_per_mol'] = g['rows'] / g['molecules']
    print(fam)
    print(g.to_string())
    cols = [c for c in ('n_routes', 'n_honest', 'n_after_dedupe', 'n_rows', 'n_frag', 'n_hidden_parents', 't') if c in m]
    print(m.groupby('cls')[cols].median().to_string())
