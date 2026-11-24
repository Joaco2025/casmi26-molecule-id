"""MRR of an exported top-N by precursor-mass bin and class: does the pipeline collapse on large molecules, and how
many of them does the harness have? (The hidden test reaches 1159 Da; the visible one stops at 439.)

  mass_bins.py --topn runs/X/topn"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.validation import CLASS_KEYS_V31  # noqa: E402

EDGES = [0, 300, 400, 500, 600, 800, 5000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    args = ap.parse_args()
    topn = Path(args.topn)
    mols = pd.read_parquet(topn / 'molecules.parquet')
    spec = pd.read_parquet(topn / 'spectra.parquet', columns=['seed', 'molecule_id', 'precursor_mz', 'adduct'])
    agg = spec.groupby(['seed', 'molecule_id']).agg(prec=('precursor_mz', 'median'), n_spec=('precursor_mz', 'size'),
                                                    adduct=('adduct', lambda s: s.mode().iat[0])).reset_index()
    m = mols.merge(agg, on=['seed', 'molecule_id'], how='left')
    m['cls'] = m['cls'].map(lambda c: CLASS_KEYS_V31[int(c)])
    m['bin'] = pd.cut(m['prec'], EDGES, right=False)
    print('precursor m/z quantiles of the harness (5/25/50/75/95/max): '
          + ' / '.join(f'{v:.0f}' for v in m['prec'].quantile([0.05, 0.25, 0.5, 0.75, 0.95, 1.0])))
    t = m.pivot_table(index='bin', columns='cls', values='rr_base', aggfunc=['mean', 'size'], observed=False)
    cls = sorted(m['cls'].unique())
    print('\n| precursor m/z | ' + ' | '.join(f'{c} MRR (n)' for c in cls) + ' |')
    print('|---' * (len(cls) + 1) + '|')
    for b in t.index:
        print(f'| {b} | ' + ' | '.join(
            f'{t[("mean", c)][b]:.3f} ({int(t[("size", c)][b])})' if t[('size', c)][b] > 0 else '- (0)' for c in cls) + ' |')
    print('\nMRR by number of spectra (all classes but c1 pooled):')
    o = m[m['cls'] != 'c1']
    for k, g in o.groupby(np.minimum(o['n_spec'], 6)):
        print(f'  {int(k)}{"+" if k == 6 else ""} spectra: {g["rr_base"].mean():.3f} (n {len(g)})')
    print('\nMRR by main adduct (classes c2p + c2q):')
    o = m[m['cls'].isin(['c2p', 'c2q'])]
    for k, g in sorted(o.groupby('adduct'), key=lambda kv: -len(kv[1])):
        print(f'  {k}: {g["rr_base"].mean():.3f} (n {len(g)})')


if __name__ == '__main__':
    main()
