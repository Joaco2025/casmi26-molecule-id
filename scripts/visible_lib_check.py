"""Does the library hold the visible-test molecules' own spectra, and what cosine does the truth get? For the first N
visible molecules: the library hits (casmi.ranker.library_hits, as inference computes them) next to the labelled truth.
Also the overall rate: truth among the hits, its cosine, and whether it is the best hit. Read-only.

  visible_lib_check.py --labels runs/diagnose_test_vs_harness/visible_test_labels.parquet [--n 400]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity, std_ik14  # noqa: E402
from casmi.ranker import library_hits, molecule_mass  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--test', default='data/test.parquet')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--show', type=int, default=6)
    a = ap.parse_args()
    lab = pd.read_parquet(a.labels).drop_duplicates('molecule_id').set_index('molecule_id')['smiles']
    test = pd.read_parquet(a.test)
    print('test columns:', list(test.columns))
    lib = SpectralLibrary.load(a.library, mmap=True)
    print('library rows:', len(lib.meta), 'ingest_lib counts:', lib.meta['ingest_lib'].value_counts().to_dict())
    rows = []
    for k, (mid, g) in enumerate(test.groupby('molecule_id', sort=False)):
        if k >= a.n or mid not in lab.index:
            continue
        mass = molecule_mass(g)
        hits = library_hits(g, lib, mass)
        t_std, t_id = std_ik14(lab[mid]), identity(lab[mid])
        in_lib_std = bool((lib.meta['ik'] == t_id).any()) if k < a.show else None
        h_std = [std_ik14(s) for s in hits['smiles']] if len(hits) else []
        pos = h_std.index(t_std) if t_std in h_std else -1
        cos_t = float(hits['lib_cos'].iat[pos]) if pos >= 0 else float('nan')
        best = float(hits['lib_cos'].iat[0]) if len(hits) else float('nan')
        rows.append({'mid': mid, 'n_hits': len(hits), 'truth_pos': pos, 'truth_cos': cos_t, 'best_cos': best,
                     'n_spec': len(g)})
        if k < a.show:
            print(f'\n{mid} mass={mass:.4f} adducts={sorted(set(g["adduct"]))} n_spec={len(g)} truth={lab[mid]} '
                  f'truth_identity_in_library={in_lib_std}')
            print(hits.head(5).to_string() if len(hits) else '  (no hits)')
    r = pd.DataFrame(rows)
    print('\nmolecules:', len(r), 'with any hit:', int((r['n_hits'] > 0).sum()),
          'truth among hits:', int((r['truth_pos'] >= 0).sum()), 'truth is best hit:', int((r['truth_pos'] == 0).sum()))
    print('truth cos quantiles:', r['truth_cos'].quantile([.05, .25, .5, .75, .95]).round(3).to_dict())
    print('best cos quantiles:', r['best_cos'].quantile([.05, .25, .5, .75, .95]).round(3).to_dict())
    print('truth cos >= 0.99:', int((r['truth_cos'] >= 0.99).sum()), ' best cos >= 0.99:', int((r['best_cos'] >= 0.99).sum()))


if __name__ == '__main__':
    main()
