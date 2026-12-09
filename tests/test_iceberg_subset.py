import importlib.util
from pathlib import Path

import pandas as pd

_SPEC = importlib.util.spec_from_file_location('iceberg_subset', Path(__file__).resolve().parents[1] / 'scripts/iceberg_subset.py')
sub = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sub)


def _tables():
    cands = pd.DataFrame({'seed': [0] * 6 + [1] * 2, 'molecule_id': ['a', 'a', 'a', 'b', 'c', 'c', 'a', 'a'],
                          'smiles': list('CNOSPF') + ['CC', 'CN'], 'base_rank': [0, 1, 2, 0, 0, 1, 0, 1]})
    spectra = pd.DataFrame({'seed': [0, 0, 0, 1], 'molecule_id': ['a', 'a', 'c', 'a'], 'adduct': ['[M+H]+'] * 4})
    return cands, spectra


def test_subset_keeps_first_molecules_with_spectra_and_top_rows():
    cands, spectra = _tables()
    c, s = sub.subset(cands, spectra, seed=0, n=2, top=2)
    assert list(c['molecule_id'].unique()) == ['a', 'c']   # 'b' has no spectrum
    assert c['base_rank'].max() == 1 and len(c) == 4
    assert len(s) == 3 and set(s['seed']) == {0}


def test_subset_n_larger_than_available():
    cands, spectra = _tables()
    c, s = sub.subset(cands, spectra, seed=1, n=50, top=10)
    assert len(c) == 2 and len(s) == 1
