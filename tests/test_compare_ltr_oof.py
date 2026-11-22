import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location('casmi_compare_ltr_oof',
                                               Path(__file__).resolve().parents[1] / 'scripts/compare_ltr_oof.py')
cmp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cmp)


def _mols():
    return pd.DataFrame({'seed': [0, 1, 1], 'molecule_id': ['m1', 'm1', 'm2'], 'cls': [1, 2, 2],
                         'truth_ident': ['A', 'A', 'B']})


def test_compare_rejects_seedless_keys():
    mols = {'honest': _mols()}
    good = {'honest': {'0:m1': 1.0, '1:m1': 0.5, '1:m2': 0.0}}
    seedless = {'honest': {'m1': 0.5, 'm2': 0.0}}
    with pytest.raises(ValueError, match='keys'):
        cmp.compare(good, seedless, mols)
    with pytest.raises(ValueError, match='keys'):
        cmp.compare(seedless, seedless, mols)   # same keys in a and b, but not the molecules' keys


def test_compare_reports_n_on_all_line():
    mols = {'honest': _mols()}
    a = {'honest': {'0:m1': 1.0, '1:m1': 0.5, '1:m2': 0.0}}
    b = {'honest': {'0:m1': 1.0, '1:m1': 1.0, '1:m2': 0.5}}
    lines = cmp.compare(a, b, mols)
    allline = [x for x in lines if x.startswith('honest all')][0]
    assert 'n=3' in allline and 'diff=+0.3333' in allline
