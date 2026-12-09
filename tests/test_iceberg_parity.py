import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_SPEC = importlib.util.spec_from_file_location('iceberg_parity', Path(__file__).resolve().parents[1] / 'scripts/iceberg_parity.py')
par = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(par)


def test_score_parity_identical_and_perturbed():
    a = pd.DataFrame({'molecule_id': ['m'] * 3 + ['n'] * 2, 'smiles': list('abcde'), 'ice_ent': [0.1, 0.5, 0.3, np.nan, 0.2]})
    r = par.score_parity(a, a)
    assert r['max_abs_diff'] == 0 and r['same_nan_pattern'] == 1.0 and r['same_best'] == 1.0
    b = a.copy()
    b.loc[0, 'ice_ent'] = 0.6   # a now beats b in molecule m
    r = par.score_parity(a, b)
    assert abs(r['max_abs_diff'] - 0.5) < 1e-9 and r['same_best'] == 0.0


def test_sub_parity():
    a = pd.DataFrame({'molecule_id': ['m', 'n'], 'smiles': ['A;B;C', 'X;Y']})
    b = pd.DataFrame({'molecule_id': ['m', 'n'], 'smiles': ['A;C;B', 'X;Y']})
    r = par.sub_parity(a, b)
    assert r['identical'] == 0.5 and r['same_top1'] == 1.0 and r['mean_overlap25'] == 1.0
