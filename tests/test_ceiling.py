import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from ceiling import molecule_ceiling  # noqa: E402


def test_truth_at_rank3_behind_one_isomer_and_one_other_formula():
    idents = ['A', 'B', 'B', 'T', 'C']
    formulas = ['C6H6O', 'C7H8', 'C7H8', 'C6H6O', 'C5H5N']
    scores = [0.9, 0.8, 0.7, 0.5, 0.1]
    r = molecule_ceiling(idents, formulas, scores, truth='T')
    assert r['in_list'] and r['rank'] == 3            # duplicate B counted once
    assert np.isclose(r['rr'], 1 / 3)
    assert r['n_same_above'] == 1 and r['n_other_above'] == 1
    assert np.isclose(r['rr_no_isomers'], 1 / 2)      # same-formula blockers removed
    assert np.isclose(r['rr_no_others'], 1 / 2)       # other-formula blockers removed
    assert r['top1_same_formula']


def test_truth_missing_and_none_identities_skipped():
    r = molecule_ceiling([None, 'A'], [None, 'C2H6'], [1.0, 0.5], truth='T')
    assert not r['in_list'] and r['rr'] == 0.0 and r['rr_no_isomers'] == 0.0
    r2 = molecule_ceiling([None, 'T'], [None, 'C2H6'], [1.0, 0.5], truth='T')
    assert r2['rank'] == 1 and r2['rr'] == 1.0


def test_beyond_k_counts_zero_but_oracle_can_recover():
    idents = [f'X{i}' for i in range(30)] + ['T']
    formulas = ['F'] * 31
    scores = list(range(31, 0, -1))
    r = molecule_ceiling(idents, formulas, scores, truth='T', k=25)
    assert r['rank'] == 31 and r['rr'] == 0.0
    assert r['rr_no_isomers'] == 1.0 and r['rr_no_others'] == 0.0
