import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import virtual_tier_compare as vc  # noqa: E402


def _df(strict, edits):
    return pd.DataFrame({'variant': 'v31', 'seed': 0, 'molecule_id': ['m1', 'm2', 'm3'], 'strict': strict,
                         'any': strict, 'edits': edits, 'in_list': [0.0, 1.0, 0.0], 'win_all': [10, 20, 30]})


def test_new_edit_hits_counts_only_gained_truths():
    a = _df([False, True, True], ['', 'methylate', 'glc'])
    b = _df([True, True, False], ['sulfate;methylate', 'methylate', ''])
    h = vc.new_edit_hits(a, b, {'sulfate'})
    assert h['n_gained'] == 1 and h['n_lost'] == 1 and h['gained_with_a_new_edit'] == 1
    assert h['edits_new'] == {'sulfate': 1} and h['edits_all'] == {'sulfate': 1, 'methylate': 1}


def test_rates():
    r = vc.rates(_df([True, False, True], ['', '', '']))
    assert r['n'] == 3 and abs(r['strict'] - 2 / 3) < 1e-9
    assert abs(r['strict_not_in_list'] - 2 / 3) < 1e-9 and r['union_list_strict'] == 1.0 and r['win_median'] == 20
