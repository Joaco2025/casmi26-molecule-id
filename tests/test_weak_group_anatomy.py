import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from ltr_offline_cv import list_rr  # noqa: E402
from weak_group_anatomy import (adduct_pattern, bucket, mode_stratum, production_list, reversed_rr,  # noqa: E402
                                rr_in, spectra_summary, split_table, stratum_contribution)


def test_mode_stratum():
    assert mode_stratum(['positive', 'Positive']) == 'pos'
    assert mode_stratum(['negative']) == 'neg'
    assert mode_stratum(['positive', 'negative']) == 'both'
    assert mode_stratum([]) == 'none'


def test_production_list_matches_list_rr():
    ids = ['A', 'B', 'A', None, 'C', 'D']
    cv = np.array([0.1, 0.9, 0.95, 0.5, 0.3, 0.2])
    lst = production_list(ids, cv)
    assert lst == ['A', 'B', 'C', 'D']
    for t in ('A', 'B', 'C', 'D', 'Z'):
        assert rr_in(lst, t) == list_rr([], ids, cv, t)
    # the 60-row shortlist: an identity whose best row is past row 60 is not in the list
    ids2 = ['X'] * 60 + ['Y']
    assert production_list(ids2, -np.arange(61.0)) == ['X']


def test_bucket():
    assert bucket(1.0, True) == 'r1'
    assert bucket(1 / 3, True) == 'r2_5'
    assert bucket(1 / 6, True) == 'r6_25'
    assert bucket(0.0, True) == 'scored_gt25'
    assert bucket(0.0, False) == 'absent'


def test_reversed_rr():
    lst = ['A', 'B', 'C', 'D']
    assert reversed_rr(lst, 'A') == 0.25
    assert reversed_rr(lst, 'D') == 1.0
    assert reversed_rr(lst, 'Z') == 0.0
    assert reversed_rr(lst, None) == 0.0


def test_spectra_summary():
    g = pd.DataFrame({'ionization_mode': ['positive', 'positive', 'negative'],
                      'adduct': ['[M+H]+', '[M+Na]+', '[M-H]-'],
                      'collision_energy_ev': [[10.0, 20.0], [20.0], [np.nan]]})
    s = spectra_summary(g)
    assert s == {'mode': 'both', 'n_spec': 3, 'n_pos': 2, 'n_neg': 1, 'n_ce': 2, 'has_mh': True,
                 'has_mh_ce': True, 'n_adducts': 3}
    g2 = pd.DataFrame({'ionization_mode': ['positive'], 'adduct': ['[M+H]+'], 'collision_energy_ev': [None]})
    s2 = spectra_summary(g2)
    assert s2['has_mh'] and not s2['has_mh_ce'] and s2['n_ce'] == 0


def test_adduct_pattern():
    assert adduct_pattern(['[M+Na]+', '[M+H]+', '[M+H]+', None]) == '?|[M+H]+|[M+Na]+'


def test_split_table_weights_classes():
    rec = pd.DataFrame({'cname': ['x', 'x', 'y', 'y'], 'mh': ['a', 'b', 'a', 'a'],
                        'rr': [1.0, 0.0, 0.5, 0.0], 'bucket': ['r1', 'absent', 'r2_5', 'absent']})
    t = split_table(rec, 'mh', {'x': 1.0, 'y': 1.0})
    # 'a': x weight 1 * 1/2, y weight 1 * 2/2 -> ws 1.5; mrr = (0.5 * 1 + 1 * 0.25) / 1.5
    assert abs(t['a']['wshare'] - 0.75) < 1e-12 and abs(t['a']['mrr'] - 0.5) < 1e-12
    assert abs(t['a']['absent'] - (1.0 * 0.5) / 1.5) < 1e-12
    assert t['b'] == {'n': 1, 'wshare': 0.25, 'mrr': 0.0, 'r1': 0.0, 'absent': 1.0}


def test_stratum_contribution():
    rr = {'a': 1.0, 'b': 0.0, 'c': 0.5, 'd': 0.5}
    cls = {'a': 'x', 'b': 'x', 'c': 'y', 'd': 'y'}
    mask = {'a': True, 'b': True, 'c': True, 'd': False}
    # x: mean(1, 0) over 2 = 0.5 * 0.5; y: (0.5 + 0) / 2 = 0.25 * 1.0
    assert abs(stratum_contribution(rr, cls, mask, {'x': 0.5, 'y': 1.0}) - 0.5) < 1e-12
