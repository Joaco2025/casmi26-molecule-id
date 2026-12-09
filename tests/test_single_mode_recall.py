import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from single_mode_recall import (ce_bucket, classify, hypotheses, leader_changes, mz_of,  # noqa: E402
                                recovering_adducts,
                                rescue_flags, spectrum_ppm, spread_ppm, stage_table, window_tol)

M = 300.123456   # a neutral monoisotopic mass


def test_hypotheses_split_by_polarity():
    pos = {n for n, _, _ in hypotheses('positive')}
    neg = {n for n, _, _ in hypotheses('negative')}
    assert '[M+H]+' in pos and '[M+Na]+' in pos and '[2M+H]+' in pos
    assert '[M-H]-' in neg and '[M+H]+' not in neg and '[M-H]-' not in pos


def test_mz_of():
    assert mz_of(M, 1, 1.007276) == pytest.approx(M + 1.007276)
    assert mz_of(M, 2, 1.007276) == pytest.approx(2 * M + 1.007276)
    assert mz_of(M, 0.5, 1.007276, '[M+2H]2+') == pytest.approx((M + 2 * 1.007276) / 2)


def test_recovering_adducts_finds_sodium_labelled_as_proton():
    p = M + 22.989221            # really [M+Na]+
    assert recovering_adducts([p], ['positive'], M, 10.0) == ['[M+Na]+']
    assert recovering_adducts([M + 1.007276], ['positive'], M, 10.0) == ['[M+H]+']
    assert recovering_adducts([M - 1.007276], ['negative'], M, 10.0) == ['[M-H]-']
    assert recovering_adducts([M + 5.0], ['positive'], M, 10.0) == []


def test_spectrum_ppm():
    out = spectrum_ppm([M + 1.007276, M + 1.007276 + M * 20e-6, 100.0], ['[M+H]+', '[M+H]+', 'weird'], M)
    assert out[0] == pytest.approx(0.0, abs=1e-6)
    assert out[1] == pytest.approx(20.0, abs=1e-3)
    assert out[2] is None


def test_classify_in_pipeline_order():
    assert classify(False, False, False, None, 10, False, False, False) == 'd_truth_unparsable'
    assert classify(True, False, True, 50.0, 10, True, False, False) == 'a_hidden'
    assert classify(True, False, False, 50.0, 10, True, False, False) == 'a_outside_window'
    assert classify(True, False, False, float('nan'), 10, True, False, False) == 'a_outside_window'
    assert classify(True, False, False, 3.0, 10, True, False, False) == 'd_window_unmatched'
    assert classify(True, False, False, 3.0, 10, False, False, False) == 'd_not_in_pool'
    assert classify(True, True, False, 3.0, 10, True, False, False) == 'b_selection_cut'
    assert classify(True, True, False, 3.0, 10, True, True, True) == 'c_excluded_ident'
    assert classify(True, True, False, 3.0, 10, True, True, False) == 'd_scored_elsewhere'


def test_window_tol():
    assert window_tol({10.0: 5}) == 10.0
    assert window_tol({10.0: 0, 20.0: 3}) == 20.0
    assert window_tol({10.0: 0, 20.0: 0, 50.0: 0}) == float('inf')


def test_spread_ppm():
    assert spread_ppm([300.0]) == 0.0
    assert spread_ppm([300.0, 300.003]) == pytest.approx(10.0, rel=1e-3)
    assert spread_ppm([None, float('nan')]) != spread_ppm([None, float('nan')])   # NaN


def test_rescue_flags():
    assert rescue_flags(15.0, 0) == {'union': False, 'wide': True, 'either': True}
    assert rescue_flags(150.0, 1) == {'union': True, 'wide': False, 'either': True}
    assert rescue_flags(float('nan'), 0) == {'union': False, 'wide': False, 'either': False}


def test_leader_changes():
    a = {'x': 1.0, 'y': 0.5, 'z': 1.0, 'w': 0.0}
    b = {'x': 0.5, 'y': 1.0, 'z': 1.0, 'v': 1.0}
    assert leader_changes(a, b) == {'lost': 1, 'gained': 1, 'n': 3}


def test_ce_bucket():
    out = ce_bucket([True, False, None, False], [2, 1, None, 0], 4)
    assert out.tolist() == ['MH_with_CE', 'CE_other', 'no_CE', 'no_CE']
    assert ce_bucket(None, None, 2).tolist() == ['no_CE', 'no_CE']


def test_stage_table():
    d = pd.DataFrame({'s': ['x', 'x', 'y'], 'stage': ['a_outside_window', 'b_selection_cut', 'a_outside_window']})
    t = stage_table(d, ['s'])
    assert t['x'] == {'n': 2, 'a_outside_window': 0.5, 'b_selection_cut': 0.5}
    assert t['y'] == {'n': 1, 'a_outside_window': 1.0}
