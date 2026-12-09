import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from neg_judge_sizing import (contribution, count_mode, coverage_stratum, oracle_rr, project_gain,  # noqa: E402
                              row_coverage, stratum_weight)

W = {'a': 0.5, 'b': 0.25}


def test_coverage_stratum():
    assert coverage_stratum(0.0) == 'none'
    assert coverage_stratum(0.3) == 'partial'
    assert coverage_stratum(1.0) == 'full'
    assert coverage_stratum(float('nan')) == 'none'   # molecule without head rows


def test_row_coverage_per_molecule():
    f = pd.DataFrame({'m': [0, 0, 1, 1, 1], 'ice': [0.1, np.nan, np.nan, np.nan, np.nan]})
    cov = row_coverage(f, 3)
    assert cov[0] == pytest.approx(0.5) and cov[1] == 0.0 and np.isnan(cov[2])


def test_oracle_rr_puts_truth_first_when_in_head():
    base = np.array([0.5, 0.0, 1.0, 0.04])
    in_head = np.array([True, False, True, False])
    assert oracle_rr(base, in_head).tolist() == [1.0, 0.0, 1.0, 0.04]


def test_stratum_weight_and_contribution():
    cls = np.array(['a', 'a', 'a', 'a', 'b', 'b', 'c'])
    s = np.array([True, True, False, False, True, False, True])
    # a: 2/4 of 0.5, b: 1/2 of 0.25, c has no weight
    assert stratum_weight(cls, s, W) == pytest.approx(0.25 + 0.125)
    d = np.array([1.0, 0.0, 9.0, 9.0, 2.0, 9.0, 9.0])
    # a: 0.5 * (1 + 0) / 4, b: 0.25 * 2 / 2
    assert contribution(d, cls, s, W) == pytest.approx(0.125 + 0.25)
    # the contributions of a partition add up to the class-weighted mean delta
    tot = sum(w * d[cls == c].mean() for c, w in W.items())
    assert contribution(d, cls, s, W) + contribution(d, cls, ~s, W) == pytest.approx(tot)


def test_project_gain_point():
    cls = np.array(['a'] * 4 + ['b'] * 4)
    d = np.array([0.4, 0.2, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0])
    src = np.array([True, True, False, False, True, False, False, False])
    tgt = np.array([False, False, True, True, False, True, True, False])
    unit = np.arange(8).astype(str)
    r = project_gain(d, cls, unit, src, tgt, W, n_boot=200, seed=0)
    # a: density 0.3, target 2/4 with own delta 0 -> 0.5 * 0.5 * 0.3; b: density 0.1, target 2/4 -> 0.25 * 0.5 * 0.1
    assert r['point'] == pytest.approx(0.075 + 0.0125)
    assert r['lo'] <= r['point'] <= r['hi']


def test_project_gain_subtracts_target_own_gain_and_pools_missing_class():
    cls = np.array(['a', 'a', 'b', 'b'])
    d = np.array([0.4, 0.1, 0.0, 0.2])
    src = np.array([True, False, False, False])
    tgt = np.array([False, True, False, True])
    unit = np.array(['x', 'y', 'z', 'w'])
    r = project_gain(d, cls, unit, src, tgt, W, n_boot=50, seed=1)
    # a: 0.5 * 1/2 * (0.4 - 0.1); b has no source molecule: pooled source density 0.4 -> 0.25 * 1/2 * (0.4 - 0.2)
    assert r['point'] == pytest.approx(0.075 + 0.025)


def test_count_mode():
    df = pd.DataFrame({'ionization_mode': ['negative', 'Negative', 'positive', 'negative'],
                       'ik': ['X', 'X', 'Y', None], 'ce': [10.0, np.nan, 20.0, 5.0]})
    r = count_mode(df, 'ik', 'ce')
    assert r['negative'] == {'spectra': 3, 'identities': 1, 'spectra_with_ce': 2, 'spectra_with_structure': 2}
    assert r['positive']['identities'] == 1
