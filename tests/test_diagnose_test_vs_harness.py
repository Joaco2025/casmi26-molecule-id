import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    'casmi_diagnose_test_vs_harness', Path(__file__).resolve().parents[1] / 'scripts' / 'diagnose_test_vs_harness.py')
dg = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dg)


def test_expected_rr_unique_top():
    assert dg.expected_rr(np.array([5.0, 1.0, 0.0]), 5.0) == pytest.approx(1.0)


def test_expected_rr_ties_average_over_tied_positions():
    # two others strictly above, own value tied with one other -> ranks 3 or 4 equally likely
    rr = dg.expected_rr(np.array([9.0, 8.0, 2.0, 2.0, 1.0]), 2.0)
    assert rr == pytest.approx((1 / 3 + 1 / 4) / 2)


def test_expected_rr_beyond_k_is_zero():
    assert dg.expected_rr(np.arange(30, dtype=float) + 10, 0.0, k=25) == 0.0


def test_peak_stats_counts_floors_and_precursor():
    mz = np.array([50.0, 100.0, 150.0, 200.005])
    it = np.array([0.0005, 0.005, 1.0, 0.2])
    s = dg.peak_stats(mz, it, 200.0)
    assert s['n_raw'] == 4 and s['n_1pct'] == 2 and s['n_01pct'] == 3 and s['has_prec'] == 1.0


def test_fit_mix_recovers_weights_on_simplex():
    mrr = np.array([[0.9, 0.1], [0.9, 0.4], [0.9, 0.5]])
    true = np.array([0.2, 0.3])
    lb = mrr @ true
    w, rmse = dg.fit_mix(mrr, lb, step=0.01)
    assert np.allclose(w, true, atol=0.011) and rmse < 1e-3
    assert w.sum() <= 1.0 + 1e-9
