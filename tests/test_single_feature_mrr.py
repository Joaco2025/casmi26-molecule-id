import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'scripts/{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reciprocal_ranks_dedup_nan_last_and_missing_truth():
    m = _load('single_feature_mrr')
    codes = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    ident = np.array(['a', 'a', 'b', 'c', 'x', 'y', 'p', 'q'])
    score = np.array([0.9, 0.1, 0.5, np.nan, 0.2, 0.8, 1.0, 0.0])
    truth = np.array([0, 0, 1, 0, 0, 0, 0, 1])
    rr = m.reciprocal_ranks(score, codes, ident, truth)
    assert np.allclose(rr, [0.5, 0.0, 0.5])            # group 0: a (dedup) then b; group 1: no truth


def test_reciprocal_ranks_ties_are_pessimistic_and_cut_at_k():
    m = _load('single_feature_mrr')
    codes = np.zeros(3, int)
    rr = m.reciprocal_ranks(np.array([1.0, 1.0, 1.0]), codes, np.array(['a', 'b', 'c']), np.array([1, 0, 0]))
    assert np.allclose(rr, [1 / 3])
    rr = m.reciprocal_ranks(np.array([1.0, 0.5, 0.1]), codes, np.array(['a', 'b', 'c']), np.array([0, 0, 1]), k=2)
    assert np.allclose(rr, [0.0])


def test_zscore_per_group_constant_group_is_zero():
    m = _load('single_feature_mrr')
    z = m.zscore(np.array([1.0, 3.0, 5.0, 5.0]), np.array([0, 0, 1, 1]))
    assert np.allclose(z, [-1.0, 1.0, 0.0, 0.0])
