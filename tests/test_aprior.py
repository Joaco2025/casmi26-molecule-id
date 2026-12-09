import numpy as np
import pytest

from casmi.aprior import N_FEATURES, adduct_features, lock_top1, pattern_loglik


def test_adduct_features_are_deterministic_and_zero_for_bad_smiles():
    x = adduct_features(['CCO', 'CC(=O)O', 'not a smiles', 'CCO'])
    assert x.shape == (4, N_FEATURES) and x.dtype == np.float32
    assert (x[0] == x[3]).all() and not (x[0] == x[1]).all() and not x[2].any()
    assert x[1, -2] == 1.0 and x[0, -2] == 0.0          # one carboxylic acid in acetic acid, none in ethanol


def test_pattern_loglik_rewards_observed_and_penalises_unobserved_adducts():
    p = np.array([[0.9, 0.1, 0.5], [0.2, 0.8, 0.5]])
    pos, full = pattern_loglik(p, observed=[0], considered=[0, 1])
    assert pos.tolist() == pytest.approx(np.log([0.9, 0.2]).tolist())
    assert full.tolist() == pytest.approx((np.log([0.9, 0.2]) + np.log([0.9, 0.2])).tolist())
    pos, full = pattern_loglik(p, observed=[], considered=[])
    assert pos.tolist() == [0.0, 0.0] and full.tolist() == [0.0, 0.0]


def test_lock_top1_keeps_the_base_leader_and_reorders_the_rest():
    base = np.array([3.0, 2.0, 1.0, 0.0])
    fused = np.array([0.0, 1.0, 5.0, 2.0])
    assert lock_top1(base, fused).tolist() == [0, 2, 3, 1]
    assert lock_top1(base[:1], fused[:1]).tolist() == [0]
