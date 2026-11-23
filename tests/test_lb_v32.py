import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location('casmi_lb_v32', Path(__file__).resolve().parents[1] / 'scripts' / 'lb_v32.py')
lb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lb)


def test_lb_noise_zero_when_no_per_molecule_spread():
    d = {'c1': np.full(50, 0.1), 'c2p': np.full(50, 0.1)}
    out = lb.lb_noise(d, {'c1': 0.5, 'c2p': 0.5}, n=125, n_boot=500, seed=0)
    assert out['mean'] == pytest.approx(0.1) and out['sd'] == pytest.approx(0.0, abs=1e-12)


def test_lb_noise_sd_scales_like_binomial_mix():
    rng = np.random.default_rng(0)
    d = {'c2p': rng.choice([-1.0, 1.0], size=4000)}
    out = lb.lb_noise(d, {'c2p': 1.0}, n=100, n_boot=4000, seed=1)
    assert out['sd'] == pytest.approx(0.1, rel=0.1)


def test_fit_weights_exact_and_bounded():
    M = np.array([[0.9, 0.1, 0.0], [0.9, 0.3, 0.0], [0.9, 0.2, 0.3], [0.95, 0.35, 0.3]])
    w_true = np.array([0.2, 0.3, 0.1])
    w, _ = lb.fit_weights(M, M @ w_true, prior=None, lam=0.0, step=0.01)
    assert np.allclose(w, w_true, atol=0.011) and w.sum() <= 1 + 1e-9 and (w >= 0).all()


def test_fit_weights_ridge_pulls_to_prior():
    M = np.array([[1.0, 0.0], [0.0, 1.0]])
    prior = np.array([0.1, 0.1])
    w0, _ = lb.fit_weights(M, np.array([0.5, 0.3]), prior=prior, lam=0.0, step=0.01)
    w1, _ = lb.fit_weights(M, np.array([0.5, 0.3]), prior=prior, lam=10.0, step=0.01)
    assert abs(w1 - prior).sum() < abs(w0 - prior).sum()
