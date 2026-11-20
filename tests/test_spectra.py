import numpy as np
import pytest

from casmi.spectra import binned_vector, clean_peaks, cosine, modified_cosine, modified_cosine_bound


def test_clean_drops_above_precursor_and_noise():
    mz = np.array([50., 100., 150., 210.])
    it = np.array([0.005, 1.0, 0.5, 0.9])
    m, i = clean_peaks(mz, it, precursor_mz=200.0)
    assert m.tolist() == [100., 150.] and np.isclose(np.linalg.norm(i), 1.0)


def test_clean_keeps_top_n_sorted_by_mz():
    mz = np.arange(10, 110, 10, dtype=float)
    it = np.linspace(0.1, 1.0, 10)
    m, _ = clean_peaks(mz, it, precursor_mz=500.0, top_n=3)
    assert m.tolist() == [80., 90., 100.]


def test_clean_empty_when_nothing_left():
    m, i = clean_peaks(np.array([300.]), np.array([1.]), precursor_mz=200.0)
    assert m.size == 0 and i.size == 0


def test_cosine_identical_is_one():
    m, i = clean_peaks(np.array([80., 120., 160.]), np.array([0.2, 1.0, 0.6]), 200.0)
    s, n = cosine(m, i, m, i)
    assert s == pytest.approx(1.0) and n == 3


def test_cosine_tolerance_and_one_to_one():
    a = (np.array([100.000], np.float32), np.array([1.0], np.float32))
    b = (np.array([99.995, 100.004], np.float32), np.array([0.6, 0.8], np.float32))
    s, n = cosine(*a, *b)
    assert n == 1 and s == pytest.approx(0.8, abs=1e-6)


def test_cosine_empty_is_zero():
    e = np.array([], np.float32)
    assert cosine(e, e, e, e) == (0.0, 0)


def test_modified_cosine_matches_shifted_analog():
    a = (np.array([100., 150., 200.]), np.array([1., 1., 1.]) / np.sqrt(3), 300.0)
    b = (np.array([100., 164., 214.]), np.array([1., 1., 1.]) / np.sqrt(3), 314.0)   # +CH2 en el precursor
    assert cosine(a[0], a[1], b[0], b[1])[0] < 0.5
    assert modified_cosine(*a, *b)[0] == pytest.approx(1.0) and modified_cosine(*a, *b)[1] == 3


def test_modified_cosine_same_precursor_equals_cosine():
    m, i = clean_peaks(np.array([80., 120., 160.]), np.array([0.2, 1.0, 0.6]), 200.0)
    m2, i2 = clean_peaks(np.array([80., 121., 160.]), np.array([0.5, 1.0, 0.3]), 200.0)
    assert modified_cosine(m, i, 200.0, m2, i2, 200.005) == pytest.approx(cosine(m, i, m2, i2))


def test_modified_cosine_empty_is_zero():
    e = np.array([], np.float32)
    assert modified_cosine(e, e, 100.0, e, e, 120.0) == (0.0, 0)


def test_binned_vector_bins_fragments_and_losses():
    v = binned_vector(np.array([100.8, 50.1, 1300.0]), np.array([4.0, 1.0, 9.0]), 200.0)
    assert v.shape == (1800,) and v.dtype == np.float32
    # 100.8 -> frag bin 101, loss 99.2 -> 1200 + 99; 50.1 -> 50, loss 149.9 -> 1200 + 150; 1300 dropped
    w = np.sqrt([4.0, 1.0]) / np.linalg.norm(np.sqrt([4.0, 1.0]))
    expect = np.zeros(1800)
    expect[[101, 1299, 50, 1350]] = [w[0], w[0], w[1], w[1]]
    expect /= np.linalg.norm(expect)
    assert np.allclose(v, expect, atol=1e-6) and np.isclose(np.linalg.norm(v), 1.0)


def test_binned_vector_empty_is_zero():
    v = binned_vector(np.array([5000.0]), np.array([1.0]), 100.0)
    assert v.shape == (1800,) and not v.any()


def test_modified_cosine_bound_dominates_score():
    rng = np.random.default_rng(0)
    for _ in range(200):
        na, nb = rng.integers(1, 30, size=2)
        prec_a = rng.uniform(150, 400)
        prec_b = prec_a + rng.choice([0.0, 0.004, 14.01565, -28.0313, rng.uniform(-50, 50)])
        base = np.round(rng.uniform(50, 140, size=40), 2)
        mz_a = np.sort(rng.choice(base, na, replace=False) + rng.normal(0, 0.004, na))
        mz_b = np.sort(np.concatenate([rng.choice(base, nb // 2, replace=False),
                                       rng.choice(base, nb - nb // 2, replace=False) + prec_b - prec_a]))
        it_a, it_b = rng.uniform(0.01, 1, na), rng.uniform(0.01, 1, nb)
        s, n = modified_cosine(mz_a, it_a, prec_a, mz_b, it_b, prec_b)
        ub, n_ub = modified_cosine_bound(mz_a, it_a, prec_a, mz_b, it_b, prec_b)
        assert ub >= s - 1e-12 and n_ub >= n
