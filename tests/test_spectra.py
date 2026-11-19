import numpy as np
import pytest

from casmi.spectra import clean_peaks, cosine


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
