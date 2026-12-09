import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location('dreams_embed', Path(__file__).resolve().parents[1] / 'scripts/dreams_embed.py')
de = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(de)


def test_tensor_prepends_precursor_sorts_by_mz_and_scales_to_base_peak():
    mz = np.array([[300.0, 100.0, 200.0, 0.0]], np.float32)
    it = np.array([[2.0, 4.0, 1.0, 0.0]], np.float32)
    x = de.dreams_tensor(mz, it, np.array([3]), np.array([350.5]))
    assert x.shape == (1, de.N_PEAKS + 1, 2)
    assert np.allclose(x[0, 0], [350.5, 1.1])
    assert np.allclose(x[0, 1:4, 0], [100.0, 200.0, 300.0]) and np.allclose(x[0, 1:4, 1], [1.0, 0.25, 0.5])
    assert not x[0, 4:].any()


def test_tensor_keeps_the_most_intense_peaks_when_there_are_too_many():
    k = de.N_PEAKS + 20
    mz = np.arange(1, k + 1, dtype=np.float32)[None]
    it = np.arange(1, k + 1, dtype=np.float32)[None]
    x = de.dreams_tensor(mz, it, np.array([k]), np.array([np.nan]))
    assert x[0, 0, 0] == 0.0 and x[0, 1, 0] == 21.0 and x[0, -1, 0] == float(k) and x[0, -1, 1] == 1.0


def test_tensor_of_an_empty_spectrum_is_only_the_precursor():
    x = de.dreams_tensor(np.zeros((1, 4), np.float32), np.zeros((1, 4), np.float32), np.array([0]), np.array([200.0]))
    assert np.allclose(x[0, 0], [200.0, 1.1]) and not x[0, 1:].any()
