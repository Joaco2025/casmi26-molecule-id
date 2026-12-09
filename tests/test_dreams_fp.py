import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'scripts/{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_molecule_means_average_spectra_in_order_of_first_appearance():
    dp = _load('dreams_fp_predict')
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    out, mids = dp.molecule_means(probs, ['b', 'a', 'b'])
    assert mids == ['b', 'a'] and np.allclose(out, [[0.75, 0.25], [0.0, 1.0]])


def test_molecule_feats_prefer_the_candidate_that_matches_the_prediction():
    df = _load('dreams_fp_feats')
    from casmi.fingerprints import morgan_packed
    from casmi.ltr import unpack_bits
    fps = morgan_packed(['CCO', 'c1ccccc1'])
    probs = unpack_bits(fps)[0].astype(float)            # the prediction is exactly candidate 0
    f = df.molecule_feats(fps, probs)
    assert f['dfp_cos'][0] > 0.99 and f['dfp_tani'][0] > 0.99 and f['dfp_cos'][1] < 0.5
    assert f['dfp_cos_rel'][0] == 0.0 and f['dfp_tani_rel'][1] < 0.0


def test_molecule_feats_without_prediction_are_nan():
    df = _load('dreams_fp_feats')
    f = df.molecule_feats(np.zeros((2, 32), np.uint64), None)
    assert all(np.isnan(f[k]).all() for k in df.FEATS)


def test_mean_probs_averages_models_and_rejects_shape_mismatch():
    av = _load('dreams_fp_avg')
    a, b = np.array([[0.0, 1.0]], np.float16), np.array([[1.0, 0.5]], np.float16)
    assert np.allclose(av.mean_probs([a, b]), [[0.5, 0.75]])
    try:
        av.mean_probs([a, np.zeros((2, 2), np.float16)])
    except ValueError:
        return
    raise AssertionError('shape mismatch accepted')
