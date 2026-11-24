"""Predictions per (molecule, formula) of the formula-conditioned encoder and the per-candidate similarity."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from casmi.encoder import EncoderConfig  # noqa: E402
from casmi.fencoder_score import FencPred, fenc_features, save_pairs  # noqa: E402

CAFF_FRAGS = [56.0495, 69.0447, 83.0604, 110.0713, 138.0662]


class _Stub(torch.nn.Module):
    """logits = [carbons, has_form, precursor - 195, explained peaks]: a known function of formula and spectrum."""
    def __init__(self):
        super().__init__()
        self.cfg = EncoderConfig(n_bits=4)

    def forward(self, mz, it, mask, prec, adduct, mode, form, has_form, pion, sub, expl, err, nalt):
        return torch.stack([form[:, 0].float(), has_form.float(), prec - 195.0, expl.float().sum(1)], dim=1)


def _queries():
    row = lambda mid, prec, mzs: dict(molecule_id=mid, ms2_mzs=np.array(mzs), precursor_mz=prec, adduct='[M+H]+',   # noqa: E731
                                      ms2_normalized_intensities=np.ones(len(mzs)), ionization_mode='positive')
    return pd.DataFrame([row('a', 195.0, CAFF_FRAGS), row('a', 197.0, CAFF_FRAGS[:2]), row('b', 195.0, CAFF_FRAGS),
                         row('empty', 195.0, [])])


def _sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def test_predict_pairs_runs_each_formula_and_averages_over_the_spectra():
    from predict_fenc import predict_pairs
    pairs = pd.DataFrame({'molecule_id': ['a', 'a', 'a', 'b', 'empty', 'ghost'],
                          'formula': ['C8H10N4O2', 'C10H10O4', '', 'C8H10N4O2', 'C8H10N4O2', 'C8H10N4O2']})
    index, probs = predict_pairs(_Stub(), _queries(), pairs, batch=3)
    assert index[['molecule_id', 'formula']].values.tolist() == [['a', 'C8H10N4O2'], ['a', 'C10H10O4'], ['a', ''],
                                                                 ['b', 'C8H10N4O2']]       # no spectrum: absent
    assert probs.dtype == np.float16 and probs.shape == (4, 4) and index['n_spectra'].tolist() == [2, 2, 2, 1]
    # molecule a, caffeine: 8 carbons, formula given, precursors 195 and 197, all 5 and 2 peaks explained
    assert probs[0] == pytest.approx([_sig(8), _sig(1), (_sig(0) + _sig(2)) / 2, (_sig(5) + _sig(2)) / 2], abs=2e-3)
    assert probs[1, 0] == pytest.approx(_sig(10), abs=2e-3) and probs[1, 3] < probs[0, 3]   # wrong formula explains less
    assert probs[2, :2] == pytest.approx([_sig(0), _sig(0)], abs=2e-3)                       # '' = formula-free
    assert index['expl_frac'].iloc[0] == pytest.approx(1.0) and index['expl_frac'].iloc[2] == 0.0


def test_save_pairs_roundtrip_and_lookup_by_molecule(tmp_path):
    index = pd.DataFrame({'molecule_id': ['a', 'a', 'b'], 'formula': ['X', '', 'X'], 'expl_frac': [0.9, 0.0, 0.5],
                          'n_spectra': [2, 2, 1]})
    probs = np.arange(12, dtype=np.float16).reshape(3, 4) / 16
    save_pairs(tmp_path / 'p', index, probs)
    with pytest.raises(FileExistsError):
        save_pairs(tmp_path / 'p', index, probs)
    pred = FencPred(tmp_path / 'p')
    keys, p, expl = pred.of('a')
    assert keys == {'X': 0, '': 1} and p.dtype == np.float32 and np.allclose(p, probs[:2])
    assert expl.tolist() == pytest.approx([0.9, 0.0])            # stored as float32
    assert pred.of('zzz') is None and len(pred) == 2


def test_fenc_features_compare_each_candidate_with_the_prediction_under_its_own_formula():
    fps = np.zeros((4, 32), np.uint64)
    fps[0, 0] = fps[2, 0] = np.uint64(1)          # candidates 0 and 2 have bit 0; 1 and 3 have bit 1
    fps[1, 0] = fps[3, 0] = np.uint64(2)
    p = np.zeros((3, 2048), np.float32)
    p[0, 0] = 1.0                                 # under formula X the model predicts bit 0
    p[1, 1] = 1.0                                 # under formula Y, bit 1
    p[2, :2] = 0.5                                # formula-free: undecided
    keys = {'X': 0, 'Y': 1, '': 2}
    f = fenc_features(fps, ['X', 'Y', 'Y', 'Z'], keys, p, np.array([0.9, 0.4, 0.0], np.float32))
    assert f['fenc_cos'].tolist() == pytest.approx([1.0, 1.0, 0.0, 0.5 / np.sqrt(0.5)])
    assert f['fenc_expl'].tolist() == pytest.approx([0.9, 0.4, 0.4, 0.0]) and f['fenc_known'].tolist() == [1, 1, 1, 0]
    assert f['fenc_tani'][0] == pytest.approx(1.0) and f['fenc_tani'][2] == 0.0
    none = fenc_features(fps, ['X'] * 4, {'Y': 0}, p[:1], np.zeros(1, np.float32))          # no fallback available
    assert none['fenc_cos'].tolist() == [0.0] * 4 and none['fenc_known'].tolist() == [0] * 4


def _two_formula_setup():
    fps = np.zeros((2, 32), np.uint64)
    fps[0, 0], fps[1, 0] = np.uint64(1), np.uint64(2)
    p = np.zeros((2, 2048), np.float32)
    p[0, 0], p[1, 1] = 1.0, 1.0
    return fps, ({'X': 0, 'Y': 1}, p, np.array([0.8, 0.6], np.float32))


def test_candidate_features_replace_add_and_plain():
    from casmi.fencoder_score import candidate_features
    fps, fenc = _two_formula_setup()
    plain = np.zeros(2048, np.float32)
    plain[0] = 1.0                                           # the plain encoder predicts bit 0 for everybody
    r = candidate_features(fps, ['X', 'Y'], fenc=fenc, mode='replace')
    assert set(r) == {'enc_cos', 'enc_tani'} and r['enc_cos'].tolist() == pytest.approx([1.0, 1.0])
    p = candidate_features(fps, ['X', 'Y'], plain=plain)
    assert set(p) == {'enc_cos', 'enc_tani'} and p['enc_cos'].tolist() == pytest.approx([1.0, 0.0])
    a = candidate_features(fps, ['X', 'Y'], plain=plain, fenc=fenc, mode='add')
    assert a['enc_cos'].tolist() == pytest.approx([1.0, 0.0]) and a['fenc_cos'].tolist() == pytest.approx([1.0, 1.0])
    assert a['fenc_expl'].tolist() == pytest.approx([0.8, 0.6]) and set(a) == {'enc_cos', 'enc_tani', 'fenc_cos', 'fenc_tani', 'fenc_expl'}
    only = candidate_features(fps, ['X', 'Y'], fenc=fenc, mode='add')           # add without touching enc_*
    assert set(only) == {'fenc_cos', 'fenc_tani', 'fenc_expl'}
    miss = candidate_features(fps, ['X', 'Y'], plain=None, fenc=None, mode='add')   # molecule without predictions
    assert miss['fenc_cos'].tolist() == [0.0, 0.0] and 'enc_cos' not in miss
    zero = candidate_features(fps, ['X', 'Y'], fenc=None, mode='replace')
    assert zero['enc_cos'].tolist() == [0.0, 0.0] and zero['enc_tani'].tolist() == [0.0, 0.0]


def test_ltr_feature_patch_is_reversible():
    import casmi.ltr as L
    from casmi.fencoder_score import FENC_LTR_FEATURES, patch_ltr_features
    before, rel_before = list(L.ENC_FEATURES), dict(L._REL_SOURCES)
    undo = patch_ltr_features()
    try:
        assert L.ENC_FEATURES == before + FENC_LTR_FEATURES and L._REL_SOURCES['fenc_cos'] == 'fenc_cos_rel'
        patch_ltr_features()                                  # idempotent
        assert L.ENC_FEATURES == before + FENC_LTR_FEATURES
        df = L.add_relative(pd.DataFrame({'g': [0, 0], 'fenc_cos': [0.2, 0.5], 'fenc_tani': [0.1, 0.1]}), ['g'])
        assert df['fenc_cos_rel'].tolist() == pytest.approx([-0.3, 0.0])
    finally:
        undo()
    assert L.ENC_FEATURES == before and L._REL_SOURCES == rel_before


class _Shifted(_Stub):
    def forward(self, **kw):
        return super().forward(**kw) + 2.0


def test_predict_ensemble_averages_the_probabilities_of_the_models():
    from predict_fenc import predict_ensemble, predict_pairs
    pairs = pd.DataFrame({'molecule_id': ['a', 'a', 'b'], 'formula': ['C8H10N4O2', '', 'C8H10N4O2']})
    i1, p1 = predict_pairs(_Stub(), _queries(), pairs)
    i2, p2 = predict_pairs(_Shifted(), _queries(), pairs)
    index, probs = predict_ensemble([_Stub(), _Shifted()], _queries(), pairs)
    assert index.equals(i1) and probs.dtype == np.float16
    assert probs == pytest.approx((p1.astype(float) + p2.astype(float)) / 2, abs=2e-3)
    assert not np.allclose(p1, p2, atol=1e-2)
    one, same = predict_ensemble([_Stub()], _queries(), pairs)
    assert np.array_equal(same, p1) and one.equals(i1)
