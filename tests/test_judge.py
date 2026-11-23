"""Isomer judge: per-peak fragment annotations of a candidate, decoy selection, the cross-encoder and its list loss."""
import numpy as np
import pandas as pd
import pytest

from casmi.fragscore import FragScorer
from casmi.judge_data import (UNEXPLAINED, annotation_baseline, annotation_inputs, peak_annotations, select_decoys)

ETHANOL = 'CCO'
PROTON = 1.007276
# ethanol fragments: whole molecule 46.04186, CH3 15.02348 / CH2OH 31.01839 (C-C cut), C2H5 29.03913 / OH 17.00274


def _tokens(peaks, n=8):
    mz = np.zeros((1, n), np.float32)
    mask = np.zeros((1, n), bool)
    mz[0, :len(peaks)] = peaks
    mask[0, :len(peaks)] = True
    return mz, mask


def test_peak_annotations_explained_and_unexplained():
    mz, mask = _tokens([31.01839 + PROTON, 40.0])
    ann = peak_annotations(FragScorer(), [ETHANOL], mz, mask, ['[M+H]+'], ['positive'])
    assert ann.shape == (1, 1, 8) and ann.dtype == np.uint8
    assert ann[0, 0, 0] < UNEXPLAINED          # CH2OH+ explained by one C-C cut
    assert ann[0, 0, 1] == UNEXPLAINED         # no ethanol ion at m/z 40
    assert (ann[0, 0, 2:] == UNEXPLAINED).all()  # padding


def test_peak_annotations_penalty_grows_with_h_shift_and_is_quantized():
    mz, mask = _tokens([31.01839 + PROTON, 31.01839 + PROTON + 1.00782503207])
    ann = peak_annotations(FragScorer(), [ETHANOL], mz, mask, ['[M+H]+'], ['positive'])
    assert ann[0, 0, 1] > ann[0, 0, 0]
    assert ann[0, 0, 1] - ann[0, 0, 0] == 10   # one H shift = 0.5 penalty = 10 steps of 0.05


def test_peak_annotations_unusable_candidate_is_all_unexplained():
    mz, mask = _tokens([31.01839 + PROTON])
    ann = peak_annotations(FragScorer(), ['not a smiles', ETHANOL], mz, mask, ['[M+H]+'], ['positive'])
    assert (ann[0] == UNEXPLAINED).all() and ann[1, 0, 0] < UNEXPLAINED


def test_peak_annotations_negative_mode_uses_deprotonation():
    mz, mask = _tokens([31.01839 - PROTON])
    ann = peak_annotations(FragScorer(), [ETHANOL], mz, mask, ['[M-H]-'], ['negative'])
    assert ann[0, 0, 0] < UNEXPLAINED


def test_annotation_inputs_and_baseline():
    ann = np.array([[0, 20, UNEXPLAINED, UNEXPLAINED]], np.uint8)
    expl, pen = annotation_inputs(ann)
    assert expl.tolist() == [[1.0, 1.0, 0.0, 0.0]]
    assert pen[0, 1] == pytest.approx(0.1) and pen[0, 2] == 0.0   # 20 steps * 0.05 = penalty 1.0, scaled by 1/10
    it = np.array([[1.0, 0.25, 0.25, 0.0]], np.float32)
    mask = np.array([[True, True, True, False]])
    b = annotation_baseline(ann, it, mask)
    # explained weight 1*exp(0) + 0.25*exp(-1/5) over total weight 1.5
    assert b[0] == pytest.approx((1.0 + 0.25 * np.exp(-0.2)) / 1.5, rel=1e-5)


def test_select_decoys_prefers_same_formula_and_mixes_hard_and_random():
    rng = np.random.default_rng(0)
    pool = pd.DataFrame({'smiles': [f'C{"C" * i}O' for i in range(40)],
                         'formula': ['A'] * 30 + ['B'] * 10})
    tani = np.linspace(0.0, 1.0, 40).astype(np.float32)
    idx = select_decoys(pool['formula'].to_numpy(), tani, 'A', 8, rng)
    assert len(idx) == 8 and len(set(idx.tolist())) == 8
    assert (idx < 30).all()                       # enough same-formula rows: no other formula used
    assert {29, 28, 27, 26} <= set(idx.tolist())  # half of them are the nearest by Tanimoto
    idx = select_decoys(pool['formula'].to_numpy(), tani, 'B', 20, rng)
    assert set(range(30, 40)) <= set(idx.tolist()) and len(idx) == 20   # all 10 same-formula, filled with others
    assert len(select_decoys(pool['formula'].to_numpy()[:3], tani[:3], 'A', 8, rng)) == 3


def test_judge_model_shapes_loss_and_candidate_sensitivity():
    torch = pytest.importorskip('torch')
    from casmi.judge import IsomerJudge, JudgeConfig, list_loss, score_lists
    torch.manual_seed(0)
    cfg = JudgeConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, cand_hidden=32, dropout=0.0)
    model = IsomerJudge(cfg).train(False)
    b, c, n = 2, 3, 8
    tok = {'mz': torch.rand(b, n) * 300, 'it': torch.rand(b, n), 'mask': torch.ones(b, n, dtype=torch.bool),
           'prec': torch.tensor([300.0, 310.0]), 'adduct': torch.zeros(b, dtype=torch.long),
           'mode': torch.zeros(b, dtype=torch.long)}
    fp = (torch.rand(b, c, cfg.n_bits) > 0.9).float()
    ann = torch.randint(0, 256, (b, c, n), dtype=torch.uint8)
    s = score_lists(model, tok, fp, ann)
    assert s.shape == (b, c)
    ann2 = ann.clone()
    ann2[0, 1] = UNEXPLAINED
    s2 = score_lists(model, tok, fp, ann2)
    assert not torch.allclose(s[0, 1], s2[0, 1]) and torch.allclose(s[1], s2[1], atol=1e-5)
    valid = torch.tensor([[True, True, True], [True, True, False]])
    loss = list_loss(s, valid)
    assert loss.ndim == 0 and torch.isfinite(loss)
    # the truth is candidate 0: a list scored with the truth far ahead has a lower loss
    good = torch.tensor([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    bad = torch.tensor([[0.0, 10.0, 0.0], [0.0, 10.0, 0.0]])
    assert list_loss(good, valid) < list_loss(bad, valid)
    # padded candidates never affect the loss
    assert list_loss(torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 99.0]]), valid) == pytest.approx(
        float(list_loss(torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, -99.0]]), valid)))


def test_judge_save_load_roundtrip_and_encoder_init(tmp_path):
    torch = pytest.importorskip('torch')
    from casmi.encoder import EncoderConfig, SpectrumEncoder, save_encoder
    from casmi.judge import IsomerJudge, JudgeConfig, init_from_encoder, load_judge, save_judge
    torch.manual_seed(0)
    cfg = JudgeConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, cand_hidden=32)
    model = IsomerJudge(cfg)
    save_judge(model, cfg, tmp_path / 'j', {'note': 'x'})
    again, cfg2 = load_judge(tmp_path / 'j')
    assert cfg2 == cfg and not again.training
    for (k, a), (_, b) in zip(model.state_dict().items(), again.state_dict().items()):
        assert torch.equal(a, b), k
    ecfg = EncoderConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64)
    enc = SpectrumEncoder(ecfg)
    save_encoder(enc, ecfg, tmp_path / 'e', {})
    n = init_from_encoder(model, tmp_path / 'e')
    assert n > 0
    w = model.peak_proj.weight
    assert torch.equal(w[:, :enc.peak_proj.weight.shape[1]], enc.peak_proj.weight) and (w[:, -2:] == 0).all()
    assert torch.equal(model.encoder.layers[0].linear1.weight, enc.encoder.layers[0].linear1.weight)


def test_list_metrics_truth_is_candidate_zero_and_ties_are_pessimistic():
    from casmi.judge_data import list_metrics
    scores = np.array([[3.0, 1.0, 2.0], [1.0, 2.0, 9.0], [1.0, 1.0, 0.0]])
    valid = np.array([[True, True, True], [True, True, False], [True, True, True]])
    m = list_metrics(scores, valid)
    assert m['n'] == 3 and m['top1'] == pytest.approx(1 / 3)
    assert m['mrr'] == pytest.approx((1.0 + 0.5 + 0.5) / 3)
