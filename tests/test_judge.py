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


def test_train_judge_helpers_and_tiny_fit(tmp_path):
    torch = pytest.importorskip('torch')
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import train_judge as tj
    from casmi.judge import JudgeConfig, load_judge

    fp = np.zeros((2, 3, 32), np.uint64)
    fp[0, 1, 0] = 5
    bits = tj.unpack_fp(fp, 2048)
    assert bits.shape == (2, 3, 2048) and bits[0, 1, :3].tolist() == [1, 0, 1] and bits.sum() == 2
    sc = np.array([[[1.0, 3.0], [3.0, 5.0], [100.0, 100.0]]])
    assert tj.mean_over_spectra(sc, np.array([2])).tolist() == [[2.0, 4.0]]

    class Lib:   # 24 spectra: peak 0 explained only by the truth of its list; identical fingerprints (nothing to memorize)
        mz = np.tile(np.array([[50.0, 80.0, 0, 0]], np.float32), (24, 1))
        it = np.tile(np.array([[1.0, 0.5, 0, 0]], np.float32), (24, 1))
        npk = np.full(24, 2, np.int16)
        meta = pd.DataFrame({'struct_mass': np.full(24, 100.0), 'adduct': ['[M+H]+'] * 24, 'mode': ['positive'] * 24})

    rng = np.random.default_rng(0)
    n, c = 24, 4
    ann = np.full((n, 1, c, 64), UNEXPLAINED, np.uint8)
    ann[:, 0, 0, 0] = 0
    d = {'is_val': np.array([False] * 16 + [True] * 8), 'rows': np.arange(n)[:, None], 'n_spec': np.ones(n, np.int16),
         'n_cand': np.full(n, c, np.int16), 'n_same': np.full(n, c - 1, np.int16),
         'fp': np.zeros((n, c, 32), np.uint64), 'ann': ann}
    cfg = JudgeConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, cand_hidden=32, dropout=0.0)
    res = tj.fit(d, Lib, cfg, tmp_path / 'out', epochs=30, batch=4, lr=3e-3, device='cpu', warmup=1, log_every=0)
    assert res['baseline']['base_top1'] == 1.0
    assert res['best']['val_top1'] == 1.0          # learns that the explained base peak marks the truth
    model, cfg2 = load_judge(tmp_path / 'out' / 'best')
    assert cfg2 == cfg and (tmp_path / 'out' / 'last' / 'judge.pt').exists()


def test_offline_rr_rebuilds_the_submission_list():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from export_topn_v31 import offline_rr
    idents = ['A', 'B', None, 'C', 'B', 'D']
    scores = [5.0, 4.0, 3.5, 3.0, 2.0, 1.0]
    excl = [False, False, False, True, False, False]
    assert offline_rr([], idents, scores, excl, 'A') == 1.0
    assert offline_rr(['X'], idents, scores, excl, 'B') == 1 / 3          # prefix, A, B
    assert offline_rr(['B'], idents, scores, excl, 'D') == 1 / 4          # B (prefix), A, [B dup, None], C, D
    assert offline_rr([], idents, scores, excl, 'C') == 1 / 3             # the excluded flag is not applied here
    assert offline_rr(['X', 'X', None], idents, scores, excl, 'A') == 0.5   # prefix is deduplicated too
    assert offline_rr(['X', 'Y'], idents, scores, excl, 'B', shortlist=3) == 0.0   # raw shortlist cut before dedup
    assert offline_rr([], idents, [1, 2, 3, 4, 5, 6], excl, 'D') == 1.0   # re-scored order
    assert offline_rr([], idents, scores, excl, None) == 0.0
    assert offline_rr([], idents, scores, excl, 'D', k=2) == 0.0


def test_judge_stage_fused_scores_only_moves_the_top_rows():
    from casmi.judge_stage import fused_scores
    scores = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    rule = np.arange(5.0)
    out = fused_scores(scores, rule, [0.0, 0.0, 10.0], top=3, lam=5.0)       # the judge prefers the 3rd row
    assert np.argsort(-out).tolist() == [2, 0, 1, 3, 4]
    assert out[3] == 2.0 and out[4] == 1.0 and out[:3].min() > 2.0            # tail untouched and below the head
    same = fused_scores(scores, rule, [1.0, 1.0, 1.0], top=3, lam=5.0)        # a flat judge keeps the order
    assert np.argsort(-same).tolist() == [0, 1, 2, 3, 4]
    nan = fused_scores(scores, rule, [np.nan, np.nan, np.nan], top=3, lam=1.0)
    assert np.argsort(-nan).tolist() == [0, 1, 2, 3, 4]
    ties = fused_scores(np.array([1.0, 1.0, 1.0]), np.array([2.0, 0.0, 1.0]), [0.0, 0.0, 9.0], top=2, lam=1.0)
    assert ties[0] < min(ties[1], ties[2])           # head = the two rows with the best rule_rank (rows 1 and 2)
    assert fused_scores(np.array([3.0]), np.array([0.0]), [1.0], top=5, lam=1.0).tolist() == [3.0]


def test_judge_score_select_rows_keeps_only_the_listed_rows_of_one_variant():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from judge_score import select_rows
    cands = pd.DataFrame({'seed': [0, 0, 0, 1, 1], 'molecule_id': ['a', 'a', 'a', 'b', 'b'],
                          'smiles': ['C', 'CC', 'CCC', 'N', 'C'], 'base_rank': [0, 1, 2, 0, 1]})
    rows = pd.DataFrame({'variant': ['v31', 'v31', 'v2h', 'v31'], 'seed': [0, 0, 0, 1],
                         'molecule_id': ['a', 'a', 'a', 'b'], 'smiles': ['CCC', 'C', 'CC', 'C']})
    got = select_rows(cands, rows, 'v31')
    assert sorted(map(tuple, got[['seed', 'molecule_id', 'smiles']].itertuples(index=False))) == \
        [(0, 'a', 'C'), (0, 'a', 'CCC'), (1, 'b', 'C')]
    dup = pd.concat([cands, cands.iloc[[0]]], ignore_index=True)      # duplicated export rows are scored once
    assert len(select_rows(dup, rows, 'v31')) == 3


# ---------------------------------------------------------------- hard negatives (judge_hard_negatives_2026-12-01)

def test_select_decoys_tiered_nearest_same_formula_first_then_random_pool():
    from casmi.judge_data import select_decoys_tiered
    rng = np.random.default_rng(0)
    formulas = np.array(['A'] * 30 + ['B'] * 10, dtype=object)
    tani = np.linspace(0.0, 1.0, 40)
    idx, tier = select_decoys_tiered(formulas, tani, 'A', 20, 5, rng)
    assert len(idx) == 20 and len(set(idx.tolist())) == 20 and len(tier) == 20
    assert idx[:5].tolist() == [29, 28, 27, 26, 25] and (tier[:5] == 1).all()   # nearest same-formula, in order
    assert (tier[5:] == 2).all() and (idx < 30).all()          # the pool: enough same-formula rows, no other formula
    idx, tier = select_decoys_tiered(formulas, tani, 'B', 20, 5, rng)
    assert idx[:5].tolist() == [39, 38, 37, 36, 35]
    assert set(range(30, 40)) <= set(idx.tolist()) and len(idx) == 20   # all of B, filled with A at random
    assert (tier[5:] == 2).all()
    idx, tier = select_decoys_tiered(formulas[:3], tani[:3], 'A', 20, 5, rng)   # small window: everything, hard first
    assert idx.tolist() == [2, 1, 0] and tier.tolist() == [1, 1, 1]
    idx, tier = select_decoys_tiered(formulas, tani, 'C', 4, 5, rng)   # no same-formula row: all pool
    assert len(idx) == 4 and (tier == 2).all()


def test_mine_select_keeps_truth_and_tani_tier_then_judge_top_then_random():
    from casmi.judge_data import TIER_MINED, TIER_RANDOM, mine_select
    rng = np.random.default_rng(0)
    #             truth  t1  t1  pool scores ...                         pad
    tier = np.array([0, 1, 1, 2, 2, 2, 2, 2, 2, -1], np.int8)
    scores = np.array([5.0, 0.0, 0.0, 1.0, 9.0, 4.0, 2.0, 3.0, 0.5, 99.0])
    cols, new = mine_select(scores, tier, n_mine=2, n_out=7, rng=rng)
    assert cols[:3].tolist() == [0, 1, 2] and new[:3].tolist() == [0, 1, 1]
    assert cols[3:5].tolist() == [4, 5] and (new[3:5] == TIER_MINED).all()   # highest judge scores of the pool
    assert len(cols) == 7 and set(cols[5:].tolist()) <= {3, 6, 7, 8} and (new[5:] == TIER_RANDOM).all()
    assert 9 not in cols.tolist()                                           # padding never selected
    cols, new = mine_select(scores, tier, n_mine=2, n_out=3, rng=rng)       # tani tier truncated to the list size
    assert cols.tolist() == [0, 1, 2]
    cols, new = mine_select(scores, tier, n_mine=20, n_out=30, rng=rng)     # pool smaller than asked: all of it
    assert sorted(cols.tolist()) == list(range(9)) and (new[3:] == TIER_MINED).all()


def test_build_judge_data_pack_keeps_tiers_only_when_present():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from build_judge_data import pack
    it = {'ik': 'AAAAAAAAAAAAAA-BBBBBBBBBB-N', 'rows': np.array([3]), 'fp': np.ones((2, 32), np.uint64),
          'ann': np.zeros((1, 2, 64), np.uint8), 'n_same': 1}
    out = pack([it], 4, 2)
    assert 'tier' not in out and 'same' not in out                      # default lists unchanged
    out = pack([{**it, 'tier': np.array([0, 1], np.int8), 'same': np.array([True, False])}], 4, 2)
    assert out['tier'].tolist() == [[0, 1, -1, -1]] and out['same'].tolist() == [[True, False, False, False]]


def test_init_from_judge_copies_every_tensor_and_checks_the_shape(tmp_path):
    torch = pytest.importorskip('torch')
    from casmi.judge import IsomerJudge, JudgeConfig, init_from_judge, save_judge
    torch.manual_seed(0)
    cfg = JudgeConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, cand_hidden=32, dropout=0.2)
    src = IsomerJudge(cfg)
    save_judge(src, cfg, tmp_path / 'j', {})
    dst = IsomerJudge(JudgeConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, cand_hidden=32, dropout=0.1))
    n = init_from_judge(dst, tmp_path / 'j')
    assert n == len(src.state_dict())
    for (k, a), (_, b) in zip(src.state_dict().items(), dst.state_dict().items()):
        assert torch.equal(a, b), k
    with pytest.raises(ValueError):
        init_from_judge(IsomerJudge(JudgeConfig(d_model=64, n_layers=1, n_heads=4, d_ff=64, cand_hidden=32)),
                        tmp_path / 'j')
