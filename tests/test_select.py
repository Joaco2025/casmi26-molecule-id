"""Candidate selection: which rows of the rule-ordered frame reach the learned ranker."""
import numpy as np
import pandas as pd

from casmi.select import select_rows, selection_mask


def test_selection_mask_unions_rule_coco_and_encoder_up_to_the_total():
    n = 10
    coco = np.zeros(n)
    coco[7] = 1
    enc = np.array([0, 0, 0, 0.1, 0.9, 0.2, 0.8, 0.3, 0.95, 0.5])
    keep = selection_mask(n, coco, enc, n_rule=3, n_total=6)
    assert keep.tolist() == [True, True, True, False, True, False, False, True, True, False]   # rule 0-2, coco 7, enc 8, 4
    assert selection_mask(n, coco, None, n_rule=3, n_total=6).sum() == 4                       # no spectrum: rule + coco
    assert selection_mask(n, coco, enc, n_rule=3, n_total=6, coco=False).sum() == 6
    assert selection_mask(n, coco, enc, n_rule=3, n_total=3).tolist() == [True] * 3 + [False] * 4 + [True] + [False] * 2
    assert selection_mask(4, None, enc[:4], n_rule=3, n_total=100).all()                        # total above the frame


def _frame(n):
    f = pd.DataFrame({'smiles': [f's{i}' for i in range(n)], 'in_coconut': np.zeros(n), 'rule_rank': np.arange(n, dtype=float),
                      'fp_row': np.arange(n)})
    fps = np.zeros((n, 32), np.uint64)
    for i in range(n):
        fps[i, 0] = np.uint64(1) << np.uint64(i % 60)      # one distinct bit per row
    f.attrs['fps'] = fps
    return f


def test_select_rows_moves_selection_to_the_front_and_keeps_alignment():
    f = _frame(8)
    probs = np.zeros(2048, np.float32)
    probs[6] = 1.0                                           # the encoder predicts exactly row 6's bit
    out, k = select_rows(f, probs, n_rule=2, n_total=3, coco=False)
    assert k == 3 and out['smiles'].tolist()[:3] == ['s0', 's1', 's6']
    assert out['smiles'].tolist()[3:] == ['s2', 's3', 's4', 's5', 's7']      # the rest keeps the rule order
    assert out['rule_rank'].tolist()[:3] == [0.0, 1.0, 6.0] and out['fp_row'].tolist()[:3] == [0, 1, 6]
    assert out.attrs['fps'] is f.attrs['fps'] and f['smiles'].tolist()[2] == 's2'   # input untouched
    same, k = select_rows(f, probs, n_rule=8, n_total=20)
    assert same is f and k == 8
    out, k = select_rows(f, None, n_rule=2, n_total=5, coco=True)                  # no encoder: rule only
    assert k == 2 and out['smiles'].tolist() == f['smiles'].tolist()


def test_single_mode_total_switch(monkeypatch):
    from casmi import select
    pos = pd.DataFrame({'ionization_mode': ['positive', 'positive']})
    both = pd.DataFrame({'ionization_mode': ['positive', 'negative']})
    assert select.is_single_mode(pos) and not select.is_single_mode(both)
    assert not select.is_single_mode(pd.DataFrame({'ionization_mode': []}))
    monkeypatch.setattr(select, 'SINGLE_MODE_TOTAL', None)                           # default: unchanged
    assert select.total_for(pos, 800) == 800 and select.total_for(both, 800) == 800
    monkeypatch.setattr(select, 'SINGLE_MODE_TOTAL', 1600)
    assert select.total_for(pos, 800) == 1600 and select.total_for(both, 800) == 800
    assert select.total_for(pos, 800, single_total=1200) == 1200
    monkeypatch.setattr(select, 'SINGLE_MODE_TOTAL', 400)                            # never below the model's total
    assert select.total_for(pos, 800) == 800


def test_single_mode_total_from_env(monkeypatch):
    import importlib

    from casmi import select
    monkeypatch.setenv('CASMI_SELECT_SINGLE_TOTAL', '1600')
    assert importlib.reload(select).SINGLE_MODE_TOTAL == 1600
    monkeypatch.delenv('CASMI_SELECT_SINGLE_TOTAL')
    assert importlib.reload(select).SINGLE_MODE_TOTAL is None
