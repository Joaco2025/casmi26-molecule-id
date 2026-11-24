"""Selector measurement of the formula-conditioned encoder (scripts/recall_stages_fenc.py): pure helpers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import recall_stages_fenc as R  # noqa: E402


def test_truth_metrics_ranks_overall_within_formula_and_selection():
    score = np.array([0.1, 0.9, 0.5, 0.8, 0.7, 0.2])
    same = np.array([True, False, True, False, True, True])        # rows sharing the truth's formula
    coco = np.zeros(6)
    m = R.truth_metrics(score, t=2, same=same, coco=coco, select=(1, 3, True))
    assert m['rank'] == 3 and m['rank_f'] == 1 and m['n_f'] == 4            # 0.9, 0.8, 0.7 beat it; 0.7 within formula
    assert m['keep:top500'] and not m['keep:sel']                           # selection: rule row 0 + best two by score
    assert m['size:sel'] == 3
    m = R.truth_metrics(score, t=4, same=same, coco=np.array([0, 0, 0, 0, 1, 0.0]), select=(1, 3, True))
    assert m['keep:sel'] and m['rank'] == 2 and m['rank_f'] == 0            # kept as a COCONUT member


def test_summary_counts_missing_truths_as_misses_and_pairs_scorers():
    rows = pd.DataFrame({
        'seed': 0, 'molecule_id': list('abcd'), 'cls': ['c2p'] * 4, 'truth': list('wxyz'),
        'in_frame': [True, True, True, False],
        'A|keep:sel': [True, False, True, None], 'B|keep:sel': [True, True, True, None],
        'A|keep:top500': [True, False, False, None], 'B|keep:top500': [True, True, False, None],
        'A|rank_f': [0, 30, 5, None], 'B|rank_f': [0, 3, 5, None], 'A|rank': [0, 900, 50, None], 'B|rank': [0, 40, 50, None],
        'A|size:sel': [800, 800, 800, None], 'B|size:sel': [800, 800, 800, None]})
    s = R.summary(rows, ['A', 'B'], ref='A', n_boot=200)
    a, b = s['c2p']['A'], s['c2p']['B']
    assert a['n'] == 4 and a['recall_sel'] == pytest.approx(0.5) and b['recall_sel'] == pytest.approx(0.75)
    assert a['recall_top500'] == pytest.approx(0.25) and b['rank_f_lt10'] == pytest.approx(0.75)
    assert a['rank_f_median'] == pytest.approx(5.0) and b['top1_f'] == pytest.approx(0.25)
    d = b['vs_A']['recall_sel']
    assert d['diff'] == pytest.approx(0.25) and d['lo'] <= d['diff'] <= d['hi']
    assert 'vs_A' not in a
