import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from isomer_pairs import pair_accuracy, pick_competitor  # noqa: E402


def test_pick_competitor_is_best_ranked_same_formula_non_truth():
    idents = ['A', 'T', 'B', 'C']
    formulas = ['X', 'F', 'F', 'F']
    scores = [3.0, 2.0, 2.5, 1.0]
    assert pick_competitor(idents, formulas, scores, 'T') == 2        # B: same formula, above C
    assert pick_competitor(['T', 'A'], ['F', 'X'], [1.0, 0.5], 'T') is None


def test_pair_accuracy_ties_half_and_nan_skipped():
    t = np.array([1.0, 0.2, 0.5, np.nan])
    c = np.array([0.5, 0.9, 0.5, 0.1])
    r = pair_accuracy(t, c)
    assert r['n'] == 3 and np.isclose(r['acc'], (1 + 0 + 0.5) / 3)
    assert pair_accuracy(t, c, higher_is_truth=False)['acc'] == 1 - r['acc']
