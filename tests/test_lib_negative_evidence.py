import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from lib_negative_evidence import demote, visible_reference  # noqa: E402

ROWS = {'A': np.array([0, 1]), 'B': np.array([2]), 'T': np.array([3, 4])}
MODE = np.array(['positive', 'negative', 'negative', 'positive', 'positive'])


def test_visible_reference_needs_a_row_in_the_query_mode_that_is_not_hidden():
    ids = ['A', 'B', 'T', 'Z']
    assert visible_reference(ids, ['positive'], ROWS, MODE, None).tolist() == [True, False, True, False]
    assert visible_reference(ids, ['positive'], ROWS, MODE, [3, 4]).tolist() == [True, False, False, False]   # truth hidden
    assert visible_reference(ids, ['positive'], ROWS, MODE, [3]).tolist() == [True, False, True, False]
    assert visible_reference(ids, ['negative', 'positive'], ROWS, MODE, [3, 4]).tolist() == [True, True, False, False]


def test_demote_sends_flagged_rows_below_the_rest_keeping_order():
    s = demote([5.0, 4.0, 3.0, 2.0], [True, False, True, False])
    assert list(np.argsort(-s)) == [1, 3, 0, 2]
