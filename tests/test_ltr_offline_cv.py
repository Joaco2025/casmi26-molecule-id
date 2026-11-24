import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from ltr_offline_cv import list_rr, np_first, prefix_variants  # noqa: E402

IDS = ['A', 'B', 'T', 'D']
SC = [4.0, 3.0, 2.0, 1.0]


def test_list_rr_puts_the_prefix_first_and_deduplicates():
    assert list_rr([], IDS, SC, 'T') == 1.0 / 3
    assert list_rr(['X', 'B'], IDS, SC, 'T') == 1.0 / 4     # X, B, A, T (B not repeated)
    assert list_rr(['T'], IDS, SC, 'T') == 1.0
    assert list_rr([], IDS, SC, None) == 0.0
    assert list_rr([], IDS, SC, 'T', k=2) == 0.0


def test_prefix_variants_gate_by_cosine_and_by_agreement():
    v = prefix_variants(['X', 'Y'], ['T', 'B'], [2.0, 1.0], {'X': 0.82, 'Y': 0.97}, 'T')
    assert v['real'] == 1.0 / 3 and v['none'] == 1.0
    assert v['ge0.85'] == 0.5 and v['ge0.95'] == 0.5 and v['ge0.9'] == 0.5      # only Y survives
    assert v['agree'] == 1.0                                                    # ranker top-1 (T) not in prefix
    assert v['after1'] == 1.0
    w = prefix_variants(['T'], ['B', 'T'], [2.0, 1.0], {}, 'T')
    assert w['real'] == 1.0 and w['none'] == 0.5 and w['after1'] == 0.5 and w['agree'] == 0.5


def test_np_first_keeps_order_within_each_side():
    s = np_first([1.0, 5.0, 2.0, 4.0], [True, False, True, False])
    assert list(np.argsort(-s)) == [2, 0, 1, 3]
