import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location('slate_slots', Path(__file__).resolve().parents[1] / 'scripts/slate_slots.py')
ss = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ss)


def test_dedup_rows_keeps_best_row_per_identity_and_drops_none():
    idents = ['A', 'B', 'A', None, 'C']
    score = np.array([1.0, 5.0, 9.0, 10.0, 2.0])
    assert ss.dedup_rows(idents, score) == [2, 1, 4]


def test_rr_at_cuts_at_k():
    assert ss.rr_at(['A', 'B', 'C'], 'B') == 0.5
    assert ss.rr_at(['A', 'B', 'C'], 'C', k=2) == 0.0
    assert ss.rr_at(['A'], 'Z') == 0.0


def test_round_robin_keeps_rank1_and_interleaves_families():
    fam = ['x', 'x', 'x', 'y', 'z', 'y']
    # families ordered by their best remaining member: x (pos 1), y (pos 3), z (pos 4)
    assert ss.round_robin(fam) == [0, 1, 3, 4, 2, 5]
    # rank 1's family goes last in every round
    assert ss.round_robin(fam, others_first=True) == [0, 3, 4, 1, 5, 2]


def test_round_robin_with_one_family_is_identity():
    assert ss.round_robin(['a'] * 4) == [0, 1, 2, 3]
    assert ss.round_robin(['a'] * 4, others_first=True) == [0, 1, 2, 3]


def test_mmr_zero_lambda_is_identity_and_penalty_promotes_dissimilar():
    z = np.array([2.0, 1.0, 0.9, 0.0])
    sim = np.eye(4)
    sim[0, 1] = sim[1, 0] = 1.0                 # item 1 is a copy of rank 1
    assert ss.mmr(z, sim, 0.0) == [0, 1, 2, 3]
    assert ss.mmr(z, sim, 0.5) == [0, 2, 1, 3]  # 1 - 0.5 = 0.5 < 0.9
    assert ss.mmr(z, sim, 0.5, k=2) == [0, 2, 1, 3]   # after k picks, the rest in base order


def test_reserved_slots():
    gen = [0, 0, 0, 1, 1]
    formula = ['F', 'F', 'G', 'F', 'G']
    assert ss.reserved(gen, formula) == [0, 3, 2, 1, 4]
    # no generated and no other formula: identity
    assert ss.reserved([0, 0, 0], ['F', 'F', 'F']) == [0, 1, 2]
    # best generated already has a different formula: rank 3 takes the next different-formula one
    assert ss.reserved([0, 0, 1, 0], ['F', 'F', 'G', 'H']) == [0, 2, 3, 1]


def test_reverse_tail_reverses_ranks_2_to_k_only():
    assert ss.reverse_tail(6, k=4) == [0, 3, 2, 1, 4, 5]
    assert ss.reverse_tail(2, k=25) == [0, 1]


def test_rank_contributions():
    c = ss.rank_contributions([1, 2, 6, None, 30])
    assert c == {'hit1': 0.2, 'r1': 0.2, 'r2_5': 0.5 / 5, 'r6_25': (1 / 6) / 5, 'in_list': 0.8}
