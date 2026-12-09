import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import rank1_changes as R  # noqa: E402


def test_id_lists_dedupes_by_identity_and_cuts():
    imap = {'a': 'X', 'a2': 'X', 'b': 'Y', 'bad': None}
    assert R.id_lists({'m': ['a', 'a2', 'bad', 'b']}, imap) == {'m': ['X', 'Y']}


def test_compare_lists_counts_leader_and_set_changes():
    ref = {'m1': ['X', 'Y'], 'm2': ['A', 'B'], 'm3': ['P']}
    new = {'m1': ['Y', 'X'], 'm2': ['A', 'C'], 'm3': ['Q']}
    c = R.compare_lists(ref, new)
    assert c['top1_changed'] == 2 and c['top25_set_changed'] == 2
    assert c['ref_leader_mean_abs_rank_change'] == 0.5 and c['ref_leader_absent_from_new_top25'] == 1
    assert sorted(c['top1_changed_ids']) == ['m1', 'm3']


def test_rr_and_paired_ci():
    assert R.rr(['X', 'Y'], 'Y') == 0.5 and R.rr(['X'], 'Z') == 0.0
    ci = R.paired_ci([0, 0, 1, 1], [1, 0, 1, 1], n_boot=200)
    assert np.isclose(ci['diff'], 0.25) and ci['lo'] <= 0.25 <= ci['hi']
