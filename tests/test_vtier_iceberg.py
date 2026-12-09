import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import vtier_iceberg as vi  # noqa: E402


def test_top_by_ranks_within_molecule_and_cuts():
    df = pd.DataFrame({'variant': ['a'] * 4 + ['b'] * 2, 'seed': [0] * 6, 'molecule_id': ['m'] * 6,
                       'su': [1.0, 3.0, 2.0, 3.0, 0.5, 0.7]})
    out = vi.top_by(df, 'su', 2)
    a = out[out['variant'] == 'a']
    assert list(a['su']) == [3.0, 3.0] and list(a['trank']) == [1, 2]   # ties stable: first row first
    assert list(out[out['variant'] == 'b']['su']) == [0.7, 0.5]


def test_zstats_finite_and_degenerate():
    mu, sd = vi.zstats([1.0, 3.0, np.nan])
    assert mu == 2.0 and sd == 1.0
    assert vi.zstats([np.nan, 2.0]) == (0.0, 1.0)            # fewer than 2 finite values
    assert vi.zstats([2.0, 2.0]) == (2.0, 1.0)               # no spread


def test_insert_at_shifts_and_truncates():
    lst = [f'x{i}' for i in range(25)]
    new = vi.insert_at(lst, 't', 2)
    assert new[:3] == ['x0', 't', 'x1'] and len(new) == 25 and new[-1] == 'x23'
    assert vi.insert_at(lst, 'x5', 2) == lst                 # already in the list: unchanged
    assert vi.insert_at(['a'], 't', 3) == ['a', 't']         # short list: appended


def test_rule_insert_threshold():
    lst = ['a', 'b', 'c']
    assert vi.rule_insert(lst, 't', 2, 1.6, 1.5) == ['a', 't', 'b', 'c']
    assert vi.rule_insert(lst, 't', 2, 1.4, 1.5) == lst
    assert vi.rule_insert(lst, 't', 2, np.nan, 1.5) == lst
    assert vi.rule_insert(lst, None, 2, 9.0, 1.5) == lst


def test_rule_lead_margin():
    lst = ['a', 'b']
    assert vi.rule_lead(lst, 't', 2.0, 0.5, 1.0) == ['t', 'a', 'b']
    assert vi.rule_lead(lst, 't', 1.4, 0.5, 1.0) == lst
    assert vi.rule_lead(lst, 't', np.nan, 0.5, 1.0) == lst


def test_leader_counts():
    assert vi.leader_counts(['t', 'a'], ['a', 't'], 't') == (True, False, True)
    assert vi.leader_counts(['t', 'a'], ['a', 't'], 'a') == (True, True, False)
    assert vi.leader_counts(['a', 't'], ['a'], 'a') == (False, False, False)


def test_rr_of():
    assert vi.rr_of(['a', 'b'], 'b') == 0.5
    assert vi.rr_of(['a'], 'z') == 0.0
    assert vi.rr_of([f'x{i}' for i in range(30)], 'x26') == 0.0   # beyond 25


def test_merge_model_head_only_and_caps():
    lst = ['a', 'b', 'c', 'd']
    s = [3.0, 2.0, 1.0]                                      # model scores of the first K=3 list rows
    # tier t1 beats the leader by 0.5: enters at 1 only with first margin < 0.5
    out = vi.merge_model(lst, s, ['t1', 't2'], [3.5, 1.5], 1.0, 0.0, 2)
    assert out[0] == 'a' and out[1] == 't1'                  # blocked at 1, takes rank 2 (beats b with margin 0)
    assert out.index('t2') == 3                              # beats c (1.0) -> before c
    assert vi.merge_model(lst, s, ['t1'], [3.5], 0.2, 0.0, 1)[0] == 't1'
    # tier rows never pass the list beyond the head
    assert vi.merge_model(lst, s, ['t1'], [0.5], 9.0, 0.0, 1) == lst
    assert vi.merge_model(lst, s, ['t1', 't2'], [3.5, 2.5], 0.2, 0.0, 1) == ['t1', 'a', 'b', 'c', 'd']


def test_recall_table():
    m = pd.DataFrame({'cname': ['c3', 'c3', 'c1'], 'trank': [1.0, 40.0, np.nan]})
    r = vi.recall_table(m, (1, 30, 50))
    assert r['c3'] == {'n': 2, 'top1': 0.5, 'top30': 0.5, 'top50': 1.0}
    assert r['c1']['top50'] == 0.0
