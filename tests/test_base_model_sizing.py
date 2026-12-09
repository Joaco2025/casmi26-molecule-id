import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from base_model_sizing import (enc_beats_leader, ident_best, molecule_record, oracle_cand_rr,  # noqa: E402
                               summarise_class, tranche, truth_rank)
from weak_group_anatomy import production_list, rr_in  # noqa: E402


def test_truth_rank_dedups_and_handles_absent():
    ids = ['A', 'B', 'A', None, 'C']
    cv = np.array([0.1, 0.9, 0.95, 0.5, 0.3])
    assert truth_rank(ids, cv, 'A') == 1
    assert truth_rank(ids, cv, 'B') == 2
    assert truth_rank(ids, cv, 'C') == 3          # None skipped, duplicate A counted once
    assert truth_rank(ids, cv, 'Z') is None
    assert truth_rank(ids, cv, None) is None


def test_tranche():
    assert tranche(None) == 'a_absent'
    assert tranche(26) == 'b_gt25'
    assert tranche(25) == 'c_2_25'
    assert tranche(2) == 'c_2_25'
    assert tranche(1) == 'd_1'


def test_ident_best_takes_max_and_nan_low():
    d = ident_best(['A', 'A', 'B', None], np.array([0.2, 0.5, np.nan, 0.9]))
    assert d['A'] == 0.5
    assert d['B'] == -np.inf
    assert None not in d


def test_enc_beats_leader():
    ids = ['L', 'T', 'X']
    cv = np.array([3.0, 2.0, 1.0])
    assert enc_beats_leader(ids, cv, np.array([0.4, 0.6, 0.9]), 'T') is True
    assert enc_beats_leader(ids, cv, np.array([0.6, 0.6, 0.9]), 'T') is False   # ties are not "beats"
    assert enc_beats_leader(ids, cv, np.array([0.6, 0.6, 0.9]), 'L') is None    # truth is the leader


def test_oracle_cand_rr():
    assert oracle_cand_rr(0.0, 'a_absent', 4) == 0.25
    assert oracle_cand_rr(0.0, 'a_absent', 30) == 0.0
    assert oracle_cand_rr(0.5, 'c_2_25', 4) == 0.5
    assert oracle_cand_rr(0.0, 'a_absent', None) == 0.0


def test_molecule_record_consistent_with_production_list():
    g = pd.DataFrame({'ident': ['A', 'B', 'C', 'A'], 'cv': [0.1, 0.9, 0.5, 0.2],
                      'enc_cos': [0.9, 0.1, 0.3, 0.8], 'truth': 'A'})
    r = molecule_record(g)
    lst = production_list(['A', 'B', 'C', 'A'], np.array([0.1, 0.9, 0.5, 0.2]))
    assert r['rr'] == rr_in(lst, 'A') == 1 / 3
    assert r['rank'] == 3 and r['tranche'] == 'c_2_25'
    assert r['enc_rr'] == 1.0            # by enc_cos alone A is first
    assert r['enc_beats_leader'] is True


def test_summarise_class_buckets_and_ceilings():
    rec = pd.DataFrame({'rr': [1.0, 0.5, 0.0, 0.0], 'rank': [1, 2, 40, None],
                        'tranche': ['d_1', 'c_2_25', 'b_gt25', 'a_absent'],
                        'enc_rr': [1.0, 1.0, 0.0, 0.0], 'enc_beats_leader': [None, True, None, None]})
    s = summarise_class(rec)
    assert s['n'] == 4
    assert s['share'] == {'a_absent': 0.25, 'b_gt25': 0.25, 'c_2_25': 0.25, 'd_1': 0.25}
    assert s['mrr'] == 1.5 / 4
    assert s['mrr_from'] == {'a_absent': 0.0, 'b_gt25': 0.0, 'c_2_25': 0.5 / 4, 'd_1': 1.0 / 4}
    assert s['ceil_ranker'] == 3 / 4
    assert s['median_rank_present'] == 2.0
    assert s['ceil_cand'] == (1.5 + 0.5) / 4
    assert s['enc_beats_leader_in_c'] == 1.0
    assert s['enc_only_mrr'] == 0.5
