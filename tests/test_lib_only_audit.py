import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from lib_only_audit import (best_hit, cos_bin, forced_first, ident_table, prefix_gate,  # noqa: E402
                            truth_status)
from ltr_union_cv import libhit_decoy_mask, libonly_decoy_mask  # noqa: E402


def _mol():
    # idents:      A (pool, lib 0.99, 8 peaks)  B (lib-only 0.999, 3 peaks)  C (pool, no lib)  D (generated)
    #              B also appears as a generated row (lib 0, not in pool)
    ids = ['A', 'B', 'C', 'D', 'B']
    cos = np.array([0.99, 0.999, 0.0, 0.0, 0.0])
    matched = np.array([8, 3, 0, 0, 0], float)
    in_pool = np.array([1, 0, 1, 0, 0], float)
    gen = np.array([0, 0, 0, 1, 1], float)
    return ids, cos, matched, in_pool, gen


def test_ident_table_merges_rows_of_one_identity():
    t = ident_table(*_mol())
    assert t['A'] == {'cos': 0.99, 'matched': 8.0, 'pool': True, 'lib': True, 'gen': False}
    assert t['B'] == {'cos': 0.999, 'matched': 3.0, 'pool': False, 'lib': True, 'gen': True}
    assert t['C']['pool'] and not t['C']['lib']
    assert t['D'] == {'cos': 0.0, 'matched': 0.0, 'pool': False, 'lib': False, 'gen': True}


def test_truth_status_precedence_pool_then_library_then_generated():
    t = ident_table(*_mol())
    assert truth_status(t, 'A') == 'pool'
    assert truth_status(t, 'B') == 'lib_only'        # a generated twin row does not change it
    assert truth_status(t, 'D') == 'generated'
    assert truth_status(t, 'Z') == 'absent'
    assert truth_status(t, None) == 'absent'


def test_best_hit_is_the_highest_cosine_then_most_peaks():
    t = ident_table(*_mol())
    assert best_hit(t) == ('B', 0.999, 3.0, True)
    t['A']['cos'] = 0.999                               # tie on cosine -> more matched peaks wins
    assert best_hit(t) == ('A', 0.999, 8.0, False)
    assert best_hit({'C': {'cos': 0.0, 'matched': 0.0, 'pool': True, 'lib': False, 'gen': False}}) is None


def test_forced_first_respects_threshold_peaks_and_library_only_variant():
    hit = ('B', 0.999, 3.0, True)
    assert forced_first(hit, 0.99, 0, False) == ['B']
    assert forced_first(hit, 0.99, 4, False) == []      # too few matched peaks
    assert forced_first(hit, 0.9999, 0, False) == []    # below the cosine threshold
    pool_hit = ('A', 0.99, 8.0, False)
    assert forced_first(pool_hit, 0.98, 6, False) == ['A']
    assert forced_first(pool_hit, 0.98, 6, True) == []  # only library-only hits are forced in that variant
    assert forced_first(None, 0.5, 0, False) == []


def test_prefix_gate_mirrors_the_numeric_prior_prefix():
    t = ident_table(*_mol())
    # production `_gated_first` with a number t: keep the prefix structures whose scored row has lib_cos >= t;
    # a structure without a scored row is kept; order of the prefix is unchanged
    assert prefix_gate(['B', 'A', 'X'], t, 0.995) == ['B', 'X']
    assert prefix_gate(['B', 'A'], t, 0.98) == ['B', 'A']
    assert prefix_gate([], t, 0.98) == []
    # strict variant (a proposal, not production): a structure without a scored row is dropped
    assert prefix_gate(['B', 'A', 'X'], t, 0.995, keep_unscored=False) == ['B']


def test_cos_bin_edges():
    assert [cos_bin(c) for c in (1.0, 0.98, 0.979, 0.95, 0.9, 0.85, 0.8, 0.5)] == \
        ['>=0.98', '>=0.98', '0.95-0.98', '0.95-0.98', '0.90-0.95', '0.80-0.90', '0.80-0.90', '<0.80']


def test_libonly_decoy_mask_selects_library_only_wrong_rows_of_the_named_classes():
    in_pool = np.array([0, 0, 1, 0, 0, 0])
    gen = np.array([0, 0, 0, 1, 0, 0])
    cos = np.array([0.9, 0.9, 0.9, 0.0, 0.5, 0.9])
    label = np.array([0, 1, 0, 0, 0, 0])
    cname = np.array(['v2h:c2b', 'v2h:c2b', 'v2h:c2b', 'v2h:c2b', 'v31:c2q', 'v31:c1'])
    m = libonly_decoy_mask(in_pool, gen, cos, label, cname, {'v2h:c2b', 'v31:c2q'})
    # truths, pool rows, generated rows and other classes are kept
    assert m.tolist() == [True, False, False, False, True, False]


def test_libhit_decoy_mask_takes_pool_rows_too_above_the_cosine():
    cos = np.array([0.9, 0.9, 0.79, 0.0, 0.95, np.nan])
    label = np.array([0, 1, 0, 0, 0, 0])
    cname = np.array(['v2h:c2b', 'v2h:c2b', 'v31:c2q', 'v31:c2q', 'v31:c1', 'v2h:c2b'])
    m = libhit_decoy_mask(cos, label, cname, {'v2h:c2b', 'v31:c2q'}, 0.8)
    assert m.tolist() == [True, False, False, False, False, False]
