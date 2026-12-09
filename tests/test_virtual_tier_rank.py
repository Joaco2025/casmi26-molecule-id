import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import virtual_tier_rank as vr  # noqa: E402
import virtual_tier_rows as vrows  # noqa: E402


def test_honest_products_hides_parents_and_flags():
    routes = pd.DataFrame({'smiles': ['A', 'A', 'B', 'C'], 'ik14': ['a', 'a', 'b', 'c'], 'formula': ['F'] * 4,
                           'mono_mass': [1.0] * 4, 'parent_ik14': ['T', 'P', 'T', 'Q'], 'in_pool': [False] * 4})
    out = vrows.honest_products(routes, {'T'}, keep_hidden_only=False)
    assert list(out['ik14']) == ['a', 'c']                       # b only comes from the hidden truth
    assert out.set_index('ik14').loc['a', 'parents'] == ['P']
    kept = vrows.honest_products(routes, {'T'}, keep_hidden_only=True).set_index('ik14')
    assert bool(kept.loc['b', 'hidden_only']) and kept.loc['b', 'parents'] == ['T']
    assert not bool(kept.loc['a', 'hidden_only'])


def test_fill_context_like_finish_rows():
    base = pd.DataFrame({'formula': ['C7H8O', 'C7H8O', 'C6H6O'], 'in_pool': [1, 1, 0], 'n_same_formula': [3.0, 5.0, 9.0],
                         'nb_n': 4.0, 'nb_mcos_max': .5, 'nb_mcos_mean': .3, 'n_pool': 10.0, 'is_pos': 1.0,
                         'n_spectra': 2.0, 'adduct_code': 0.0})
    rows = pd.DataFrame({'formula': ['C7H8O', 'C8H10O']})
    out = vrows.fill_context(rows, base, 108.057515)
    assert list(out['n_same_formula']) == [5.0, 0.0]
    assert np.allclose(out['frac_same_formula'], [0.5, 0.0])
    assert abs(out['mass_err_ppm'].iat[0]) < 0.1
    assert out['pop'].isna().all() and (out['in_pool'] == 0).all() and (out['is_generated'] == 1).all()
    assert (out['nb_n'] == 4.0).all()


def test_rank_of():
    assert vrows.rank_of([0.1, 0.9, 0.5], [False, False, True]) == 2.0
    assert np.isnan(vrows.rank_of([0.1], [False]))


def test_merge_lists_free_and_slots():
    base, bs = ['b1', 'b2', 'b3', 'b4'], [4.0, 3.0, 2.0, 1.0]
    tier, ts = ['t1', 't2'], [3.5, 0.5]
    assert vr.merge_lists(base, bs, tier, ts, k=6) == ['b1', 't1', 'b2', 'b3', 'b4', 't2']
    assert vr.merge_lists(base, bs, tier, ts, start=3, max_tier=1, k=6) == ['b1', 'b2', 't1', 'b3', 'b4']
    # slots from rank 3: t1 (3.5) beats b3 (2.0)
    assert vr.merge_lists(base, bs, ['t1'], [3.5], start=3, k=4) == ['b1', 'b2', 't1', 'b3']
    assert vr.merge_lists(base, bs, ['t0'], [9.0], start=1, k=3) == ['t0', 'b1', 'b2']


def test_merge_lists_margins():
    base, bs = ['b1', 'b2', 'b3'], [1.0, 0.0, -1.0]
    # tier beats the leader by 0.8 < first margin 1.0: not first; next to b2 it beats it by 1.8 > margin 0.5
    assert vr.merge_lists(base, bs, ['t'], [1.8], first_margin=1.0, margin=0.5, k=3) == ['b1', 't', 'b2']
    assert vr.merge_lists(base, bs, ['t'], [2.5], first_margin=1.0, margin=0.5, k=3) == ['t', 'b1', 'b2']
    assert vr.merge_lists(base, bs, ['t'], [0.2], first_margin=1.0, margin=0.5, k=3) == ['b1', 'b2', 't']


def test_oracle_and_molecule_policies():
    assert vr.oracle_rr(0.1, True) == 0.5 and vr.oracle_rr(1.0, True) == 1.0 and vr.oracle_rr(0.2, False) == 0.2
    res = vr.molecule_policies(['b1', 'b2'], [2.0, 1.0], [2.0, 1.0], ['T'], [1.5], 'T', True, True)
    assert res['base'] == 0.0 and res['free'] == 0.5 and res['union_sort'] == 0.5 and res['oracle'] == 0.5
    assert res['lock1'] == 0.5 and res['slots_k3_m3'] == 1 / 3
    assert set(vr.policies()) <= set(res)
