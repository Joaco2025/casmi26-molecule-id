"""casmi.net_stage: leader-safe test-test molecular network post-process (public lineage N-1c + D-L1, rank 1 locked)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi import net_stage as ns
from casmi.fingerprints import morgan_packed, tanimoto_matrix

FRAGS = np.array([60.05, 72.08, 85.03, 97.11, 110.06, 123.04, 140.09])
INTS = np.array([20., 35., 50., 100., 60., 40., 25.])
OTHER = np.array([51.02, 66.13, 79.07, 93.17, 117.09, 131.12, 149.15])


def _spec_rows(rows):
    """rows: (molecule_id, adduct, precursor, mzs, ints)."""
    return pd.DataFrame({'molecule_id': [r[0] for r in rows], 'adduct': [r[1] for r in rows],
                         'precursor_mz': [r[2] for r in rows], 'ms2_mzs': [np.asarray(r[3], float) for r in rows],
                         'ms2_normalized_intensities': [np.asarray(r[4], float) for r in rows]})


def _test_frame():
    # a, b: same fragments (b = a + CH2 at the precursor) -> edge, delta 14.01565 (a known edit)
    # c: unrelated fragments; d: same fragments as a but only [M+Na]+ (not a network adduct) -> no edge
    return _spec_rows([
        ('a', '[M+H]+', 200.0, FRAGS, INTS),
        ('b', '[M+H]+', 214.01565, FRAGS, INTS),
        ('c', '[M+H]+', 200.0, OTHER, INTS),
        ('d', '[M+Na]+', 222.0, FRAGS, INTS),
    ])


# ---------------------------------------------------------------- spectra

def test_consensus_pools_spectra_max_normalised_rounds_bins_and_drops_near_precursor():
    s = ns.consensus([(np.array([50.004, 60.0, 99.0]), np.array([10., 5., 100.])),
                      (np.array([50.001, 70.0]), np.array([4., 2.]))], prec=100.0, n_peaks=120)
    mz, amp, prec = s
    assert prec == 100.0
    # 99.0 >= 100 - 1.5 is dropped; 50.004 and 50.001 round to the same 0.01 bin (max of 0.1 and 1.0 = 1.0)
    assert np.allclose(mz, [50.0, 60.0, 70.0])
    raw = np.sqrt(np.array([1.0, 0.05, 0.5]))
    assert np.allclose(amp, raw / np.linalg.norm(raw))


def test_consensus_keeps_the_strongest_bins_only():
    mz, amp, _ = ns.consensus([(np.array([10., 20., 30., 40.]), np.array([1., 4., 3., 2.]))], prec=100.0, n_peaks=2)
    assert np.allclose(mz, [20., 30.])


def test_consensus_empty_returns_none():
    assert ns.consensus([(np.array([99.5]), np.array([1.]))], prec=100.0) is None
    assert ns.consensus([], prec=100.0) is None


def test_build_spectra_keeps_network_adducts_and_allowed_molecules_with_median_precursor():
    df = pd.concat([_test_frame(), _spec_rows([('a', '[M+H]+', 200.002, FRAGS, INTS)])], ignore_index=True)
    sp = ns.build_spectra(df, allowed={'a', 'b', 'd'})
    assert set(sp) == {'a', 'b'}                        # c not allowed, d has no network adduct
    assert set(sp['a']) == {'[M+H]+'}
    assert sp['a']['[M+H]+'][2] == pytest.approx(200.001)


# ---------------------------------------------------------------- prefilter and graph

def test_bound_matrix_is_an_upper_bound_of_the_modified_cosine():
    rng = np.random.default_rng(0)
    specs = []
    for _ in range(25):
        prec = float(rng.uniform(250, 300))
        base = np.round(np.sort(rng.choice(np.arange(5000, 20000), 12, replace=False) / 100.0), 2)
        if specs and rng.random() < 0.5:   # analog of an earlier spectrum: some peaks shifted with the precursor
            mz0, _, p0 = specs[int(rng.integers(len(specs)))]
            shift = prec - p0
            base = np.round(np.sort(np.where(rng.random(mz0.size) < 0.5, mz0 + shift, mz0)), 2)
            base = base[base < prec - 1.5]
        amp = rng.random(base.size) + 0.05
        specs.append((base, amp / np.linalg.norm(amp), prec))
    S = ns.bound_matrix(specs, specs).toarray()
    for i, a in enumerate(specs):
        for j, b in enumerate(specs):
            cos, _ = ns.mcos(a, b)
            assert S[i, j] >= cos - 1e-9


def test_spectral_graph_links_analogs_in_a_shared_adduct_only():
    sp = ns.build_spectra(_test_frame())
    graph, deltas, stats = ns.spectral_graph(sp)
    assert graph == {'a': [('b', pytest.approx(1.0))], 'b': [('a', pytest.approx(1.0))]}
    d, pa, pb = deltas[('a', 'b')]
    assert d == pytest.approx(14.01565) and pa == 200.0 and pb == pytest.approx(214.01565)
    assert stats['edges'] == 1


def test_spectral_graph_needs_min_matched_peaks():
    df = _spec_rows([('a', '[M+H]+', 200.0, FRAGS[:5], INTS[:5]), ('b', '[M+H]+', 200.0, FRAGS[:5], INTS[:5])])
    graph, _, _ = ns.spectral_graph(ns.build_spectra(df), min_matched=6)
    assert graph == {}
    graph, _, _ = ns.spectral_graph(ns.build_spectra(df), min_matched=5)
    assert set(graph) == {'a', 'b'}


def test_edit_plausible():
    assert ns.edit_plausible(14.01565, 200.0, 214.0)
    assert ns.edit_plausible(0.004, 200.0, 200.0)
    assert ns.edit_plausible(162.0528, 500.0, 662.0)
    assert not ns.edit_plausible(7.3, 200.0, 207.3)


# ---------------------------------------------------------------- library anchors

def _lib(rows):
    """rows: (src, ident, smiles, struct_mass, adduct, mzs, sqrt-L2 intensities) -> SpectralLibrary-like object."""
    n, width = len(rows), 64
    mz = np.zeros((n, width), np.float32)
    it = np.zeros((n, width), np.float32)
    npk = np.zeros(n, np.int16)
    for i, r in enumerate(rows):
        k = len(r[5])
        w = np.sqrt(np.asarray(r[6], float))
        mz[i, :k], it[i, :k], npk[i] = r[5], w / np.linalg.norm(w), k
    meta = pd.DataFrame({'row': np.arange(n), 'src': [r[0] for r in rows], 'ik': [r[1] for r in rows],
                         'smiles': [r[2] for r in rows], 'struct_mass': [r[3] for r in rows],
                         'adduct': [r[4] for r in rows], 'mode': 'positive'})
    return SimpleNamespace(mz=mz, it=it, npk=npk, meta=meta)


def test_library_index_builds_consensus_per_identity_and_adduct_with_exclusions():
    m = 200.0 - 1.007276
    lib = _lib([(5, 'IK_A', 'CCO', m, '[M+H]+', FRAGS, INTS),
                (1, 'IK_A', 'OCC', m, '[M+H]+', FRAGS[:3], INTS[:3] * 4),     # first row in file order
                (2, 'IK_B', 'CCN', m, '[M+H]+', OTHER, INTS),
                (3, 'IK_C', 'CCC', m, '[M+Na]+', FRAGS, INTS),             # not a network adduct
                (4, 'IK_D', 'CCS', m, '[M+H]+', FRAGS, INTS)])
    idx = ns.library_index(lib, exclude_rows=np.array([2]), exclude_idents={'IK_D'}, max_rows=8)
    lab = idx['spectra']['[M+H]+']
    assert list(lab['ident']) == ['IK_A']
    assert idx['structures'] == {'IK_A': 'OCC'}             # smiles of the first row in file order
    k = lab['ptr'][1] - lab['ptr'][0]
    assert k == len(FRAGS)                                  # both rows pooled
    assert lab['prec'][0] == pytest.approx(200.0)
    one = ns.library_index(lib, max_rows=1)['spectra']['[M+H]+']
    assert list(one['ident']) == ['IK_A', 'IK_B', 'IK_D']
    assert one['ptr'][1] - one['ptr'][0] == 3              # only the first row (src 1) of IK_A


def test_library_index_consensus_equals_the_test_side_consensus():
    m = 200.0 - 1.007276
    lib = _lib([(0, 'IK_A', 'CCO', m, '[M+H]+', FRAGS, INTS)])
    lab = ns.library_index(lib)['spectra']['[M+H]+']
    test = ns.consensus([(FRAGS, INTS)], prec=200.0)
    assert np.allclose(lab['mz'], test[0]) and np.allclose(lab['amp'], test[1], atol=1e-6)


def test_library_edges_find_anchors_and_keep_the_best_k():
    m = 200.0 - 1.007276
    lib = _lib([(0, 'IK_A', 'CCO', m, '[M+H]+', FRAGS, INTS),
                (1, 'IK_B', 'CCN', m + 14.01565, '[M+H]+', FRAGS, INTS * np.linspace(1, 2, 7)),
                (2, 'IK_C', 'CCC', m, '[M+H]+', OTHER, INTS)])
    idx = ns.library_index(lib)
    sp = ns.build_spectra(_test_frame(), allowed={'a', 'c'})
    edges, stats = ns.library_edges(sp, idx['spectra'], k=1)
    assert [e[0] for e in edges['a']] == ['IK_A']
    assert edges['a'][0][1] == pytest.approx(1.0, abs=1e-6)
    assert [e[0] for e in edges['c']] == ['IK_C']
    edges2, _ = ns.library_edges(sp, idx['spectra'], k=5)
    assert [e[0] for e in edges2['a']] == ['IK_A', 'IK_B']
    assert edges2['a'][1][2] == pytest.approx(14.01565, abs=1e-3)    # precursor difference kept for the edit rule


# ---------------------------------------------------------------- scores and orders

def test_network_scores_follow_the_recipe():
    lists = {'a': ['CCO', 'CCCCCC', 'c1ccccc1O'], 'b': ['c1ccccc1O', 'CCO']}
    graph = {'a': [('b', 0.8)], 'b': [('a', 0.8)]}
    deltas = {('a', 'b'): (7.3, 200.0, 207.3)}                      # no known edit
    fp = ns.FpCache()
    s = ns.network_scores(lists, graph, deltas, fp, mass=False)
    T = tanimoto_matrix(morgan_packed(['c1ccccc1O', 'CCO']), morgan_packed(lists['a'])).astype(float)
    expect = 0.8 ** 4 * (2 / 3 * T[0] + 1 / 3 * T[1])
    assert np.allclose(s['a'], expect, atol=1e-6)
    s2 = ns.network_scores(lists, graph, deltas, fp, mass=True)
    assert np.allclose(s2['a'], 0.5 * expect, atol=1e-6)
    anchors = {'a': [('IK_X', 0.9, 14.01565, 200.0, 214.01565)]}
    s3 = ns.network_scores(lists, {}, {}, fp, lib_edges=anchors, structures={'IK_X': 'c1ccccc1O'}, mass=True)
    assert np.allclose(s3['a'], 0.9 ** 4 * T[0], atol=1e-6)
    assert 'b' not in s3


def test_rerank_combines_z_scores_and_keeps_constant_votes_in_place():
    lists = {'m': ['p', 'q', 'r', 's'], 'n': ['x', 'y']}
    out = ns.rerank(lists, {'m': np.array([0., 0., 1., 0.]), 'n': np.array([1., 1.])}, lam=1.0)
    base = -np.log(np.arange(1, 5))
    zb = (base - base.mean()) / base.std()
    v = np.array([0., 0., 1., 0.])
    comb = zb + (v - v.mean()) / v.std()
    assert out['m'] == [lists['m'][i] for i in np.argsort(-comb, kind='stable')]
    assert out['n'] == ['x', 'y']
    assert ns.rerank(lists, {}, lam=0.35) == lists


def test_lock_first_keeps_the_input_leader():
    base = {'m': ['p', 'q', 'r', 's']}
    assert ns.lock_first(base, {'m': ['r', 'p', 's', 'q']}) == {'m': ['p', 'r', 's', 'q']}
    with pytest.raises(ValueError):
        ns.lock_first(base, {'m': ['p', 'q', 'r', 'z']})


def test_rerank_network_two_steps_locked_leader_and_stats():
    lists = {'a': ['CCO', 'CCCCCC', 'c1ccccc1O', 'CCN'], 'b': ['c1ccccc1O', 'CCO', 'CC'], 'c': ['CC', 'CCC']}
    sp = ns.build_spectra(_test_frame())
    out, stats = ns.rerank_network(lists, sp, lam=1.0, steps=1)
    assert out['a'][0] == 'CCO' and out['a'][1] == 'c1ccccc1O'      # the neighbour's answer climbs, leader locked
    assert out['c'] == lists['c']                                   # no edge: untouched
    assert all(sorted(out[m]) == sorted(lists[m]) for m in lists)
    assert stats['leader_changes'] == 0 and stats['edges'] == 1 and stats['with_edges'] == 2
    assert stats['lists_changed'] == sum(out[m] != lists[m] for m in lists)


def test_rerank_network_second_step_uses_the_first_step_lists_as_evidence():
    lists = {'a': ['CCO', 'CCCCCC', 'c1ccccc1O', 'CCN'], 'b': ['CCCCCCCC', 'c1ccccc1N', 'CC']}
    sp = ns.build_spectra(_test_frame())
    fp = ns.FpCache()
    graph, deltas, _ = ns.spectral_graph(sp)
    s1 = ns.network_scores(lists, graph, deltas, fp)
    step1 = ns.rerank(lists, s1, 1.0)
    s2 = ns.network_scores(lists, graph, deltas, fp, evidence=step1)
    expect = ns.lock_first(lists, ns.rerank(lists, s2, 1.0))
    out, _ = ns.rerank_network(lists, sp, lam=1.0, steps=2)
    assert out == expect


# ---------------------------------------------------------------- stage wrapper

def _sub(lists):
    return pd.DataFrame({'molecule_id': list(lists), 'smiles': [';'.join(v) for v in lists.values()]})


def test_apply_stage_reorders_ranks_2_to_25_only():
    lists = {'a': ['CCO', 'CCCCCC', 'c1ccccc1O', 'CCN'], 'b': ['c1ccccc1O', 'CCO', 'CC'], 'c': ['CC', 'CCC']}
    sub = _sub(lists)
    new, stats = ns.apply_stage(sub, _test_frame(), lib=None, cfg={'lam': 1.0, 'steps': 1})
    assert stats['status'] == 'applied' and stats['leader_changes'] == 0
    assert list(new['molecule_id']) == list(sub['molecule_id'])
    for (m, before), after in zip(lists.items(), new['smiles']):
        after = after.split(';')
        assert after[0] == before[0] and sorted(after) == sorted(before)
    assert new['smiles'].iat[0].split(';')[1] == 'c1ccccc1O'


def test_apply_stage_uses_library_anchors_when_given():
    m = 200.0 - 1.007276
    lib = _lib([(0, 'IK_A', 'c1ccccc1O', m, '[M+H]+', OTHER, INTS)])
    lists = {'c': ['CCO', 'CCCCCC', 'c1ccccc1O', 'CCN']}
    new, stats = ns.apply_stage(_sub(lists), _test_frame(), lib=lib, cfg={'lam': 1.0})
    assert stats['with_anchors'] == 1 and stats['edges'] == 0
    assert new['smiles'].iat[0].split(';')[:2] == ['CCO', 'c1ccccc1O']
    same, st2 = ns.apply_stage(_sub(lists), _test_frame(), lib=lib, cfg={'lam': 1.0, 'anchors': False})
    assert same is not None and st2['lists_changed'] == 0


def test_apply_stage_is_fail_safe():
    sub = _sub({'a': ['CCO', 'CC'], 'b': ['CC', 'CCO']})
    new, stats = ns.apply_stage(sub, _test_frame().drop(columns=['ms2_mzs']), lib=None)
    assert new is sub and stats['status'].startswith('failed')
    new, stats = ns.apply_stage(sub, _test_frame(), lib=None, cfg={'budget_s': -1.0})
    assert new is sub and 'TimeoutError' in stats['status']


def test_apply_stage_returns_the_same_object_when_nothing_changes():
    sub = _sub({'c': ['CC', 'CCC']})
    new, stats = ns.apply_stage(sub, _test_frame(), lib=None)
    assert new is sub and stats['status'] == 'applied' and stats['lists_changed'] == 0
