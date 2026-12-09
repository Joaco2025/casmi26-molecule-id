"""Pure functions of scripts/head_rerank.py (second-stage re-ranker of the head of the production list)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import head_rerank as hr  # noqa: E402
from casmi.lbstats import class_weighted_bootstrap  # noqa: E402


def _rows(mid, idents, cvs, truth):
    return pd.DataFrame({'variant': 'v31', 'seed': 0, 'molecule_id': mid, 'ident': idents, 'cv': cvs,
                         'smiles': [f'S{mid}_{i}' for i in range(len(idents))], 'truth': truth})


def test_identity_list_dedups_skips_missing_and_cuts():
    df = _rows(1, ['A', 'B', 'A', None, 'C'], [0.9, 0.8, 0.95, 0.99, 0.1], 'B')
    lst = hr.identity_list(df, shortlist=60, max_out=25)
    assert lst['ident'].tolist() == ['A', 'B', 'C']          # None skipped, A kept at its best row
    assert lst['pos'].tolist() == [0, 1, 2]
    assert lst['cv'].tolist() == [0.95, 0.8, 0.1]
    assert hr.identity_list(df, shortlist=60, max_out=2)['ident'].tolist() == ['A', 'B']
    # the shortlist is cut on rows before deduplication (as ranker.assemble does)
    assert hr.identity_list(df, shortlist=2, max_out=25)['ident'].tolist() == ['A']


def test_molecule_table_truth_rank_margin_and_in_list():
    full = pd.concat([_rows(1, ['A', 'B', 'C'], [3.0, 2.0, 1.0], 'B'),
                      _rows(2, ['D', 'E'], [5.0, 1.0], 'Z'),
                      _rows(3, ['F', 'G'], [2.0, 1.5], 'F')], ignore_index=True)
    full['is_truth'] = full['ident'] == full['truth']
    lst = hr.identity_list(full)
    mol = hr.molecule_table(full, lst).set_index('molecule_id')
    assert mol.loc[1, 'truth_rank'] == 2 and mol.loc[2, 'truth_rank'] == 0 and mol.loc[3, 'truth_rank'] == 1
    assert bool(mol.loc[2, 'in_list']) is False and bool(mol.loc[1, 'in_list']) is True
    assert mol.loc[1, 'margin'] == pytest.approx(1.0) and mol.loc[2, 'margin'] == pytest.approx(4.0)
    assert mol['m'].tolist() == [0, 1, 2]
    assert mol.loc[1, 'rr'] == pytest.approx(0.5) and mol.loc[2, 'rr'] == 0.0


def test_band_of():
    rank = np.array([1, 2, 3, 4, 5, 6, 10, 11, 25, 0, 0])
    in_list = np.array([True] * 9 + [True, False])
    assert hr.band_of(rank, in_list).tolist() == ['1', '2', '3', '4-5', '4-5', '6-10', '6-10', '11-25', '11-25',
                                                  '26+ in list', 'absent']


def test_ceiling_rr():
    rank = np.array([1, 2, 4, 0, 11])
    base = np.array([1.0, 0.5, 0.25, 0.0, 1 / 11])
    assert hr.ceiling_rr(rank, base, 3).tolist() == pytest.approx([1.0, 1.0, 0.25, 0.0, 1 / 11])
    assert hr.ceiling_rr(rank, base, 10).tolist() == pytest.approx([1.0, 1.0, 1.0, 0.0, 1 / 11])


def test_head_features_gaps_z_and_finite_ranks():
    h = pd.DataFrame({'m': [0, 0, 0, 1, 1], 'pos': [0, 1, 2, 0, 1], 'cv': [3.0, 2.0, 0.0, 1.0, 1.0],
                      'ice': [np.nan, 0.5, 0.9, 0.2, np.nan], 'gla': [0.1, 0.2, 0.3, 0.4, 0.5],
                      'formula': ['X', 'X', 'Y', 'Z', 'Z'], 'lotus_refs': [0, 3, 0, 0, 1]})
    f = hr.head_features(h, K=3)
    assert f['gap_lead'].tolist() == pytest.approx([0.0, 1.0, 3.0, 0.0, 0.0])
    assert f['gap_next'].iloc[:2].tolist() == pytest.approx([1.0, 2.0]) and np.isnan(f['gap_next'].iat[2])
    assert f['ice_cov'].tolist() == [0, 1, 1, 1, 0]
    assert f['ice_hrank'].iloc[:3].tolist()[1:] == [2.0, 1.0] and np.isnan(f['ice_hrank'].iat[0])
    assert f['ice_ncov'].tolist() == [2, 2, 2, 1, 1]
    assert f['ice_z'].iat[2] > 0 > f['ice_z'].iat[1] and np.isnan(f['ice_z'].iat[0])
    assert f['same_formula_lead'].tolist() == [1, 1, 0, 1, 1]
    assert f['n_same_formula_head'].tolist() == [2, 2, 1, 2, 2]
    assert f['cv_soft'].groupby(f['m']).sum().tolist() == pytest.approx([1.0, 1.0])
    # K cuts the head before the features are computed
    assert len(hr.head_features(h, K=2)) == 4


def test_mass_error_is_one_value_per_formula():
    # same-formula rows whose masses came from different sources differ by ~1e-3 ppm: provenance, not chemistry
    h = pd.DataFrame({'m': [0, 0, 0, 0], 'pos': [0, 1, 2, 3], 'cv': [4.0, 3.0, 2.0, 1.0],
                      'formula': ['X', 'X', 'Y', 'X'], 'mass_err_ppm': [1.2341, 1.2349, -3.456, 1.2355]})
    f = hr.pair_diffs(hr.head_features(h, K=4), ['mass_err_ppm'])
    assert f['mass_err_ppm'].tolist() == pytest.approx([1.23, 1.23, -3.46, 1.23])
    assert f['d_mass_err_ppm'].tolist() == pytest.approx([0.0, 0.0, -4.69, 0.0])
    assert 'mass_err_raw' not in hr.feature_set('main', list(f.columns), ['mass_err_ppm'])


def test_curated_flags_masked_on_generated_rows():
    h = pd.DataFrame({'m': [0, 0], 'pos': [0, 1], 'cv': [2.0, 1.0], 'is_generated': [0, 1], 'cur4': [1, 1],
                      'in_lotus': [1, 1], 'lotus_refs': [5, 7]})
    f = hr.head_features(h, K=2)
    assert f['cur4'].tolist() == [1, 0] and f['in_lotus'].tolist() == [1, 0]
    assert f['lotus_refs_log'].tolist() == pytest.approx([np.log1p(5), 0.0])


def test_pair_diffs_reference_is_leader_or_second():
    h = pd.DataFrame({'m': [0, 0, 0, 1], 'pos': [0, 1, 2, 0], 'x': [5.0, 3.0, 1.0, 2.0]})
    d = hr.pair_diffs(h, ['x'])
    assert d['d_x'].iloc[:3].tolist() == pytest.approx([2.0, -2.0, -4.0])      # leader minus rank 2
    assert np.isnan(d['d_x'].iat[3])                                          # a lone leader has no reference


def test_new_ranks_ties_by_pos():
    gid = np.array([0, 0, 0, 1, 1])
    pos = np.array([0, 1, 2, 0, 1])
    key = np.array([1.0, 3.0, 1.0, np.inf, 9.0])
    assert hr.new_ranks(gid, pos, key).tolist() == [2, 1, 3, 1, 2]


def test_order_keys_full_lock_thr():
    gid = np.array([0, 0, 0, 1, 1, 1])
    pos = np.array([0, 1, 2, 0, 1, 2])
    s = np.array([0.0, 2.0, 1.0, 0.0, 2.0, 1.0])
    pick = np.array([False, True, False, False, True, False])
    change = np.array([True, False])
    r = hr.new_ranks(gid, pos, hr.order_key('full', gid, pos, s))
    assert r.tolist() == [3, 1, 2, 3, 1, 2]
    r = hr.new_ranks(gid, pos, hr.order_key('lock', gid, pos, s))
    assert r.tolist() == [1, 2, 3, 1, 2, 3]
    r = hr.new_ranks(gid, pos, hr.order_key('thr', gid, pos, s, pick=pick, change=change))
    assert r.tolist() == [3, 1, 2, 1, 2, 3]                       # group 0 changes, the rest follows the model
    r = hr.new_ranks(gid, pos, hr.order_key('thr_base', gid, pos, s, pick=pick, change=change))
    assert r.tolist() == [2, 1, 3, 1, 2, 3]                       # base order below the new leader


def test_outcome_rr_and_changes():
    # two molecules in the head + one whose truth is not in the head (keeps its base rr)
    gid = np.array([0, 0, 0, 1, 1])
    pos = np.array([0, 1, 2, 0, 1])
    lab = np.array([0, 1, 0, 1, 0], bool)
    new_rank = np.array([2, 1, 3, 2, 1])
    base_rank = np.array([2, 1, 4])
    base_rr = np.array([0.5, 1.0, 0.25])
    rr, ch = hr.outcome(gid, pos, lab, new_rank, base_rank, base_rr, n_mol=3)
    assert rr.tolist() == pytest.approx([1.0, 0.5, 0.25])
    assert ch['changed'].tolist() == [True, True, False]
    assert ch['wr'].tolist() == [True, False, False] and ch['rw'].tolist() == [False, True, False]


def test_fast_bootstrap_matches_lbstats():
    rng = np.random.default_rng(3)
    n = 300
    classes = np.array(['v31:c1', 'v2h:c2', 'v31:c2p', 'v2h:c2b'])[rng.integers(0, 4, n)]
    unit = np.array([f't{i}' for i in rng.integers(0, 120, n)])
    a, b = rng.random(n), rng.random(n)
    w = {'v31:c1': 0.3, 'v2h:c2': 0.5, 'v31:c2p': 0.2}
    boot = hr.Boot(classes, unit, w, n=200, seed=0)
    out = boot.deltas(b - a)
    keys = [f'm{i}' for i in range(n)]
    cls_of, clu = dict(zip(keys, classes)), dict(zip(keys, unit))
    ra, rb = dict(zip(keys, a)), dict(zip(keys, b))
    ref = class_weighted_bootstrap(ra, rb, cls_of, w, n=200, clusters=clu)
    assert out['v32'] == pytest.approx(ref)
    ref_c = class_weighted_bootstrap(ra, rb, cls_of, {'v2h:c2b': 1.0}, n=200, clusters=clu)
    assert out['class']['v2h:c2b'] == pytest.approx(ref_c)
    # a subset mask resamples only its molecules
    mask = classes != 'v2h:c2b'
    sub = hr.Boot(classes, unit, w, n=200, seed=0, mask=mask).deltas((b - a)[mask])
    keep = [k for k, m in zip(keys, mask) if m]
    ref_s = class_weighted_bootstrap({k: ra[k] for k in keep}, {k: rb[k] for k in keep}, cls_of, w, n=200, clusters=clu)
    assert sub['v32'] == pytest.approx(ref_s)


def test_choose_respects_guards():
    cands = {'x': {'v32': {'diff': 0.010}, 'class': {'v31:c1': {'diff': -0.001}, 'v2h:c2': {'diff': 0.02}}},
             'y': {'v32': {'diff': 0.006}, 'class': {'v31:c1': {'diff': 0.000}, 'v2h:c2': {'diff': 0.01}}},
             'z': {'v32': {'diff': 0.004}, 'class': {'v31:c1': {'diff': 0.001}, 'v2h:c2': {'diff': 0.0}}}}
    assert hr.choose(cands, guards=('v31:c1', 'v2h:c2')) == 'y'
    assert hr.choose({'x': cands['x']}, guards=('v31:c1',)) is None


def test_feature_sets_ablate_groups_and_never_in_train():
    cols = ['lib_cos', 'cv', 'gap_lead', 'ice', 'ice_z', 'gla_cov', 'd_ice', 'cur4', 'lotus_refs_log', 'd_cur4',
            'd_lib_cos', 'ap_full', 'd_ap_full']
    prod = ['lib_cos']
    main = hr.feature_set('main', cols, prod)
    assert 'ap_full' not in main and 'd_ap_full' not in main and 'ice' in main and 'd_cur4' in main
    assert not {'ice', 'ice_z', 'gla_cov', 'd_ice'} & set(hr.feature_set('no_ice', cols, prod))
    ng = set(hr.feature_set('no_gla', cols, prod))
    assert 'gla_cov' not in ng and {'ice', 'ice_z', 'd_ice'} <= ng
    assert not {'cur4', 'lotus_refs_log', 'd_cur4'} & set(hr.feature_set('no_cur', cols, prod))
    assert not [c for c in hr.feature_set('no_pair', cols, prod) if c.startswith('d_')]
    assert {'ap_full', 'd_ap_full'} <= set(hr.feature_set('plus_apr', cols, prod))
    with pytest.raises(ValueError):
        hr.feature_set('main', cols + ['in_train'], prod + ['in_train'])
    with pytest.raises(ValueError):
        hr.feature_set('nope', cols, prod)


def test_no_new_coconut_features():
    assert 'in_coconut' not in hr.PAIR_COLS
    cols = ['in_coconut', 'd_in_coconut', 'cv', 'cur4', 'ice', 'd_cv', 'lib_cos']
    prod = ['in_coconut', 'lib_cos']
    assert 'd_in_coconut' not in hr.feature_set('main', cols, prod)
    assert 'in_coconut' in hr.feature_set('main', cols, prod)              # the production column itself stays
    assert 'in_coconut' not in hr.feature_set('no_coco', cols, prod)
    nc = hr.feature_set('no_coco_cur', cols, prod)
    assert 'in_coconut' not in nc and 'cur4' not in nc and 'ice' in nc
    assert set(hr.feature_set('prod_only', cols, prod)) == {'in_coconut', 'cv', 'lib_cos'}
