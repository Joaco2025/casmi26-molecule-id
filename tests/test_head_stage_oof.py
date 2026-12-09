"""Pure helpers of scripts/head_stage_oof.py (out-of-fold measurement of casmi.head_stage on the fused list)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import head_stage_oof as ho  # noqa: E402


def test_dedup_and_rr():
    ident_of = {'a': 'A', 'a2': 'A', 'b': 'B', 'n': None, 'c': 'C'}
    assert ho.dedup(['a', 'a2', 'n', 'b', 'c'], ident_of) == ['A', 'B', 'C']
    assert ho.rr_of(['A', 'B', 'C'], 'B') == 0.5 and ho.rr_of(['A'], 'Z') == 0.0


def test_feature_list_ice_only_drops_curated_glacier_and_unavailable():
    cols = ['lib_cos', 'pop', 'cv', 'cv_z', 'gap_lead', 'cv_soft', 'd_cv', 'ice', 'ice_z', 'gla', 'gla_z', 'd_gla',
            'cur4', 'in_lotus', 'd_cur4', 'n_same_formula_list', 'n_same_formula_head', 'ap_full', 'hrank']
    prod = ['lib_cos', 'pop']
    f = ho.feature_list('ice_only', cols, prod)
    assert {'lib_cos', 'pop', 'cv', 'cv_z', 'ice', 'ice_z', 'n_same_formula_head', 'hrank', 'd_cv'} <= set(f)
    assert not {'gla', 'gla_z', 'd_gla', 'cur4', 'in_lotus', 'd_cur4', 'n_same_formula_list', 'ap_full'} & set(f)
    r = ho.feature_list('ice_only_rank', cols, prod)
    assert 'cv_z' in r and 'hrank' in r and not {'cv', 'gap_lead', 'cv_soft', 'd_cv'} & set(r)
    assert 'cur4' in ho.feature_list('no_gla', cols, prod)


def test_feature_list_ice_gla_is_ice_only_plus_glacier_in_the_same_order():
    cols = ['lib_cos', 'pop', 'cv', 'cv_z', 'ice', 'ice_cov', 'ice_z', 'ice_hrank', 'ice_ncov', 'gla', 'gla_cov',
            'gla_z', 'gla_hrank', 'gla_ncov', 'cur4', 'n_same_formula_list', 'ap_full', 'ap_full_z', 'hrank',
            'd_cv', 'd_ice', 'd_ice_z', 'd_gla', 'd_gla_z', 'd_cur4', 'd_ap_full', 'in_train']
    prod = ['lib_cos', 'pop']
    cols = [c for c in cols if c != 'in_train']
    v1 = ho.feature_list('ice_only', cols, prod)
    v2 = ho.feature_list('ice_gla', cols, prod)
    gla = {'gla', 'gla_cov', 'gla_z', 'gla_hrank', 'gla_ncov', 'd_gla', 'd_gla_z'}
    assert set(v2) - set(v1) == gla
    assert [c for c in v2 if c not in gla] == v1               # ICEBERG-only columns keep their order
    assert not {'cur4', 'd_cur4', 'n_same_formula_list', 'ap_full', 'ap_full_z', 'd_ap_full'} & set(v2)


def test_feature_list_judge_sets_and_ice_only_never_sees_the_judge():
    cols = ['lib_cos', 'pop', 'cv', 'cv_z', 'ice', 'ice_cov', 'ice_z', 'ice_hrank', 'ice_ncov', 'hrank', 'd_cv',
            'd_ice', 'd_ice_z', 'gla', 'd_gla', 'cur4',
            'judge', 'judge_cov', 'judge_ncov', 'judge_z', 'judge_hrank', 'd_judge', 'd_judge_z']
    prod = ['lib_cos', 'pop']
    jall = {'judge', 'judge_cov', 'judge_ncov', 'judge_z', 'judge_hrank', 'd_judge', 'd_judge_z'}
    v1 = ho.feature_list('ice_only', cols, prod)
    assert not jall & set(v1)                                   # the baseline is unchanged by the new columns
    assert not jall & set(ho.feature_list('ice_only_rank', cols, prod))
    assert not jall & set(ho.feature_list('ice_gla', cols, prod))
    assert not jall & set(ho.feature_list('no_gla', cols, prod))
    a = ho.feature_list('ice_judge', cols, prod)
    assert set(a) - set(v1) == jall and [c for c in a if c not in jall] == v1
    b = ho.feature_list('ice_judge_rank', cols, prod)
    assert set(b) - set(v1) == {'judge_cov', 'judge_ncov', 'judge_z', 'judge_hrank', 'd_judge_z'}
    assert 'ice_judge' not in ho.SETS and 'ice_judge' in ho.JUDGE_SETS   # default --sets unchanged


def test_merge_judge_joins_by_identity_of_row_and_keeps_rows():
    head = pd.DataFrame({'variant': ['v31', 'v31', 'v2h', 'v2h'], 'seed': [0, 0, 0, 1],
                         'molecule_id': ['a', 'a', 'a', 'b'], 'smiles': ['C', 'CC', 'C', 'N']})
    j = {'v31': pd.DataFrame({'seed': [0, 0], 'molecule_id': ['a', 'a'], 'smiles': ['C', 'CC'], 'J512': [0.5, -1.0]}),
         'v2h': pd.DataFrame({'seed': [0, 0], 'molecule_id': ['a', 'a'], 'smiles': ['C', 'C'], 'J512': [2.0, 2.0]})}
    got = ho.merge_judge(head, j, 'J512')
    assert len(got) == 4 and got['judge'].tolist()[:3] == [0.5, -1.0, 2.0] and np.isnan(got['judge'].iloc[3])


def test_ice_mask_per_molecule():
    f = pd.DataFrame({'m': [0, 0, 1, 1, 3], 'ice': [np.nan, 0.2, np.nan, np.nan, 0.1]})
    assert ho.ice_mask(f, 5).tolist() == [True, False, False, True, False]


def test_has_mh_flags_per_molecule():
    sp = pd.DataFrame({'seed': [0, 0, 0, 1, 1], 'molecule_id': ['a', 'a', 'b', 'a', 'c'],
                       'adduct': ['[M+Na]+', '[M+H]+', '[M-H]-', '[M+Na]+', '[M+H]+']})
    keys = pd.DataFrame({'variant': ['v31'] * 4, 'seed': [0, 0, 1, 1], 'molecule_id': ['a', 'b', 'a', 'd']})
    got = ho.has_mh(keys, {'v31': sp})
    assert got.tolist() == [True, False, False, False]
    sp['collision_energy_ev'] = [[20.0], None, [30.0], [10.0], [40.0]]   # the [M+H]+ spectrum of (0, a) has no CE
    assert ho.has_mh(keys, {'v31': sp}, need_ce=True).tolist() == [False, False, False, False]
    sp.at[1, 'collision_energy_ev'] = [np.nan, 35.0]
    assert ho.has_mh(keys, {'v31': sp}, need_ce=True).tolist() == [True, False, False, False]


def test_glacier_coverage_by_class():
    f = pd.DataFrame({'m': [0, 0, 1, 1, 2], 'gla': [0.1, np.nan, np.nan, np.nan, 0.3]})
    mol = pd.DataFrame({'cname': ['c1', 'c1', 'c2'], 'seed': [3, 0, 4]})
    mh = np.array([True, True, False])
    cov = ho.glacier_coverage(f, mol, mh)
    assert cov['c1']['rows'] == 0.25 and cov['c1']['molecules_any'] == 0.5
    assert cov['c1']['mh_molecules'] == 2 and cov['c1']['rows_in_mh'] == 0.25 and cov['c1']['mh_share'] == 1.0
    assert cov['c2']['mh_molecules'] == 0 and cov['c2']['rows_in_mh'] is None


def test_head_config_signals_and_fallback():
    c1 = ho.head_config(['cv', 'ice_z'], 1.5, 'reorder', 0.02)
    assert c1['signals'] == ['ice'] and 'fallback' not in c1 and c1['threshold'] == 1.5 and c1['K'] == 10
    c2 = ho.head_config(['cv', 'ice_z', 'd_gla'], 0.25, 'reorder', 0.10, fallback='v1')
    assert c2['signals'] == ['ice', 'gla'] and c2['fallback'] == 'v1' and c2['rule'] == 'reorder'


def test_apply_rule_lead_reorder_and_raw_tail():
    # one molecule: raw list A B C D, fused list A C X B D; head = A B C (ranker order); the model prefers C
    f = pd.DataFrame({'m': [0, 0, 0], 'pos': [0, 1, 2], 'ident': ['A', 'B', 'C']})
    s = np.array([0.0, 1.0, 5.0])
    pick = np.array([False, False, True])
    lists = {0: (['A', 'B', 'C', 'D'], ['A', 'C', 'X', 'B', 'D'])}
    mol = pd.DataFrame({'truth': ['C']})
    conf = np.array([5.0])
    rr, rec = ho.apply_rule(f, s, conf, pick, 1.0, 'lead', lists, mol)
    assert rr[0] == 1.0 and rec[0].tolist() == [True, False, True, True]
    rr, rec = ho.apply_rule(f, s, conf, pick, 10.0, 'lead', lists, mol)        # below threshold: the fused list
    assert rr[0] == 0.5 and rec[0].tolist() == [False, False, False, False]
    rr, _ = ho.apply_rule(f, s, conf, pick, 10.0, 'reorder', lists, mol)       # A C B, then X D
    assert rr[0] == 0.5
    mol2 = pd.DataFrame({'truth': ['X']})
    rr, _ = ho.apply_rule(f, s, conf, pick, 10.0, 'reorder', lists, mol2)
    assert rr[0] == 0.25                                                       # X pushed below the head
    rr, _ = ho.apply_rule(f, s, conf, pick, 10.0, 'reorder_raw', lists, mol2)
    assert rr[0] == 0.0                                                        # raw tail: X is not in the list


def test_frac_keep_full_is_all_and_subsample_is_by_truth_identity():
    # 400 identities, each the truth of 3 molecules (variants / seeds); one molecule without a string truth
    truth = [f'T{i}' for i in range(400) for _ in range(3)] + [None]
    mol = pd.DataFrame({'truth': truth})
    assert ho.frac_keep(mol, 1.0, 0).all()
    k = ho.frac_keep(mol, 0.5, 1)
    by_id = pd.Series(k[:-1]).groupby(np.array(truth[:-1])).agg(['min', 'max'])
    assert (by_id['min'] == by_id['max']).all()                  # every copy of an identity in or out together
    assert 0.4 < by_id['min'].mean() < 0.6
    assert (ho.frac_keep(mol, 0.5, 1) == k).all()                # deterministic
    assert (ho.frac_keep(mol, 0.5, 2) != k).any()                # another subsample seed, another subset
    k25, k75 = ho.frac_keep(mol, 0.25, 1), ho.frac_keep(mol, 0.75, 1)
    assert (k25 <= k).all() and (k <= k75).all()                 # nested inside one subsample seed


def test_train_rows_masks_fold_positives_and_kept_molecules():
    fold = np.array([0, 0, 1, 1, 1])
    has_pos = np.array([True, False, True, True, False])
    gid = np.array([0, 1, 2, 3, 4])
    assert ho.train_rows(fold, has_pos, gid, 0).tolist() == [False, False, True, True, False]
    keep = np.array([True, True, True, False, True])
    assert ho.train_rows(fold, has_pos, gid, 0, keep).tolist() == [False, False, True, False, False]


def test_frac_variants_full_fraction_keeps_the_set_name():
    assert ho.frac_variants('ice_only', [1.0], [0]) == [('ice_only', 1.0, 0)]
    v = ho.frac_variants('ice_only', [0.5, 1.0], [0, 1, 2])
    assert v[-1] == ('ice_only', 1.0, 0) and len(v) == 4
    assert v[0] == ('ice_only@f0.50s0', 0.5, 0) and v[2] == ('ice_only@f0.50s2', 0.5, 2)


def test_seed_means_average_the_subsample_seeds_per_config():
    rrs = {'raw': np.array([9.0]), 'ice_only|reorder_r0.020': np.array([1.0, 0.0]),
           'ice_only@f0.50s1|reorder_r0.020': np.array([1.0, 0.0]),
           'ice_only@f0.50s2|reorder_r0.020': np.array([0.5, 1.0]),
           'ice_only@f0.50s1|lead_r0.020': np.array([0.0, 0.0]),
           'ice_only@f0.50s2|lead_r0.020': np.array([1.0, 0.0])}
    m = ho.seed_means(rrs, 'ice_only', [0.5, 1.0], [1, 2])
    assert sorted(m) == ['ice_only@f0.50mean|lead_r0.020', 'ice_only@f0.50mean|reorder_r0.020']
    assert m['ice_only@f0.50mean|reorder_r0.020'].tolist() == [0.75, 0.5]
    assert m['ice_only@f0.50mean|lead_r0.020'].tolist() == [0.5, 0.0]


def test_feature_list_ice_fio_is_ice_only_plus_score_diff_rank_and_coverage():
    cols = ['lib_cos', 'pop', 'cv', 'cv_z', 'ice', 'ice_cov', 'ice_z', 'hrank', 'd_cv', 'd_ice',
            'judge', 'judge_cov', 'judge_ncov', 'judge_z', 'judge_hrank', 'd_judge', 'd_judge_z']
    prod = ['lib_cos', 'pop']
    v1 = ho.feature_list('ice_only', cols, prod)
    f = ho.feature_list('ice_fio', cols, prod)
    assert f == v1 + ['judge', 'd_judge', 'judge_hrank', 'judge_cov']
    assert 'ice_fio' not in ho.SETS


def test_boot_masks_hide_unreported_seeds():
    seeds = np.array([0, 1, 2, 3, 4, 0])
    full = ho.boot_masks(seeds)
    assert sorted(full) == ['all', 's02', 's34'] and full['all'].all()
    assert full['s34'].tolist() == [False, False, False, True, True, False]
    blind = ho.boot_masks(seeds, report_seeds=[0, 1, 2])
    assert sorted(blind) == ['all', 's02']                      # nothing about seeds 3-4 is bootstrapped
    assert blind['all'].tolist() == [True, True, True, False, False, True] == blind['s02'].tolist()
    conf = ho.boot_masks(seeds, report_seeds=[3, 4])
    assert sorted(conf) == ['all', 's34'] and conf['all'].tolist() == full['s34'].tolist()
