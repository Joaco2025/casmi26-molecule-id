import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from ltr_union_cv import (feature_groups, fit_conditional_logit, parse_params, permute_within,  # noqa: E402
                          zscore_by_group)


def test_splice_replaces_whole_molecules():
    import pandas as pd

    from ltr_union_cv import splice
    base = pd.DataFrame({'seed': [0, 0, 0, 1], 'molecule_id': ['a', 'a', 'b', 'a'], 'x': [1, 2, 3, 4]})
    rep = pd.DataFrame({'seed': [0, 0, 0], 'molecule_id': ['a'] * 3, 'x': [7, 8, 9], 'extra': [0, 0, 0]})
    out = splice(base, rep, [(0, 'a')])
    assert list(out.columns) == ['seed', 'molecule_id', 'x']
    assert out['x'].tolist() == [3, 4, 7, 8, 9]       # (0, a) replaced, (1, a) kept


def test_parse_params_casts_numbers():
    assert parse_params('num_leaves=15,lambda_l2=10.5,boosting=dart') == {'num_leaves': 15, 'lambda_l2': 10.5,
                                                                         'boosting': 'dart'}
    assert parse_params('') == {}


def test_zscore_by_group_is_per_group_and_safe_for_constants():
    z = zscore_by_group(np.array([1.0, 3.0, 5.0, 5.0, np.nan]), np.array([0, 0, 1, 1, 1]))
    assert z[:2].tolist() == [-1.0, 1.0] and z[2:4].tolist() == [0.0, 0.0] and z[4] == 0.0


def test_permute_within_keeps_each_group_multiset_and_moves_rows_together():
    key = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    x = np.arange(16, dtype=float).reshape(8, 2)
    p = permute_within(x, key, np.random.default_rng(0))
    assert sorted(p[:4, 0].tolist()) == [0.0, 2.0, 4.0, 6.0] and sorted(p[4:, 0].tolist()) == [8.0, 10.0, 12.0, 14.0]
    assert (p[:, 1] - p[:, 0] == 1).all()                    # the columns of a group move as one row
    assert not (p == x).all()


def test_feature_groups_cover_every_feature_once():
    feats = ['lib_cos', 'lib_cos_rel', 'analog_score', 'nb_n', 'pop', 'log_nsid', 'rule_rank', 'in_coconut',
             'enc_cos', 'fs_int_rk', 'gen_score', 'is_generated', 'mass_err_ppm', 'n_pool', 'adduct_code', 'weird']
    g = feature_groups(feats)
    assert sorted(f for fs in g.values() for f in fs) == sorted(feats)
    assert g['popularity'] == ['pop', 'log_nsid', 'rule_rank'] and g['library'] == ['lib_cos', 'lib_cos_rel']
    assert g['other'] == ['weird'] and 'in_coconut' in g['coconut']


def test_conditional_logit_learns_to_put_the_truth_first():
    rng = np.random.default_rng(0)
    n_q, n_c = 200, 8
    key = np.repeat(np.arange(n_q), n_c)
    y = np.zeros(n_q * n_c)
    y[::n_c] = 1
    x = rng.normal(size=(n_q * n_c, 3))
    x[:, 0] += 2.0 * y                                       # informative
    x[:, 2] -= 1.0 * y                                       # informative, negative
    w = fit_conditional_logit(x, y, key, l2=1.0, iters=300)
    assert w[0] > 0.5 and w[2] < -0.2 and abs(w[1]) < 0.3
    s = x @ w
    top = s.reshape(n_q, n_c).argmax(1)
    assert (top == 0).mean() > 0.8


def test_class_keep_mask_subsamples_identities_per_class():
    from ltr_union_cv import class_keep_mask
    truth = np.array([f't{i % 400}' for i in range(4000)])
    cname = np.array(['a:c1'] * 2000 + ['a:c2'] * 2000)
    keep = class_keep_mask(truth, cname, {'a:c1': 0.25}, seed=0)
    assert keep[2000:].all()                                              # classes without a fraction: untouched
    kept = {t for t, k in zip(truth[:2000], keep[:2000]) if k}
    assert 60 <= len(kept) <= 140                                         # ~25 % of 400 identities
    assert all(keep[:2000][truth[:2000] == t].all() for t in kept)        # an identity is kept or dropped whole
    assert class_keep_mask(truth, cname, {}, seed=0).all()


def test_hit_at_counts_the_truth_among_the_first_n_distinct_structures():
    from ltr_union_cv import hit_at
    ids, sc = ['A', 'A', 'B', 'T', 'C'], [5.0, 4.0, 3.0, 2.0, 1.0]
    assert hit_at(ids, sc, 'T', 3) == 1.0 and hit_at(ids, sc, 'T', 2) == 0.0   # A counts once
    assert hit_at(ids, sc, None, 3) == 0.0 and hit_at(ids, sc, 'Z', 5) == 0.0


def test_mask_frag_to_topn_keeps_fragment_features_only_on_the_first_stage_top_rows():
    import pandas as pd

    from ltr_union_cv import mask_frag_to_topn
    df = pd.DataFrame({'variant': 'a', 'seed': 0, 'molecule_id': ['m'] * 4 + ['n'] * 2,
                       's1': [0.9, 0.1, 0.5, 0.7, 0.2, 0.3],
                       'fs_int': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 'fs_sqrt': 1.0, 'fs_peaks': 1.0, 'fs_top5': 1.0,
                       'fs_score': [0.1, 0.9, 0.4, 0.2, 0.3, 0.8], 'fs_pen': 0.0, 'fs_decoy': 0.0, 'fs_excess': 0.0,
                       'fs_nfrag': 2.0})
    out = mask_frag_to_topn(df, 's1', 2)
    assert out['fs_int'].isna().tolist() == [False, True, True, False, False, False]   # top-2 of m: rows 0 and 3
    assert out['fs_score_rk'].tolist()[0] == 1.0 and out['fs_score_rk'].tolist()[3] == 0.0   # ranks among the kept
    assert np.isnan(out['fs_score_rel'].iloc[1]) and out['fs_score_rel'].iloc[3] == 0.0
    assert out['fs_score_rel'].iloc[0] == -0.1 and df['fs_int'].notna().all()            # the input is not changed


def test_folds_like_copies_the_fold_of_each_truth_and_rejects_unknown_truths():
    import pytest
    from ltr_union_cv import folds_like
    fold = folds_like(np.array(['b', 'a', 'b']), np.array(['a', 'a', 'b']), np.array([3, 3, 1]))
    assert fold.tolist() == [1, 3, 1]
    with pytest.raises(SystemExit):
        folds_like(np.array(['z']), np.array(['a']), np.array([0]))
