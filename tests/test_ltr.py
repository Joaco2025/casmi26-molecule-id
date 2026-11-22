def test_lightgbm_available():
    import lightgbm as lgb
    assert lgb.__version__ == '4.7.0'


import numpy as np
import pandas as pd
import pytest


def test_group_kfold_never_splits_a_group():
    from casmi.ltr import group_kfold
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 40, 300)
    groups[:40] = np.arange(40)
    folds = group_kfold(groups, 5, seed=0)
    assert folds.shape == (300,)
    assert set(np.unique(folds)) == set(range(5))
    for g in np.unique(groups):
        assert len(set(folds[groups == g])) == 1
    assert np.array_equal(folds, group_kfold(groups, 5, seed=0))


def test_feature_lists_exclude_in_train():
    from casmi import ltr
    from casmi.ranker import BASE_FEATURES
    for lst in (ltr.ENC_FEATURES, ltr.REL_FEATURES, BASE_FEATURES):
        assert 'in_train' not in lst and 'src' not in lst


def test_add_relative_subtracts_group_max():
    from casmi.ltr import add_relative
    df = pd.DataFrame({'variant': ['a'] * 3 + ['b'] * 2, 'seed': 0, 'molecule_id': [1, 1, 1, 1, 1],
                       'pop': [1., 3., 2., 5., 4.], 'analog_score': 0., 'lib_cos': 0., 'nb_tani_max': 0.})
    out = add_relative(df, ['variant', 'seed', 'molecule_id'])
    assert out['pop_rel'].tolist() == [-2., 0., -1., 0., -1.]


def _synthetic(n_groups=200, k=50, seed=0):
    rng = np.random.default_rng(seed)
    gid = np.repeat(np.arange(n_groups), k)
    x = rng.normal(size=n_groups * k)
    noise = rng.normal(size=n_groups * k)
    label = np.zeros(n_groups * k, int)
    for g in range(n_groups):
        s = slice(g * k, (g + 1) * k)
        label[g * k + np.argmax(x[s] + 0.5 * noise[s])] = 1
    return pd.DataFrame({'gid': gid, 'x': x, 'z': rng.normal(size=n_groups * k), 'label': label})


def _mrr(df, scores):
    rr = []
    for _, g in df.assign(s=scores).groupby('gid'):
        order = g.sort_values('s', ascending=False)['label'].to_numpy()
        rr.append(1.0 / (int(np.argmax(order)) + 1))
    return float(np.mean(rr))


def test_lambdarank_learns_separable_signal():
    from casmi.ltr import group_kfold, train_lambdarank, predict_scores
    df = _synthetic()
    folds = group_kfold(df['gid'].to_numpy(), 2, seed=0)
    oof = np.zeros(len(df))
    for f in range(2):
        tr, te = df[folds != f], df[folds == f]
        b = train_lambdarank(tr.assign(variant='v', seed=0, molecule_id=tr['gid']), ['x', 'z'], num_threads=1)
        oof[folds == f] = predict_scores(b, te, ['x', 'z'])
    rnd = np.random.default_rng(1).normal(size=len(df))
    assert _mrr(df, oof) - _mrr(df, rnd) >= 0.3


def test_rerank_keeps_first_prefix():
    from casmi.ltr import rerank
    first = ['CCO']
    frame = pd.DataFrame({'smiles': ['CCC', 'CCCC', 'CCCCC', 'CCO'], 'rule_rank': [0., 1., 2., 3.]})
    out = rerank(first, frame, np.array([0.1, 0.9, 0.9, 0.5]))
    assert out == ['CCO', 'CCCC', 'CCCCC', 'CCC']


def _model_frame(n=30, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({'a': rng.normal(size=n), 'b': rng.normal(size=n), 'c': rng.normal(size=n)})


def _small_model():
    from casmi.ltr import LTRModel, train_lambdarank
    df = _synthetic(60, 10).rename(columns={'x': 'a', 'z': 'b'})
    df['molecule_id'] = df['gid']
    df['variant'] = 'v'
    df['seed'] = 0
    b = train_lambdarank(df, ['a', 'b'], num_threads=1)
    return LTRModel(b, ['a', 'b'], 10)


def test_ltr_model_roundtrip(tmp_path):
    import json
    from casmi.ltr import LTRModel
    m = _small_model()
    m.save(tmp_path)
    meta = json.loads((tmp_path / 'features.json').read_text())
    assert meta['features'] == ['a', 'b'] and meta['k'] == 10 and meta['train_variant'] == 'honest'
    m2 = LTRModel.load(tmp_path)
    fr = _model_frame()
    assert np.array_equal(m.predict(fr), m2.predict(fr))


def test_predict_rejects_missing_feature(tmp_path):
    from casmi.ltr import LTRModel
    m = _small_model()
    m.save(tmp_path)
    m2 = LTRModel.load(tmp_path)
    with pytest.raises(ValueError):
        m2.predict(_model_frame()[['a']])
    # column order follows features.json, extra columns ignored
    assert len(m2.predict(_model_frame()[['c', 'b', 'a']])) == 30


# ---- scripts/train_ltr.py (pure functions) ----
import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location('casmi_train_ltr',
                                               Path(__file__).resolve().parents[1] / 'scripts/train_ltr.py')
tl = importlib.util.module_from_spec(_SPEC)


def _load_tl():
    if not hasattr(tl, 'oof_rr'):
        _SPEC.loader.exec_module(tl)
    return tl


def _tiny():
    """3 molecules (variant v, seed 0): a (c2) truth CCO at row 2, b (c1) truth CCC in `first`, c (c3) no positive."""
    rows = pd.DataFrame({
        'variant': 'v', 'seed': 0,
        'molecule_id': ['a'] * 3 + ['b'] * 2,
        'truth_ident': [None] * 5,
        'smiles': ['CCCC', 'CCCCC', 'CCO', 'CCCCCC', 'CCCCCCC'],
        'rule_rank': [0., 1., 2., 0., 1.],
        'label': [0, 0, 1, 0, 0]})
    from casmi.metric import identity
    rows['truth_ident'] = [identity('CCO')] * 3 + [identity('CCC')] * 2
    mols = pd.DataFrame({'variant': 'v', 'seed': 0, 'molecule_id': ['a', 'b', 'c'], 'cls': [2, 1, 3],
                         'truth_ident': [identity('CCO'), identity('CCC'), identity('CCN')],
                         'first': ['', 'CCC', ''], 'truth_rank': [2, -1, -1]})
    return rows, mols


def test_oof_mrr_counts_molecules_without_positive():
    m = _load_tl()
    rows, mols = _tiny()
    scores = np.array([0.1, 0.9, 0.5, 0.3, 0.2])   # a: CCCCC, CCO, CCCC -> rr 1/2 ; b: first CCC -> rr 1 ; c: 0
    rr = m.oof_rr(rows, mols, scores, k=10)
    assert rr == {'v:0:a': 0.5, 'v:0:b': 1.0, 'v:0:c': 0.0}
    assert sum(rr.values()) / len(rr) == pytest.approx(0.5)


def test_rule_rr_matches_assemble_on_rule_order():
    from casmi.ranker import assemble
    from casmi.metric import identity
    m = _load_tl()
    rows, mols = _tiny()
    rr = m.rule_rr(rows, mols)
    out = assemble([], ['CCCC', 'CCCCC', 'CCO'])
    assert rr['v:0:a'] == 1.0 / (out.index('CCO') + 1)
    assert rr['v:0:b'] == 1.0 and rr['v:0:c'] == 0.0     # CCC is in `first`
    assert set(rr) == {'v:0:a', 'v:0:b', 'v:0:c'}


def test_oof_never_scores_with_a_model_that_saw_the_identity():
    m = _load_tl()
    rng = np.random.default_rng(0)
    idents = [f'I{i % 23}' for i in range(120)]
    rows = pd.DataFrame({'variant': ['honest'] * 120 + ['std'] * 60,
                         'seed': 0, 'molecule_id': list(range(120)) + list(range(60)),
                         'truth_ident': idents + idents[:60], 'x': rng.normal(size=180)})
    seen = []

    def train_fn(df, features):
        seen.append(set(df['truth_ident']))
        return {'id': len(seen) - 1, 'best_iteration': 7}

    def predict_fn(model, df, features):
        assert not (seen[model['id']] & set(df['truth_ident'])), 'model saw a predicted identity'
        return np.full(len(df), float(model['id']))

    scores, info = m.oof_scores(rows, ['x'], 'honest', train_fn, predict_fn, n_splits=5, seed=0)
    assert len(scores) == len(rows) and len(seen) == 5
    assert info['best_iteration'] == [7] * 5
    # every row, in both variants, got exactly one fold's score
    assert set(np.unique(scores)) <= set(map(float, range(5)))
    # same identity -> same fold -> same score, across variants
    d = pd.DataFrame({'i': rows['truth_ident'], 's': scores})
    assert (d.groupby('i')['s'].nunique() == 1).all()


def test_oof_scores_gives_unknown_identities_their_own_group():
    m = _load_tl()
    rows = pd.DataFrame({'variant': 'honest', 'seed': 0, 'molecule_id': [1, 1, 2, 2], 'truth_ident': [None] * 4,
                         'x': 0.0})
    scores, _ = m.oof_scores(rows, ['x'], 'honest', lambda d, f: 0, lambda mo, d, f: np.zeros(len(d)), 2, 0)
    assert len(scores) == 4


def test_parse_features():
    m = _load_tl()
    from casmi.ltr import REL_FEATURES
    from casmi.ranker import BASE_FEATURES
    assert m.parse_features('base') == BASE_FEATURES + REL_FEATURES
    got = m.parse_features('base,-in_coconut')
    assert 'in_coconut' not in got and len(got) == len(BASE_FEATURES + REL_FEATURES) - 1
    assert 'in_train' not in got
    with pytest.raises(ValueError):
        m.parse_features('base,-nope')
    with pytest.raises(ValueError):
        m.parse_features('in_train')


def test_early_stopping_split_is_identity_aware():
    from casmi.ltr import _valid_mask
    key = np.repeat(np.arange(60), 5)            # 60 molecule groups x 5 rows
    es = np.repeat(np.arange(60) % 12, 5)        # 12 identities shared by 5 molecules each
    va = _valid_mask(key, es, seed=0)
    assert va.any() and not va.all()
    for e in np.unique(es):
        assert len(set(va[es == e])) == 1


def test_train_lambdarank_fixed_rounds_and_es_key():
    from casmi.ltr import train_lambdarank
    df = _synthetic(60, 10)
    df['variant'], df['seed'], df['molecule_id'] = 'v', 0, df['gid']
    b = train_lambdarank(df, ['x', 'z'], num_threads=1, num_rounds=5)
    assert b.num_trees() == 5
    b2 = train_lambdarank(df, ['x', 'z'], num_threads=1, es_key=(df['gid'] % 7).to_numpy())
    assert b2.num_trees() >= 1 and b2.best_iteration >= 1


def test_encoder_features_perfect_and_empty():
    from casmi.fingerprints import morgan_packed
    from casmi.ltr import encoder_features, unpack_bits
    fps = morgan_packed(['CCO', 'c1ccccc1O', 'not a smiles'])   # last row: all-zero fingerprint
    bits = unpack_bits(fps)
    assert bits.shape == (3, 2048) and bits[2].sum() == 0 and bits[0].sum() > 0
    out = encoder_features(fps, bits[0].astype(float))   # p == b of candidate 0
    assert out['enc_cos'][0] == pytest.approx(1.0) and out['enc_tani'][0] == pytest.approx(1.0)
    assert 0 <= out['enc_cos'][1] < 1 and 0 <= out['enc_tani'][1] < 1
    assert out['enc_cos'][2] == 0.0 and out['enc_tani'][2] == 0.0   # empty b
    zero = encoder_features(fps, np.zeros(2048))   # all-zero p: no NaN
    assert np.isfinite(zero['enc_cos']).all() and np.isfinite(zero['enc_tani']).all()
    with pytest.raises(ValueError):
        encoder_features(fps, np.zeros(10))


def test_encoder_features_soft_tanimoto_value():
    from casmi.ltr import encoder_features
    fps = np.zeros((1, 32), np.uint64)
    fps[0, 0] = np.uint64(0b11)   # bits 0 and 1 set
    p = np.zeros(2048)
    p[0], p[5] = 0.5, 0.5
    out = encoder_features(fps, p)   # p.b = .5, sum p = 1, sum b = 2
    assert out['enc_tani'][0] == pytest.approx(0.5 / (1 + 2 - 0.5))
    assert out['enc_cos'][0] == pytest.approx(0.5 / (np.sqrt(0.5) * np.sqrt(2)))


def test_add_relative_covers_enc_and_parse_features_enc():
    from casmi.ltr import ENC_FEATURES, add_relative
    df = pd.DataFrame({'g': [0, 0, 1], 'enc_cos': [0.2, 0.5, 0.1], 'enc_tani': [0.1, 0.4, 0.3]})
    out = add_relative(df, ['g'])
    assert out['enc_cos_rel'].tolist() == pytest.approx([-0.3, 0.0, 0.0])
    assert set(ENC_FEATURES) <= set(out.columns)
    tl = _load_tl()
    from casmi.ranker import BASE_FEATURES
    from casmi.ltr import REL_FEATURES
    assert tl.parse_features('base,enc') == BASE_FEATURES + REL_FEATURES + ENC_FEATURES
    assert 'in_coconut' not in tl.parse_features('base,enc,-in_coconut')
    assert tl.parse_features('base,enc,-in_coconut')[-4:] == ENC_FEATURES
    assert tl.parse_features('base') == BASE_FEATURES + REL_FEATURES   # M1 unchanged


def test_train_requires_enc_columns_when_requested():
    tl = _load_tl()
    rows = pd.DataFrame({'lib_cos': [0.1]})
    with pytest.raises(ValueError, match='enc_cos'):
        tl.require_columns(rows, ['lib_cos', 'enc_cos'])
    tl.require_columns(rows, ['lib_cos'])


def test_apply_exclusions_c3_truth_is_not_a_positive():
    from casmi.ltr import train_lambdarank
    m = _load_tl()
    rows, mols = _tiny()
    ci = rows['truth_ident'].iat[0]
    mols['cls'] = [3, 1, 3]       # molecule a plays a class-3 molecule whose truth identity is excluded
    rows2, mols2 = m.apply_exclusions(rows, mols, {'v:0:a': {ci}})
    assert len(rows2) == len(rows) - 1 and rows2['label'].sum() == 0       # truth row (label 1) dropped
    scores = np.arange(len(rows2), dtype=float)[::-1]
    assert m.oof_rr(rows2, mols2, scores, 10)['v:0:a'] == 0.0
    assert m.rule_rr(rows2, mols2)['v:0:a'] == 0.0
    assert m.rule_rr(rows2, mols2)['v:0:b'] == 1.0                          # untouched molecule
    # no positive left for 'a' (train_lambdarank skips such groups), and the evaluation sees no truth for it
    assert rows2[rows2['molecule_id'] == 'a']['label'].sum() == 0
    row_a = mols2[mols2['molecule_id'] == 'a'].iloc[0]
    assert row_a['truth_ident'] is None and row_a['truth_rank'] == -1


def test_load_exclusions_reads_ident_per_variant_seed(tmp_path):
    import json
    m = _load_tl()
    for name, seed in (('holdout_v2_s3', 3), ('holdout_v2h_s3', 3)):
        d = tmp_path / name
        d.mkdir()
        (d / 'exclusions.json').write_text(json.dumps({'rows': {}, 'ik14': {}, 'ident': {'h3_0001': ['AAA']}}))
    ex = m.load_exclusions(tmp_path, 'honest', [3])
    assert ex == {'honest:3:h3_0001': {'AAA'}}


def test_rr_layout_keeps_seed_in_molecule_key():
    tl = _load_tl()
    rr_all = {'ltr:std': {'std:0:m1': 1.0, 'std:1:m1': 0.5}, 'rule:std': {'std:0:m1': 0.0, 'std:1:m1': 0.25}}
    out = tl.rr_layout(rr_all)
    assert out == {'ltr': {'std': {'0:m1': 1.0, '1:m1': 0.5}}, 'rule': {'std': {'0:m1': 0.0, '1:m1': 0.25}}}


def test_ltr_model_save_records_generation_context(tmp_path):
    import json
    from casmi.ltr import LTRModel
    m = _small_model()
    m.save(tmp_path, train_variant='std', weights='pop=1,coconut=0,lib=2,analog=100', tau=0.8, analogs='analogs_val')
    meta = json.loads((tmp_path / 'features.json').read_text())
    assert meta['train_variant'] == 'std' and meta['weights'] == 'pop=1,coconut=0,lib=2,analog=100'
    assert meta['tau'] == 0.8 and meta['analogs'] == 'analogs_val'
    m2 = LTRModel.load(tmp_path)
    assert m2.meta['weights'] == 'pop=1,coconut=0,lib=2,analog=100' and m2.meta['tau'] == 0.8


def test_train_ltr_has_no_dead_write_rr():
    tl = _load_tl()
    assert not hasattr(tl, 'write_rr')


# ---- phase 3: sweep flags (params, molecule-level folds, net features) ----
def test_parse_params_casts_values():
    tl = _load_tl()
    assert tl.parse_params('') == {}
    got = tl.parse_params('num_leaves=63,learning_rate=0.02,objective=rank_xendcg,feature_fraction=0.6')
    assert got == {'num_leaves': 63, 'learning_rate': 0.02, 'objective': 'rank_xendcg', 'feature_fraction': 0.6}
    assert isinstance(got['num_leaves'], int)
    with pytest.raises(ValueError):
        tl.parse_params('num_leaves')


def test_molecule_folds_do_not_depend_on_k():
    tl = _load_tl()
    rng = np.random.default_rng(0)
    n_mol = 60
    keys = [('honest', 0, f'm{i}') for i in range(n_mol)] + [('std', 0, f'm{i}') for i in range(n_mol)]
    cluster = {tl.mol_key(v, s, m): f'I{int(m[1:]) % 17}' for v, s, m in keys}
    sizes = rng.integers(1, 9, len(keys))
    rows = pd.DataFrame([{'variant': v, 'seed': s, 'molecule_id': m} for (v, s, m), n in zip(keys, sizes)
                         for _ in range(n)])
    f_all = tl.molecule_folds(rows, cluster, 5, 0)
    small = tl.restrict_k(rows, 2)
    f_small = tl.molecule_folds(small, cluster, 5, 0)
    by_all = dict(zip(tl.row_keys(rows), f_all))
    by_small = dict(zip(tl.row_keys(small), f_small))
    assert by_all == by_small
    # whole clusters in one fold, across variants
    fold_of_cluster = {}
    for k, f in by_all.items():
        assert fold_of_cluster.setdefault(cluster[k], f) == f
    assert set(by_all.values()) == set(range(5))


def test_oof_scores_accepts_precomputed_folds():
    tl = _load_tl()
    rows = pd.DataFrame({'variant': 'honest', 'seed': 0, 'molecule_id': [1, 1, 2, 2, 3, 3],
                         'truth_ident': ['A', 'A', 'B', 'B', 'C', 'C'], 'x': 0.0})
    folds = np.array([0, 0, 1, 1, 1, 1])
    seen = []

    def train_fn(df, features):
        seen.append(sorted(set(df['molecule_id'])))
        return {'best_iteration': 1}

    scores, _ = tl.oof_scores(rows, ['x'], 'honest', train_fn, lambda mo, d, f: np.zeros(len(d)), 2, 0, folds=folds)
    assert seen == [[2, 3], [1]]


def test_parse_features_net_and_relative():
    tl = _load_tl()
    from casmi.ltr import add_relative
    from casmi.netfeat import NET_FEATURES
    got = tl.parse_features('base,enc,net')
    assert got[-len(NET_FEATURES):] == NET_FEATURES
    df = pd.DataFrame({'g': [0, 0, 1], 'net_t1_max': [0.2, 0.5, 0.1], 'net_vote': [1.0, 0.0, 0.3]})
    out = add_relative(df, ['g'])
    assert out['net_t1_max_rel'].tolist() == pytest.approx([-0.3, 0.0, 0.0])
    assert out['net_vote_rel'].tolist() == pytest.approx([0.0, -1.0, 0.0])


def test_attach_net_requires_row_alignment():
    tl = _load_tl()
    rows = pd.DataFrame({'variant': 'v', 'seed': 0, 'molecule_id': [1, 1, 2], 'x': [1., 2., 3.]})
    net = pd.DataFrame({'net_n': [1., 1., 0.], 'net_t1_max': [0.5, 0.2, 0.0]})
    out = tl.attach_net(rows, net)
    assert out['net_t1_max'].tolist() == [0.5, 0.2, 0.0] and out['x'].tolist() == [1., 2., 3.]
    with pytest.raises(ValueError):
        tl.attach_net(rows, net.iloc[:2])


def test_ltr_model_save_records_params(tmp_path):
    import json
    from casmi.ltr import LTRModel
    m = _small_model()
    m.save(tmp_path, params={'num_leaves': 63})
    meta = json.loads((tmp_path / 'features.json').read_text())
    assert meta['params'] == {'num_leaves': 63}
    m.save(tmp_path / 'b')
    assert 'params' not in json.loads((tmp_path / 'b' / 'features.json').read_text())   # old format unchanged


# ---- scripts/ltr_sweep_summary.py ----
_SPEC_SW = importlib.util.spec_from_file_location('casmi_ltr_sweep_summary',
                                                  Path(__file__).resolve().parents[1] / 'scripts/ltr_sweep_summary.py')


def _sw():
    m = importlib.util.module_from_spec(_SPEC_SW)
    _SPEC_SW.loader.exec_module(m)
    return m


def test_lb_bootstrap_point_is_weighted_class_difference():
    sw = _sw()
    cls = {'a': 'c1', 'b': 'c1', 'c': 'c2b', 'd': 'c2b', 'e': 'c2'}
    ra = {'a': 1.0, 'b': 0.5, 'c': 0.0, 'd': 0.5, 'e': 0.0}
    rb = {'a': 1.0, 'b': 1.0, 'c': 1.0, 'd': 0.5, 'e': 1.0}
    r = sw.lb_bootstrap(ra, rb, cls, clusters={})
    assert r['diff'] == pytest.approx(0.16 * 0.25 + 0.45 * 0.5)    # c2 does not enter mrr_lb_est
    assert r['lo'] <= r['diff'] <= r['hi']
    same = sw.lb_bootstrap(ra, ra, cls, clusters={})
    assert same == {'diff': 0.0, 'lo': 0.0, 'hi': 0.0}
    assert sw.lb_bootstrap(ra, rb, cls, clusters={}, keys=['c', 'd'])['diff'] == pytest.approx(0.45 * 0.5)
    m = sw.class_means(rb, cls)
    assert m['c1'] == 1.0 and m['lb'] == pytest.approx(0.16 + 0.45 * 0.75)


def test_select_respects_c1_tolerance():
    sw = _sw()
    rows = [{'tag': 'x', 'sel_lb': 0.50, 'sel_c1': 0.90}, {'tag': 'y', 'sel_lb': 0.45, 'sel_c1': 0.914},
            {'tag': 'z', 'sel_lb': 0.44, 'sel_c1': 0.92}]
    assert sw.select(rows, {'sel_c1': 0.915})['tag'] == 'y'
    assert sw.select(rows, {'sel_c1': 0.99}) is None


def test_reweight_weights_reproduce_post_stratified_mean():
    sw = _sw()
    rng = np.random.default_rng(0)
    h_pct, h_tani = rng.uniform(0, 1, 200), rng.uniform(0, 1, 200)
    h_val = (h_pct > 0.9) * 1.0 + rng.uniform(0, 0.1, 200)
    t_pct, t_tani = rng.uniform(0, 0.95, 300), rng.uniform(0, 0.8, 300)
    w = sw.reweight_weights(h_pct, h_tani, t_pct, t_tani)
    assert w.shape == (200,) and (w >= 0).all() and w.sum() == pytest.approx(1.0)
    # reference: per target bin, mass x harness mean of that bin (fallback: harness pop bin, then all)
    hp, tp = np.digitize(h_pct, sw.PCT_EDGES) - 1, np.digitize(t_pct, sw.PCT_EDGES) - 1
    ht, tt = np.digitize(h_tani, sw.TANI_EDGES) - 1, np.digitize(t_tani, sw.TANI_EDGES) - 1
    ref = 0.0
    for bp in np.unique(tp):
        for bt in np.unique(tt):
            mass = np.mean((tp == bp) & (tt == bt))
            if mass == 0:
                continue
            sel = (hp == bp) & (ht == bt)
            if not sel.any():
                sel = hp == bp
            if not sel.any():
                sel = np.ones(200, bool)
            ref += mass * h_val[sel].mean()
    assert float(w @ h_val) == pytest.approx(ref)


def test_weighted_bootstrap_diff():
    sw = _sw()
    ra = {'a': 0.0, 'b': 1.0, 'c': 0.5}
    rb = {'a': 1.0, 'b': 1.0, 'c': 0.5}
    w = {'a': 0.5, 'b': 0.25, 'c': 0.25}
    r = sw.weighted_bootstrap(ra, rb, w, clusters={})
    assert r['diff'] == pytest.approx(0.5) and r['lo'] <= 0.5 <= r['hi']
    assert sw.weighted_mean(rb, w) == pytest.approx(0.5 + 0.25 + 0.125)
