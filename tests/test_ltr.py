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
