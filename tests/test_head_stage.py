"""casmi.head_stage: head-of-list second stage at inference (equal to scripts/head_rerank.py on the same columns)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import head_rerank as hr  # noqa: E402
from casmi import head_stage as hs  # noqa: E402

SMI = ['CCO', 'CCN', 'CCC', 'CCCl', 'CCBr', 'CCS', 'CCCO', 'CCCN', 'CCCC', 'CCCCl', 'CCCBr', 'CCCS']


def _random_head(n_mol=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_mol):
        n = int(rng.integers(1, 13))
        cv = np.sort(rng.normal(size=n))[::-1]
        for p in range(n):
            rows.append({'m': m, 'pos': p, 'cv': cv[p], 'smiles': SMI[p],
                         'formula': rng.choice(['F1', 'F2', None]),
                         'ice': rng.random() if rng.random() > 0.3 else np.nan,
                         'mass_err_ppm': rng.normal() + rng.random() * 1e-3,
                         'tani_ref': rng.random(),
                         **{c: (rng.random() if rng.random() > 0.1 else np.nan) for c in
                            ['lib_cos', 'analog_score', 'nb_tani_max', 'nb_mcos_max', 'pop', 'log_nsid', 'log_npmid',
                             'in_pool', 'enc_cos', 'enc_tani', 'fs_score', 'fs_int', 'fs_excess', 'fs_decoy',
                             'is_generated', 'gen_depth']}})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed)   # order must not matter


@pytest.mark.parametrize('K', [5, 10])
def test_build_features_equal_to_the_out_of_fold_experiment(K):
    h = _random_head()
    got = hs.build_features(h, K)
    ref = hr.pair_diffs(hr.head_features(h, K), hr.PAIR_COLS)
    assert len(got) == len(ref)
    shared = [c for c in ref.columns if c in got.columns]
    assert {'gap_lead', 'cv_z', 'cv_soft', 'ice_z', 'ice_hrank', 'd_ice', 'd_ice_z', 'd_mass_err_ppm',
            'n_same_formula_head', 'enc_cos_hz', 'tani_ref'} <= set(shared)
    pd.testing.assert_frame_equal(got[shared].reset_index(drop=True), ref[shared].reset_index(drop=True))


@pytest.mark.parametrize('K', [5, 10])
def test_build_features_with_glacier_equal_to_the_experiment(K):
    h = _random_head(seed=3)
    rng = np.random.default_rng(4)
    h['gla'] = np.where(rng.random(len(h)) > 0.4, rng.random(len(h)), np.nan)
    got = hs.build_features(h, K)
    ref = hr.pair_diffs(hr.head_features(h, K), hr.PAIR_COLS)
    gla = ['gla', 'gla_cov', 'gla_ncov', 'gla_z', 'gla_hrank', 'd_gla', 'd_gla_z']
    assert set(gla) <= set(got.columns)
    shared = [c for c in ref.columns if c in got.columns]
    pd.testing.assert_frame_equal(got[shared].reset_index(drop=True), ref[shared].reset_index(drop=True))
    # without a gla column nothing GLACIER is built (the v1 ICEBERG-only path is unchanged)
    assert not any(c.startswith(('gla', 'd_gla')) for c in hs.build_features(h.drop(columns='gla'), K).columns)


def test_build_features_with_judge_column_builds_judge_signal_and_differences():
    h = _random_head(seed=5)
    rng = np.random.default_rng(6)
    h['judge'] = np.where(rng.random(len(h)) > 0.2, rng.normal(size=len(h)), np.nan)
    got = hs.build_features(h, 10)
    judge = ['judge', 'judge_cov', 'judge_ncov', 'judge_z', 'judge_hrank', 'd_judge', 'd_judge_z']
    assert set(judge) <= set(got.columns)
    g = got.sort_values(['m', 'pos'])
    m0 = g[g['m'] == g['m'].iloc[0]]
    x = m0['judge'].to_numpy(float)
    if np.isfinite(x).sum() > 1 and len(m0) > 1 and np.isfinite(x[0]):
        assert np.allclose(m0['d_judge'].to_numpy()[1:], x[1:] - x[0], equal_nan=True)
    # everything else is identical to the head built without the judge column (production path unchanged)
    base = hs.build_features(h.drop(columns='judge'), 10)
    assert not any(c.startswith(('judge', 'd_judge')) for c in base.columns)
    pd.testing.assert_frame_equal(got[base.columns].reset_index(drop=True), base.reset_index(drop=True))


def test_head_rows_glacier_only_when_given():
    rec = {'molecule_id': 'm', 'first': [], 'smiles': ['CCO', 'CCN'], 'score': [2.0, 1.0]}
    ident = {'CCO': 'E', 'CCN': 'N'}.get
    assert 'gla' not in hs.head_rows(rec, {}, K=10, identity=ident).columns
    h = hs.head_rows(rec, {}, K=10, identity=ident, gla={'CCN': 0.4})
    assert np.isnan(h['gla'].iat[0]) and h['gla'].iat[1] == 0.4


def test_dump_columns_never_ask_for_glacier():
    cfg = {'feature_list': ['cv', 'pop', 'gla', 'gla_z', 'gla_cov', 'd_gla', 'ice_z']}
    assert not any(c.startswith('gla') for c in hs.dump_columns(cfg)) and 'pop' in hs.dump_columns(cfg)


def test_tani_ref_is_leader_for_others_and_rank2_for_leader():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = {s: gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in ('CCO', 'CCN', 'c1ccccc1O')}
    h = pd.DataFrame({'m': [0, 0, 0, 1], 'pos': [0, 1, 2, 0], 'smiles': ['CCO', 'CCN', 'c1ccccc1O', 'CCO']})
    t = hs.tani_ref(h)
    assert t[0] == pytest.approx(DataStructs.TanimotoSimilarity(fp['CCO'], fp['CCN']))
    assert t[2] == pytest.approx(DataStructs.TanimotoSimilarity(fp['c1ccccc1O'], fp['CCO']))
    assert np.isnan(t[3])                       # a one-row head has no reference


def test_pick_and_conf_equal_to_experiment():
    rng = np.random.default_rng(1)
    gid = np.repeat(np.arange(20), 4)
    pos = np.tile(np.arange(4), 20)
    s = rng.normal(size=80)
    s[5] = s[6]                                  # a tie: the first by pos wins in both
    a = hs.pick_and_conf(gid, pos, s, 20)
    b = hr.pick_and_conf(gid, pos, s, 20)
    assert (a[0] == b[0]).all() and np.allclose(a[1], b[1])


def test_head_order_matches_experiment_thr_order():
    rng = np.random.default_rng(2)
    for _ in range(50):
        n = int(rng.integers(2, 11))
        pos, s = np.arange(n), rng.normal(size=n)
        pick, conf = hs.pick_and_conf(np.zeros(n, int), pos, s, 1)
        for change in (False, True):
            order = hs.head_order(pos, s, change, pick)
            key = hr.order_key('thr', np.zeros(n, int), pos, s, pick=pick, change=np.array([change]))
            ranks = hr.new_ranks(np.zeros(n, int), pos, key)
            assert order == [int(p) for p in np.argsort(ranks)]


def test_final_list_lead_and_reorder():
    cur = ['A', 'X', 'B', 'Y', 'C']              # fused order: X, Y come from below the head
    head = ['A', 'B', 'C']                        # raw ranker head
    order = [2, 1, 0]                             # C wins and the leader changes
    assert hs.final_list(cur, head, order, 2.0, 1.0, 'lead') == ['C', 'A', 'X', 'B', 'Y']
    assert hs.final_list(cur, head, order, 0.5, 1.0, 'lead') == cur          # below the threshold: untouched
    assert hs.final_list(cur, head, order, 2.0, 1.0, 'reorder') == ['C', 'B', 'A', 'X', 'Y']
    assert hs.final_list(cur, head, [0, 2, 1], 0.5, 1.0, 'reorder') == ['A', 'C', 'B', 'X', 'Y']
    # an item outside the current list (cut at 25): prepended, the list keeps its length
    assert hs.final_list(['A', 'B'], ['A', 'B', 'Z'], [2, 0, 1], 3.0, 1.0, 'lead') == ['Z', 'A']
    # identity key: a tautomer string of C in the current list is the same identity
    assert hs.final_list(['A', 'c'], ['A', 'C'], [1, 0], 3.0, 1.0, 'lead', key=str.upper) == ['C', 'A']
    with pytest.raises(ValueError):
        hs.final_list(cur, head, order, 2.0, 1.0, 'full')


def test_head_rows_identity_dedup_cut_and_ice():
    rec = {'molecule_id': 'm', 'first': [], 'smiles': ['CCO', 'OCC', 'CCN', 'xx', 'CCC'],
           'score': [5.0, 4.5, 4.0, 3.0, 2.0], 'formula': ['C2H6O', 'C2H6O', 'C2H7N', None, 'C3H8'],
           'feat': {'pop': [1.0, 2.0, None, 4.0, float('nan')]}}
    ident = {'CCO': 'E', 'OCC': 'E', 'CCN': 'N', 'xx': None, 'CCC': 'P'}.get
    h = hs.head_rows(rec, {'CCN': 0.7}, K=2, m=3, identity=ident)
    assert h['smiles'].tolist() == ['CCO', 'CCN'] and h['pos'].tolist() == [0, 1] and (h['m'] == 3).all()
    assert h['cv'].tolist() == [5.0, 4.0] and h['formula'].tolist() == ['C2H6O', 'C2H7N']
    assert h['pop'].iat[0] == 1.0 and np.isnan(h['pop'].iat[1])
    assert np.isnan(h['ice'].iat[0]) and h['ice'].iat[1] == 0.7
    assert hs.head_rows(rec, {}, K=10, identity=ident)['smiles'].tolist() == ['CCO', 'CCN', 'CCC']


def _cfg_dir(tmp_path, **kw):
    d = tmp_path / 'head'
    d.mkdir()
    (d / 'model.txt').write_text('fake')
    (d / 'features.json').write_text(json.dumps({'features': ['cv', 'ice_z', 'pop', 'd_pop']}))
    (d / 'head.json').write_text(json.dumps({'K': 10, 'threshold': 1.5, 'rule': 'lead', **kw}))
    return d


def test_read_config(tmp_path):
    assert hs.read_config(tmp_path) is None                       # no head.json: stage off
    d = _cfg_dir(tmp_path)
    cfg = hs.read_config(d)
    assert cfg['K'] == 10 and cfg['threshold'] == 1.5 and cfg['rule'] == 'lead'
    assert cfg['feature_list'] == ['cv', 'ice_z', 'pop', 'd_pop'] and Path(cfg['model_path']).is_file()
    assert set(hs.dump_columns(cfg)) >= {'pop', 'lib_cos', 'mass_err_ppm'} and 'cv' not in hs.dump_columns(cfg)
    (d / 'head.json').write_text('{broken')
    assert hs.read_config(d) is None
    (d / 'head.json').write_text(json.dumps({'threshold': 1.0, 'rule': 'nope'}))
    assert hs.read_config(d) is None


class FakeModel:
    """Scores a head row by its ICEBERG value (the stage's model is a LightGBM booster on the same matrix)."""
    def __init__(self, feats):
        self.j = feats.index('ice')

    def predict(self, x):
        return np.nan_to_num(np.asarray(x, float)[:, self.j], nan=-1.0) * 10


def _records():
    feat = {'pop': [1.0, 1.0, 1.0, 1.0]}
    return [{'molecule_id': 'm1', 'first': [], 'smiles': ['CCO', 'CCN', 'CCC', 'CCCl'], 'score': [4.0, 3.0, 2.0, 1.0],
             'feat': feat, 'formula': ['A', 'B', 'C', 'D']},
            {'molecule_id': 'm2', 'first': [], 'smiles': ['CCS', 'CCBr'], 'score': [2.0, 1.0],
             'feat': {'pop': [1.0, 1.0]}, 'formula': ['A', 'A']},
            {'molecule_id': 'm3', 'first': ['CCO'], 'smiles': ['CCN'], 'score': [1.0], 'feat': {'pop': [1.0]}}]


def test_apply_stage_changes_leader_only_above_threshold():
    feats = ['cv', 'ice', 'ice_z', 'pop', 'd_pop', 'gap_lead']
    cfg = {'K': 10, 'threshold': 5.0, 'rule': 'lead', 'feature_list': feats}
    sub = pd.DataFrame({'molecule_id': ['m1', 'm2', 'm3'],
                        'smiles': ['CCO;CCCl;CCN;CCC', 'CCS;CCBr', 'CCO;CCN']})
    ice = pd.DataFrame({'molecule_id': ['m1', 'm1', 'm1', 'm2', 'm2'], 'smiles': ['CCO', 'CCN', 'CCC', 'CCS', 'CCBr'],
                        'ice_ent': [0.1, 0.2, 0.9, 0.5, 0.6]})
    new, st = hs.apply_stage(sub, _records(), ice, cfg, FakeModel(feats))
    # m1: CCC (ice 0.9) beats the leader by 8 > 5 -> moves to rank 1, the rest keeps the submitted (fused) order
    assert new.loc[0, 'smiles'] == 'CCC;CCO;CCCl;CCN'
    assert new.loc[1, 'smiles'] == 'CCS;CCBr'          # m2: margin 1 < 5, untouched
    assert new.loc[2, 'smiles'] == 'CCO;CCN'            # m3: library prefix, skipped
    assert st['molecules'] == 2 and st['leader_changes'] == 1 and st['prefixed'] == 1 and st['mismatch'] == 0
    assert sub.loc[0, 'smiles'] == 'CCO;CCCl;CCN;CCC'   # the input is never modified


def test_apply_stage_reorder_rule_and_mismatch():
    feats = ['cv', 'ice', 'pop']
    cfg = {'K': 10, 'threshold': 100.0, 'rule': 'reorder', 'feature_list': feats}
    sub = pd.DataFrame({'molecule_id': ['m1', 'm2'], 'smiles': ['CCO;CCCl;CCN;CCC', 'CCBr;CCS']})
    ice = pd.DataFrame({'molecule_id': ['m1'] * 4, 'smiles': ['CCO', 'CCN', 'CCC', 'CCCl'],
                        'ice_ent': [0.1, 0.2, 0.9, 0.0]})
    new, st = hs.apply_stage(sub, _records()[:2], ice, cfg, FakeModel(feats))
    assert new.loc[0, 'smiles'] == 'CCO;CCC;CCN;CCCl'   # leader locked (threshold not reached), head by the model
    assert new.loc[1, 'smiles'] == 'CCBr;CCS'           # m2: submitted leader is not the head leader -> untouched
    assert st['mismatch'] == 1 and st['leader_changes'] == 0 and st['lists_changed'] == 1


class GlaModel:
    """Scores a head row by its GLACIER value."""
    def __init__(self, feats):
        self.j = feats.index('gla')

    def predict(self, x):
        return np.nan_to_num(np.asarray(x, float)[:, self.j], nan=-1.0) * 10


def test_apply_stage_with_glacier_scores_and_without_them():
    feats = ['cv', 'ice', 'gla', 'gla_z', 'gla_cov', 'd_gla', 'pop']
    cfg = {'K': 10, 'threshold': 5.0, 'rule': 'lead', 'feature_list': feats, 'signals': ['ice', 'gla']}
    sub = pd.DataFrame({'molecule_id': ['m1', 'm2'], 'smiles': ['CCO;CCCl;CCN;CCC', 'CCS;CCBr']})
    ice = pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO'], 'ice_ent': [0.5]})
    gla = pd.DataFrame({'molecule_id': ['m1', 'm1'], 'smiles': ['CCO', 'CCN'], 'gla_ent': [0.1, 0.9]})
    new, st = hs.apply_stage(sub, _records()[:2], ice, cfg, GlaModel(feats), gla_scores=gla)
    assert new.loc[0, 'smiles'] == 'CCN;CCO;CCCl;CCC'   # GLACIER promotes CCN (9 - 1 > 5)
    assert new.loc[1, 'smiles'] == 'CCS;CCBr'           # m2: no GLACIER scores (no [M+H]+): NaN, untouched
    assert st['with_gla'] == 1 and st['leader_changes'] == 1
    with pytest.raises(ValueError):
        hs.apply_stage(sub, _records()[:2], ice, cfg, GlaModel(feats))
    assert hs.needs_glacier(cfg) and not hs.needs_glacier({'signals': ['ice']}) and not hs.needs_glacier({})


def test_fallback_config_and_glacier_frame(tmp_path):
    d = _cfg_dir(tmp_path, signals=['ice', 'gla'], fallback='v1')
    assert hs.fallback_config(d, hs.read_config(d)) is None          # no v1/ yet
    v1 = d / 'v1'
    v1.mkdir()
    (v1 / 'model.txt').write_text('fake')
    (v1 / 'features.json').write_text(json.dumps({'features': ['cv', 'ice_z']}))
    (v1 / 'head.json').write_text(json.dumps({'K': 10, 'threshold': 1.4, 'rule': 'reorder', 'signals': ['ice']}))
    fb = hs.fallback_config(d, hs.read_config(d))
    assert fb['threshold'] == 1.4 and fb['feature_list'] == ['cv', 'ice_z'] and not hs.needs_glacier(fb)
    assert hs.fallback_config(v1, fb) is None                         # v1 has no fallback of its own
    recs = [{'molecule_id': 'a', 'first': [], 'smiles': ['CCO', 'OCC', 'CCN'], 'score': [3.0, 2.0, 1.0]},
            {'molecule_id': 'b', 'first': ['CCC'], 'smiles': ['CCS'], 'score': [1.0]}]
    ident = {'CCO': 'E', 'OCC': 'E', 'CCN': 'N', 'CCS': 'S'}.get
    fr = hs.glacier_frame(recs, 10, identity=ident)
    assert fr['smiles'].tolist() == ['CCO', 'CCN'] and fr['base_rank'].tolist() == [0, 1]
    assert (fr['molecule_id'] == 'a').all() and (fr['seed'] == 0).all()
    assert hs.glacier_frame(recs, 1, identity=ident)['smiles'].tolist() == ['CCO']


def test_apply_stage_without_features_in_the_dump_does_nothing():
    cfg = {'K': 10, 'threshold': 0.0, 'rule': 'lead', 'feature_list': ['cv', 'ice']}
    recs = [{k: v for k, v in r.items() if k != 'feat'} for r in _records()[:2]]
    sub = pd.DataFrame({'molecule_id': ['m1', 'm2'], 'smiles': ['CCO;CCCl;CCN;CCC', 'CCS;CCBr']})
    new, st = hs.apply_stage(sub, recs, pd.DataFrame(columns=['molecule_id', 'smiles', 'ice_ent']), cfg,
                             FakeModel(['cv', 'ice']))
    assert new.equals(sub) and st['no_features'] == 2 and st['molecules'] == 0
