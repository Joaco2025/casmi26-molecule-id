import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import identity_audit  # noqa: E402

from casmi import gen_rank, twins  # noqa: E402
from casmi.metric import identity, std_ik14  # noqa: E402

KETO, ENOL = 'CC(C)=O', 'C=C(C)O'   # one metric identity, two standard InChIKeys
OTHER = 'CCC=O'


def scored_frame():
    """A molecule's scored rows: keto (pool, popular), enol (library-only, cosine), enol again generated, other."""
    return pd.DataFrame({
        'smiles': [KETO, ENOL, ENOL, OTHER],
        'lib_cos': [0.0, 0.6, 0.0, 0.9], 'lib_matched': [0.0, 5.0, 0.0, 7.0], 'in_pool': [1.0, 0.0, 0.0, 1.0],
        'pop': [20.0, 0.0, np.nan, 3.0], 'log_nsid': [9.0, 0.0, np.nan, 2.0], 'log_npmid': [5.0, 0.0, np.nan, 1.0],
        'in_coconut': [1.0, 0.0, np.nan, 0.0], 'pop_rel': [0.0, -20.0, np.nan, -17.0],
        'lib_cos_rel': [-0.9, -0.3, -0.9, 0.0], 'rule_score': [20.0, 1.2, np.nan, 4.8],
        'rule_rank': [0.0, 2.0, 3.0, 1.0], 'is_generated': [0, 0, 1, 0], 'fs_score': [0.1, 0.2, 0.3, 0.4]})


def test_read_twins_config(tmp_path):
    assert twins.read_twins_config(tmp_path) is None
    (tmp_path / 'twins.json').write_text(json.dumps({'merge': 'M2'}))
    assert twins.read_twins_config(tmp_path) == {'merge': 'M2'}
    (tmp_path / 'twins.json').write_text(json.dumps({'merge': 'M9'}))
    assert twins.read_twins_config(tmp_path) is None
    (tmp_path / 'twins.json').write_text('not json')
    assert twins.read_twins_config(tmp_path) is None


def test_keto_enol_are_twins():
    assert identity(KETO) == identity(ENOL) and std_ik14(KETO) != std_ik14(ENOL)


def test_merge_twins_equals_the_audit_definition_on_random_frames():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({'seed': rng.integers(0, 2, n), 'molecule_id': rng.choice(['a', 'b', 'c'], n),
                       'ident': rng.choice(['x', 'y', 'z', None], n), 'is_generated': rng.integers(0, 2, n)})
    for c in twins.INFO_COLS + ['pop_rel', 'lib_cos_rel', 'rule_score']:
        v = rng.random(n)
        v[rng.random(n) < 0.2] = np.nan
        df[c] = v
    for mask in (None, df['is_generated'].to_numpy() == 0):
        ref = identity_audit.merge_twins(df, mask)
        got = twins.merge_twins(df, mask)
        pd.testing.assert_frame_equal(got, ref)


def test_merge_molecule_m2_merges_all_rows_and_keeps_layout():
    df = scored_frame()
    out = twins.merge_molecule(df, {'merge': 'M2'})
    assert list(out.columns) == list(df.columns) and len(out) == len(df)
    assert out['lib_cos'].tolist() == [0.6, 0.6, 0.6, 0.9]
    assert out['pop'].tolist() == [20.0, 20.0, 20.0, 3.0]
    assert out['in_coconut'].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert out['in_pool'].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert np.allclose(out['lib_cos_rel'], [-0.3, -0.3, -0.3, 0.0])
    assert np.allclose(out['pop_rel'].to_numpy()[[0, 1, 3]], [0.0, 0.0, -17.0])
    assert np.isnan(out['pop_rel'].iat[2]) and np.isnan(out['rule_score'].iat[2])   # NaN old value: delta 0
    assert np.allclose(out['rule_score'].to_numpy()[[0, 1, 3]], [21.2, 21.2, 4.8])
    assert out['fs_score'].tolist() == df['fs_score'].tolist() and out['rule_rank'].tolist() == df['rule_rank'].tolist()


def test_merge_molecule_m1_leaves_generated_rows_alone():
    out = twins.merge_molecule(scored_frame(), {'merge': 'M1'})
    assert out['lib_cos'].tolist() == [0.6, 0.6, 0.0, 0.9]
    assert out['pop'].tolist()[:2] == [20.0, 20.0] and np.isnan(out['pop'].iat[2])


def test_merge_molecule_matches_the_audit_on_an_export_shaped_frame():
    df = scored_frame()
    exp = df.assign(seed=0, molecule_id='m', ident=[identity(s) for s in df['smiles']])
    ref = identity_audit.merge_twins(exp).drop(columns=['seed', 'molecule_id', 'ident'])
    pd.testing.assert_frame_equal(twins.merge_molecule(df, {'merge': 'M2'}), ref)


TAUTOMER_SETS = [
    ['CC(C)=O', 'C=C(C)O'],                                   # keto / enol (C-H tautomer)
    ['O=c1cccc[nH]1', 'Oc1ccccn1'],                           # 2-pyridone / 2-hydroxypyridine
    ['CC(=O)Nc1ccccc1', 'CC(O)=Nc1ccccc1'],                   # amide / imidic acid
    ['O=C1CCCCC1C=O', 'O=C1CCCCC1=CO'],                       # 1,3-dicarbonyl / enol
    ['C[N+](=O)[O-]', 'CN(=O)=O'],                            # charge-separated / hypervalent nitro
    ['N[C@@H](C)C(=O)O', 'NC(C)C(=O)O', 'C[C@H](N)C(=O)O'],   # stereo stripped
]


def test_skeleton_key_is_shared_by_metric_twins_and_separates_isomers():
    for s in TAUTOMER_SETS:
        ids = {identity(x) for x in s}
        if len(ids) == 1:   # only twins of the metric need to share the key
            assert len({twins.skeleton_key(x) for x in s}) == 1, s
    assert twins.skeleton_key('Cc1ccc(O)cc1') != twins.skeleton_key('Cc1cccc(O)c1')   # positional isomers
    assert twins.skeleton_key('not a smiles') is None
    assert twins.skeleton_key('[H]OC(C)C') == twins.skeleton_key('OC(C)C')               # explicit H atoms


def test_prefiltered_identities_give_the_same_merge_as_identities_of_every_row():
    smiles = [x for s in TAUTOMER_SETS for x in s] + ['Cc1ccc(O)cc1', 'Cc1cccc(O)c1', 'COc1ccccc1', 'xx']
    n = len(smiles)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({'smiles': smiles, 'rule_rank': np.arange(n, dtype=float), 'is_generated': rng.integers(0, 2, n)})
    for c in twins.INFO_COLS + ['pop_rel', 'lib_cos_rel', 'rule_score']:
        df[c] = rng.random(n)
    full = twins.merge_molecule(df, {'merge': 'M2', 'prefilter': False})
    fast = twins.merge_molecule(df, {'merge': 'M2'})
    pd.testing.assert_frame_equal(fast, full)
    assert not full.equals(df)                                  # something did merge
    ids = twins.twin_identities(smiles)
    assert ids[smiles.index('COc1ccccc1')] is None             # singleton skeleton: identity never computed
    assert ids[0] == ids[1] == identity('CC(C)=O')


def test_merge_molecule_without_config_is_the_same_object():
    df = scored_frame()
    assert twins.merge_molecule(df, None) is df and twins.merge_molecule(df, {}) is df


class _LibCosLTR:
    features = ['lib_cos']

    def predict(self, frame):
        return frame['lib_cos'].to_numpy(float) + 0.01 * frame['pop'].fillna(0).to_numpy(float)


def test_score_order_uses_merged_features_only_when_the_model_asks():
    df = scored_frame()
    plain = _LibCosLTR()
    base = gen_rank.score_order([], df, None, plain)
    assert base == gen_rank.order_from_scores([], df, plain.predict(df))      # no attribute: unchanged
    off = _LibCosLTR()
    off.twins = None
    assert gen_rank.score_order([], df, None, off) == base
    on = _LibCosLTR()
    on.twins = {'merge': 'M2'}
    got = gen_rank.score_order([], df, None, on)
    merged = twins.merge_molecule(df, {'merge': 'M2'})
    assert got == gen_rank.order_from_scores([], merged, on.predict(merged))
    assert got[0] == OTHER and identity(got[1]) == identity(KETO)


class _FragLTR(_LibCosLTR):
    def __init__(self, cfg):
        self.frag, self.topn, self.twins, self.seen = {'topn': 2}, _LibCosLTR(), cfg, []

    def predict(self, frame):
        self.seen.append(frame.copy())
        return super().predict(frame)


def test_score_order_merges_after_the_fragment_stage(monkeypatch):
    """The first-stage top-N (rows that get fragment features) is chosen on the UNMERGED rows, as in the exports the
    merged model was trained on; only the final ranker sees the merged evidence."""
    calls = {}

    def fake_apply_frag(both, group, frag, topn, scorer):
        calls['lib_cos'] = both['lib_cos'].tolist()
        return both.copy()

    monkeypatch.setattr(gen_rank, 'apply_frag', fake_apply_frag)
    df = scored_frame()
    m = _FragLTR({'merge': 'M2'})
    gen_rank.score_order([], df, None, m)
    assert calls['lib_cos'] == df['lib_cos'].tolist()
    assert m.seen[-1]['lib_cos'].tolist() == [0.6, 0.6, 0.6, 0.9]


def test_load_gen_model_reads_twins_json(tmp_path):
    class M:
        pass

    assert gen_rank.load_gen_model(tmp_path, loader=lambda d: M()).twins is None
    (tmp_path / 'twins.json').write_text(json.dumps({'merge': 'M2'}))
    assert gen_rank.load_gen_model(tmp_path, loader=lambda d: M()).twins == {'merge': 'M2'}
