import numpy as np
import pandas as pd

from casmi.fingerprints import morgan_packed
from casmi.metric import identity

from casmi import gen_rank  # noqa: E402

CRESOLS = ['Cc1ccc(O)cc1', 'Cc1cccc(O)c1', 'COc1ccccc1', 'OCc1ccccc1']   # C7H8O pool rows


def head_frame(smiles=CRESOLS, enc=(0.1, 0.4, 0.3, 0.2)):
    n = len(smiles)
    df = pd.DataFrame({'smiles': smiles, 'in_pool': 1.0, 'enc_tani': list(enc), 'enc_cos': list(enc),
                       'n_same_formula': 4.0, 'nb_n': 1.0, 'nb_mcos_max': 0.8, 'nb_mcos_mean': 0.8,
                       'n_pool': float(n), 'is_pos': 1.0, 'n_spectra': 1.0, 'adduct_code': 0.0,
                       'lib_cos': 0.0, 'lib_matched': 0.0, 'analog_score': 0.1, 'nb_tani_max': 0.2,
                       'nb_tani_top1': 0.2, 'pop': 1.0, 'log_nsid': 1.0, 'log_npmid': 0.0, 'in_coconut': 0.0,
                       'mass_err_ppm': 0.0, 'frac_same_formula': 1.0, 'rule_score': 1.0,
                       'rule_rank': np.arange(n, dtype=float)})
    df.attrs['fps'] = morgan_packed(smiles)
    return df


def group():
    return pd.DataFrame({'precursor_mz': [109.0648], 'adduct': ['[M+H]+'], 'ionization_mode': ['positive']})


def test_select_parents_rule_then_enc_and_skip():
    s, r, k = gen_rank.select_parents(CRESOLS, np.array([0.1, 0.4, 0.3, 0.9]), np.array([False, True, False, False]),
                                      n_rule=2, n_enc=1)
    assert s == [CRESOLS[0], CRESOLS[2], CRESOLS[3]]     # skipped row 1 never a parent; enc pick = row 3
    assert r == [0.0, 2.0, 3.0] and k == [0, 0, 1]


def test_generated_rows_layout():
    neigh = pd.DataFrame({'smiles': ['Cc1ccccc1'], 'mcos': [0.8]})   # a parent is never returned: not the target
    out = gen_rank.generated_rows(group(), head_frame(), neigh, None, k=500, time_budget=None, top_n=50)
    assert len(out) > 0
    assert identity('Cc1ccccc1O') in {identity(s) for s in out['smiles']}
    assert not set(map(identity, CRESOLS)) & set(map(identity, out['smiles']))     # pool rows never regenerated
    assert (out['is_generated'] == 1).all() and (out['in_pool'] == 0).all() and (out['lib_cos'] == 0).all()
    for c in gen_rank.POOL_ONLY_NAN:
        assert out[c].isna().all()
    assert (out['rule_rank'] == 500 + out['gen_rank']).all()
    assert (out['nb_n'] == 1.0).all() and (out['n_same_formula'] == 4.0).all()
    assert out['mass_err_ppm'].abs().max() < 20


class FakeLTR:
    k = 500
    features = ['enc_tani', 'is_generated']

    def predict(self, frame):
        return frame['enc_tani'].to_numpy() + 0.0 * frame['is_generated'].fillna(0).to_numpy()


def test_ltr_gen_order_can_put_a_generated_candidate_first():
    target = 'Cc1ccccc1O'   # not in the pool; the encoder points at it
    bits = np.unpackbits(morgan_packed([target]).view(np.uint8), bitorder='little').astype(np.float32)
    neigh = pd.DataFrame({'smiles': ['Cc1ccccc1'], 'mcos': [0.8]})   # a parent is never returned: not the target
    out = gen_rank.ltr_gen_order([], head_frame(), neigh, group(), FakeLTR(), bits, time_budget=None)
    assert identity(out[0]) == identity(target)
    assert len(out) == len({identity(s) for s in out}) <= 25


def test_ltr_gen_order_drops_excluded_pool_rows_but_keeps_generated_truth():
    target = 'Cc1ccccc1O'
    bits = np.unpackbits(morgan_packed([target]).view(np.uint8), bitorder='little').astype(np.float32)
    head = head_frame(CRESOLS + ['Oc1ccccc1C'], enc=(0.1, 0.4, 0.3, 0.2, 0.0))   # last row = the truth, in the pool
    neigh = pd.DataFrame({'smiles': ['Cc1ccc(O)cc1'], 'mcos': [0.8]})
    out = gen_rank.ltr_gen_order([], head, neigh, group(), FakeLTR(), bits, exclude_ident={identity(target)},
                                 time_budget=None)
    assert identity(target) not in {identity(s) for s in out}   # excluded pool row gone, and not regenerated:
    # the truth's pool smiles is in exclude_smiles, exactly as in build_ltr_dataset_gen (K rows incl. excluded)


def test_rank_molecule_gen_end_to_end_and_fallback(tiny_library, tmp_path):
    from casmi.candidates import CandidateIndex, write_candidates
    from conftest import CAFF_FRAGS, CAFF_INTS, CAFFEINE, tiny_pool_frame
    path = tmp_path / 'pool.parquet'
    write_candidates(tiny_pool_frame(), path, row_group_size=2)
    idx = CandidateIndex(path)
    g = pd.DataFrame([dict(molecule_id='m', spectrum_id=f's{i}', ms2_mzs=np.array(CAFF_FRAGS, float),
                           ms2_normalized_intensities=np.array(CAFF_INTS, float), adduct='[M+H]+',
                           ionization_mode='positive', precursor_mz=195.087652) for i in range(2)])

    class Model(FakeLTR):
        features = ['enc_tani', 'is_generated', 'lib_cos']

        def predict(self, frame):
            return frame['lib_cos'].to_numpy() + frame['enc_tani'].to_numpy()

    out = gen_rank.rank_molecule_gen(g, tiny_library, idx, ltr=Model(), enc_probs=None, time_budget=None)
    assert out and identity(out[0]) == identity(CAFFEINE)

    class Broken(FakeLTR):
        def predict(self, frame):
            raise RuntimeError('boom')

    fb = gen_rank.rank_molecule_gen(g, tiny_library, idx, ltr=Broken(), enc_probs=None, time_budget=None)
    assert fb and identity(fb[0]) == identity(CAFFEINE)      # backup order (rule) instead of an exception


def test_generated_rows_with_denovo_source():
    neigh = pd.DataFrame({'smiles': ['Cc1ccccc1'], 'mcos': [0.8]})
    dn = pd.DataFrame({'smiles': ['OCc1ccccc1', 'c1ccc(O)c(C)c1', 'CC1=CC(=O)CC=C1', 'CCC'],   # pool dup, edit dup,
                       'lp': [-1.0, -2.0, -3.0, -4.0], 'formula': ['C7H8O', 'C7H8O', 'C7H8O', 'C3H8']})
    out = gen_rank.generated_rows(group(), head_frame(), neigh, None, k=500, time_budget=None, top_n=50, denovo=dn)
    src = out[out['gen_source'] == 1]
    assert identity('CC1=CC(=O)CC=C1') in {identity(s) for s in src['smiles']}       # new structure kept
    assert identity('OCc1ccccc1') not in {identity(s) for s in src['smiles']}         # already in the pool
    assert len({identity(s) for s in out['smiles']}) == len(out)                      # no duplicate with the edits
    assert identity('CCC') not in {identity(s) for s in out['smiles']}                # other formula: dropped
    assert src['gen_depth'].isna().all() and src['gen_parent_tani'].isna().all()
    assert (src['dn_lp'] == -3.0).all() and out.loc[out['gen_source'] == 0, 'dn_lp'].isna().all()
    assert (src['rule_rank'] >= 500 + 50).all()
    assert out.loc[out['gen_source'] == 0, 'gen_source'].notna().all()


def test_load_denovo_and_edits_only(tmp_path):
    df = pd.DataFrame({'seed': [0, 0, 1], 'molecule_id': ['a', 'a', 'b'], 'smiles': ['CCO', 'CCC', 'CCN'],
                       'lp': [-2.0, -1.0, -3.0], 'formula': ['C2H6O', 'C3H8', 'C2H7N'], 'enc': [0.1, 0.2, 0.3]})
    df.to_parquet(tmp_path / 'c.parquet')
    d = gen_rank.load_denovo([tmp_path / 'c.parquet'], n_max=1)
    assert set(d) == {(0, 'a'), (1, 'b')} and d[(0, 'a')]['smiles'].tolist() == ['CCC']   # best lp kept
    assert gen_rank.load_denovo(None) == {}
    neigh = pd.DataFrame({'smiles': ['Cc1ccccc1'], 'mcos': [0.8]})
    dn = pd.DataFrame({'smiles': ['CC1=CC(=O)CC=C1'], 'lp': [-1.0], 'formula': ['C7H8O']})
    both_dn = gen_rank.pool_gen_frame(head_frame(), neigh, group(), 500, None, time_budget=None, denovo=dn)
    both = gen_rank.edits_only(both_dn)
    ref = gen_rank.pool_gen_frame(head_frame(), neigh, group(), 500, None, time_budget=None)
    assert (both_dn['gen_source'] == 1).sum() == 1 and not (both['gen_source'] == 1).any()
    cols = [c for c in ref.columns if c != '_grp']
    pd.testing.assert_frame_equal(both[cols].reset_index(drop=True), ref[cols].reset_index(drop=True))


def test_append_denovo_matches_one_pass_pool_gen_frame():
    neigh = pd.DataFrame({'smiles': ['Cc1ccccc1'], 'mcos': [0.8]})
    dn = pd.DataFrame({'smiles': ['CC1=CC(=O)CC=C1', 'C=C1C=CC(O)C=C1'], 'lp': [-1.0, -2.0], 'formula': ['C7H8O'] * 2})
    head = head_frame()
    ref = gen_rank.pool_gen_frame(head, neigh, group(), 500, None, time_budget=None, denovo=dn)
    both = gen_rank.pool_gen_frame(head, neigh, group(), 500, None, time_budget=None)
    payload = gen_rank.gd_payload(head, both, neigh, group(), [], 500, None)
    got = gen_rank.append_denovo(payload, dn, None)
    cols = [c for c in ref.columns if c != '_grp']
    pd.testing.assert_frame_equal(got[cols].reset_index(drop=True), ref[cols].reset_index(drop=True))
    assert gen_rank.stage_c(payload, dn, FakeLTR(), None)          # scores and orders without error


class FakeScorer:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def score(self, smiles, group):
        from casmi.fragscore import FRAG_BASE
        if self.fail:
            raise RuntimeError('frag boom')
        self.calls.append(list(smiles))
        return pd.DataFrame([[float(len(s))] * len(FRAG_BASE) for s in smiles], columns=FRAG_BASE)


class TopN(FakeLTR):
    features = ['enc_tani']


class FragModel(FakeLTR):
    features = ['enc_tani', 'fs_score_rel']

    def predict(self, frame):
        return frame['fs_score'].fillna(-1).to_numpy()


def test_apply_frag_topn_masks_and_relative():
    from casmi.fragscore import FRAG_BASE
    both = gen_rank.pool_gen_frame(head_frame(), pd.DataFrame({'smiles': ['Cc1ccccc1'], 'mcos': [0.8]}), group(), 500,
                                   None, time_budget=None)
    sc = FakeScorer()
    df = gen_rank.apply_frag(both, group(), {'topn': 2}, TopN(), sc)
    assert len(sc.calls) == 1 and len(sc.calls[0]) == 2                 # only the top-2 by the first-stage ranker
    assert df[FRAG_BASE[0]].notna().sum() == 2 and 'fs_score_rel' in df and 'fs_score_rk' in df
    full = gen_rank.apply_frag(both, group(), {'topn': None}, None, FakeScorer())
    assert full['fs_score'].notna().all()


def test_score_order_uses_frag_and_falls_back_to_topn_ranker():
    both = gen_rank.pool_gen_frame(head_frame(), pd.DataFrame({'smiles': ['Cc1ccccc1'], 'mcos': [0.8]}), group(), 500,
                                   None, time_budget=None)
    m = FragModel()
    m.frag, m.topn, m.scorer = {'topn': None}, TopN(), FakeScorer()
    out = gen_rank.score_order([], both, group(), m)
    assert len(out[0]) == max(len(s) for s in both['smiles'])           # longest SMILES has the best fake fs_score
    m.scorer = FakeScorer(fail=True)
    fb = gen_rank.score_order([], both, group(), m)
    ref = gen_rank.order_from_scores([], both, TopN().predict(both))
    assert fb == ref
    plain = FakeLTR()
    assert gen_rank.score_order([], both, group(), plain) == gen_rank.order_from_scores([], both, plain.predict(both))


def test_with_prior_coconut_first_keeps_the_order_inside_each_group(tmp_path):
    import json
    import types

    import numpy as np
    import pandas as pd

    from casmi.gen_rank import _with_prior, read_prior_config
    df = pd.DataFrame({'in_coconut': [0.0, 1.0, np.nan, 1.0, 0.0]})
    scores = np.array([5.0, 1.0, 4.0, 2.0, 3.0])
    off = types.SimpleNamespace(prior=None)
    assert _with_prior(df, scores, off) is scores
    on = types.SimpleNamespace(prior={'coconut_first': True})
    out = _with_prior(df, scores, on)
    assert np.argsort(-out).tolist() == [3, 1, 0, 2, 4]      # members (3, 1) first, then the rest in ranker order
    assert read_prior_config(tmp_path) is None
    (tmp_path / 'prior.json').write_text(json.dumps({'coconut_first': True}))
    assert read_prior_config(tmp_path) == {'coconut_first': True}


def test_with_prior_generated_rows_can_stay_with_the_members():
    import types

    import numpy as np
    import pandas as pd

    from casmi.gen_rank import _with_prior
    df = pd.DataFrame({'in_coconut': [0.0, 1.0, np.nan, 0.0], 'is_generated': [0, 0, 1, 0]})
    scores = np.array([5.0, 1.0, 4.0, 3.0])
    plain = _with_prior(df, scores, types.SimpleNamespace(prior={'coconut_first': True}))
    assert np.argsort(-plain).tolist() == [1, 0, 2, 3]
    both = _with_prior(df, scores, types.SimpleNamespace(prior={'coconut_first': True, 'generated_with_members': True}))
    assert np.argsort(-both).tolist() == [2, 1, 0, 3]        # generated row 2 and member 1 first, by ranker score


def test_with_prior_generated_boost_is_a_z_fusion():
    import types

    import numpy as np
    import pandas as pd

    from casmi.gen_rank import _with_prior
    df = pd.DataFrame({'in_coconut': [1.0, 0.0, np.nan, np.nan], 'is_generated': [0, 0, 1, 1]})
    scores = np.array([4.0, 3.0, 2.9, 1.0])
    small = _with_prior(df, scores, types.SimpleNamespace(prior={'generated_boost': 0.01}))
    assert np.argsort(-small).tolist() == [0, 1, 2, 3]            # a tiny boost keeps the ranker order
    big = _with_prior(df, scores, types.SimpleNamespace(prior={'generated_boost': 0.5}))
    assert np.argsort(-big).tolist()[0] in (0, 2) and np.argsort(-big).tolist().index(2) < 2   # row 2 overtakes row 1
    flat = pd.DataFrame({'in_coconut': [0.0, 0.0], 'is_generated': [0, 0]})
    s2 = np.array([2.0, 1.0])
    assert _with_prior(flat, s2, types.SimpleNamespace(prior={'generated_boost': 0.5})) is s2   # nothing generated


def test_gated_first_default_keeps_the_library_prefix():
    import types

    from casmi.gen_rank import _gated_first
    df = pd.DataFrame({'smiles': ['CCO', 'CCN'], 'rule_rank': [0.0, 1.0], 'lib_cos': [0.0, 0.9]})
    for prior in (None, {}, {'prefix': 'always'}, {'coconut_first': True}):
        assert _gated_first(['CCN'], df, [2.0, 1.0], types.SimpleNamespace(prior=prior)) == ['CCN']


def test_gated_first_agree_keeps_the_prefix_only_when_the_ranker_top1_is_in_it():
    import types

    from casmi.gen_rank import _gated_first
    df = pd.DataFrame({'smiles': ['CCO', 'CCN'], 'rule_rank': [0.0, 1.0], 'lib_cos': [0.0, 0.9]})
    m = types.SimpleNamespace(prior={'prefix': 'agree'})
    assert _gated_first(['CCN'], df, [2.0, 1.0], m) == []          # ranker prefers CCO: the hit is not trusted
    assert _gated_first(['CCN'], df, [1.0, 2.0], m) == ['CCN']     # ranker agrees with the library hit
    assert _gated_first(['OCC'], df, [2.0, 1.0], m) == ['OCC']     # same identity, other spelling
    assert _gated_first([], df, [2.0, 1.0], m) == []
    assert _gated_first(['CCN'], df.iloc[0:0], [], m) == ['CCN']   # nothing scored: prefix untouched


def test_gated_first_none_and_threshold():
    import types

    from casmi.gen_rank import _gated_first
    df = pd.DataFrame({'smiles': ['CCO', 'CCN', 'CCC'], 'rule_rank': [0.0, 1.0, 2.0], 'lib_cos': [0.0, 0.92, 0.84]})
    assert _gated_first(['CCN', 'CCC'], df, [3.0, 2.0, 1.0], types.SimpleNamespace(prior={'prefix': 'none'})) == []
    assert _gated_first(['CCN', 'CCC'], df, [3.0, 2.0, 1.0], types.SimpleNamespace(prior={'prefix': 0.9})) == ['CCN']
    assert _gated_first(['CCN', 'CCS'], df, [3.0, 2.0, 1.0], types.SimpleNamespace(prior={'prefix': 0.9})) == ['CCN', 'CCS']
