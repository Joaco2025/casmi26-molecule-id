import numpy as np
import pandas as pd
import pytest

from casmi.fingerprints import morgan_packed, tanimoto_one_to_many
from casmi.candidates import CandidateIndex, write_candidates
from casmi.metric import identity
from casmi.ranker import BASE_FEATURES, RankWeights, candidate_frame, rank_molecule
from conftest import CAFF_FRAGS, CAFF_INTS, CAFFEINE, ISOCAFFEINE, tiny_pool_frame


def _group(prec, mzs, ints, adduct='[M+H]+', mode='positive', n=2):
    return pd.DataFrame([dict(molecule_id='m_x', spectrum_id=f's{i}', ms2_mzs=np.array(mzs, float),
                              ms2_normalized_intensities=np.array(ints, float), adduct=adduct,
                              ionization_mode=mode, precursor_mz=prec) for i in range(n)])


@pytest.fixture
def tiny_index(tmp_path):
    path = tmp_path / 'pool.parquet'
    write_candidates(tiny_pool_frame(), path, row_group_size=2)
    return CandidateIndex(path)


@pytest.fixture
def tiny_index_with_bad_smiles(tmp_path):
    extra = pd.DataFrame({'smiles': ['C1CC(', CAFFEINE], 'ik14': ['BADBADBADBADBA', 'RYYVLZVUVIJVGX'],
                          'formula': ['C8H10N4O2'] * 2, 'mono_mass': [194.080376] * 2, 'n_sid': [10**6, 10**5],
                          'n_pmid': [10**6, 10**5], 'in_coconut': [False] * 2, 'in_train': [False] * 2})
    path = tmp_path / 'pool_bad.parquet'
    write_candidates(pd.concat([tiny_pool_frame(), extra], ignore_index=True), path, row_group_size=3)
    return CandidateIndex(path)


@pytest.fixture
def caffeine_group():
    return _group(195.087652, CAFF_FRAGS, CAFF_INTS)


@pytest.fixture
def weird_mass_group():
    return _group(1000.5, [100.0, 200.0, 300.0], [1.0, 0.5, 0.2])


@pytest.fixture
def empty_peaks_group():
    return _group(195.087652, [400.0, 500.0], [1.0, 0.5])


def test_library_hit_ranks_first(tiny_library, tiny_index, caffeine_group):
    out = rank_molecule(caffeine_group, tiny_library, tiny_index)
    assert identity(out[0]) == identity(CAFFEINE)


def test_isomer_follows_by_prior(tiny_library, tiny_index, caffeine_group):
    out = rank_molecule(caffeine_group, tiny_library, tiny_index)
    assert len(out) == 2 and identity(out[1]) == identity('Cn1cnc2c1n(C)c(=O)n(C)c2=O')


def test_never_empty_far_mass(tiny_library, tiny_index, weird_mass_group):
    out = rank_molecule(weird_mass_group, tiny_library, tiny_index)
    assert 1 <= len(out) <= 25 and all(out)


def test_unparseable_and_duplicates_dropped(tiny_library, tiny_index_with_bad_smiles, caffeine_group):
    out = rank_molecule(caffeine_group, tiny_library, tiny_index_with_bad_smiles)
    keys = [identity(s) for s in out]
    assert None not in keys and len(keys) == len(set(keys))


def test_all_spectra_empty_falls_back_to_prior(tiny_library, tiny_index, empty_peaks_group):
    out = rank_molecule(empty_peaks_group, tiny_library, tiny_index)
    assert identity(out[0]) == identity(CAFFEINE)


def test_unknown_adduct_uses_proton_fallback(tiny_library, tiny_index):
    out = rank_molecule(_group(195.087652, CAFF_FRAGS, CAFF_INTS, adduct='[M+X]+'), tiny_library, tiny_index)
    assert identity(out[0]) == identity(CAFFEINE)


def test_mixed_mode_molecule_searches_each_mode(tiny_library, tmp_path):
    pool = tiny_pool_frame()
    pool.loc[pool.ik14 == 'ISOMER_OF_CAFF', ['n_sid', 'n_pmid']] = [10**7, 10**7]
    path = tmp_path / 'pool_iso_popular.parquet'
    write_candidates(pool, path, row_group_size=2)
    pos = _group(195.087652, CAFF_FRAGS, CAFF_INTS, n=1)
    neg = _group(193.073100, [60.0, 70.0, 80.0], [1.0, 0.5, 0.2], adduct='[M-H]-', mode='negative', n=2)
    out = rank_molecule(pd.concat([pos, neg], ignore_index=True), tiny_library, CandidateIndex(path))
    assert identity(out[0]) == identity(CAFFEINE)


def test_ranking_ignores_in_train_flag(tiny_library, tiny_index, tmp_path, caffeine_group):
    # Every class-2/3 holdout truth is a train structure, so any use of in_train would leak the answer.
    flipped = tiny_pool_frame().assign(in_train=lambda d: ~d.in_train)
    path = tmp_path / 'pool_flipped.parquet'
    write_candidates(flipped, path, row_group_size=2)
    for group in (caffeine_group, _group(195.087652, [400.0], [1.0])):
        assert rank_molecule(group, tiny_library, tiny_index) == \
            rank_molecule(group, tiny_library, CandidateIndex(path))


def test_exclusions_respected(tiny_library, tiny_index, caffeine_group):
    caf = identity(CAFFEINE)
    rows = tiny_library.meta.row[tiny_library.meta.ik == caf].to_numpy()
    out = rank_molecule(caffeine_group, tiny_library, tiny_index, exclude_rows=rows,
                        exclude_ik14={'RYYVLZVUVIJVGH'}, exclude_ident={caf})
    assert caf not in {identity(s) for s in out} and len(out) >= 1


def _coconut_index(tmp_path, name, flags):
    pool = pd.DataFrame({
        'smiles': [CAFFEINE, ISOCAFFEINE], 'ik14': ['RYYVLZVUVIJVGH', 'ISOMER_OF_CAFF'],
        'formula': ['C8H10N4O2'] * 2, 'mono_mass': [194.080376] * 2, 'n_sid': [0, 0], 'n_pmid': [0, 0],
        'in_coconut': flags, 'in_train': [False, False]})
    path = tmp_path / f'{name}.parquet'
    write_candidates(pool, path, row_group_size=2)
    return CandidateIndex(path)


def test_default_weights_reproduce_phase1(tiny_library, tiny_index, caffeine_group):
    assert rank_molecule(caffeine_group, tiny_library, tiny_index) == \
        rank_molecule(caffeine_group, tiny_library, tiny_index, weights=RankWeights())


def test_coconut_weight_zero_ignores_flag(tiny_library, tmp_path, empty_peaks_group):
    a = _coconut_index(tmp_path, 'a', [True, False])
    b = _coconut_index(tmp_path, 'b', [False, True])
    zero = RankWeights(coconut=0.0)
    assert rank_molecule(empty_peaks_group, tiny_library, a, weights=zero) == \
        rank_molecule(empty_peaks_group, tiny_library, b, weights=zero)
    # sanity: with the default weight the flag does decide the order
    assert rank_molecule(empty_peaks_group, tiny_library, a) != rank_molecule(empty_peaks_group, tiny_library, b)


def test_weights_parse():
    w = RankWeights.parse('pop=1,coconut=0,lib=2,analog=3')
    assert w == RankWeights(pop=1.0, coconut=0.0, lib=2.0, analog=3.0)
    assert RankWeights.parse('coconut=0.5') == RankWeights(coconut=0.5)


@pytest.mark.parametrize('spec', ['in_train=1', 'foo=1', 'pop', 'pop=abc', 'pop=1,,lib=2'])
def test_weights_reject_bad_spec(spec):
    with pytest.raises(ValueError):
        RankWeights.parse(spec)


@pytest.fixture
def analog_setup(tmp_path):
    """Library with ONE theobromine spectrum = caffeine fragments - CH2 (no caffeine spectrum), so the
    caffeine query reaches it only through the modified cosine (mcos = 1.0, 5 peaks)."""
    from casmi.analogs import AnalogIndex
    from casmi.data import LIBRARY_COLUMNS, iter_spectra
    from casmi.library import SpectralLibrary
    from conftest import THEOBROMINE, _row
    ch2 = 14.01565
    train = pd.DataFrame([_row(THEOBROMINE, 'C7H8N4O2', 'YAPQBXQYLJRXSA', '[M+H]+', 'positive',
                               195.087652 - ch2, [m - ch2 for m in CAFF_FRAGS], CAFF_INTS, 'gnps')])
    path = tmp_path / 'analog_train.parquet'
    train.to_parquet(path)
    lib = SpectralLibrary.build(iter_spectra(str(path), LIBRARY_COLUMNS), workers=1)
    idx = AnalogIndex.build(lib, exclude_libs=(), workers=1)
    pool = tiny_pool_frame()
    pool.loc[pool.smiles == ISOCAFFEINE, ['n_sid', 'n_pmid']] = [10**6, 10**6]
    ppath = tmp_path / 'pool_analog.parquet'
    write_candidates(pool, ppath, row_group_size=2)
    return lib, idx, CandidateIndex(ppath)


def test_analog_weight_promotes_analog_of_neighbour(analog_setup, caffeine_group):
    lib, idx, cand = analog_setup
    base = RankWeights(pop=1.0, coconut=0.0, lib=2.0, analog=0.0)
    off = rank_molecule(caffeine_group, lib, cand, weights=base, analogs=idx)
    assert identity(off[0]) == identity(ISOCAFFEINE)
    on = rank_molecule(caffeine_group, lib, cand, weights=RankWeights(1.0, 0.0, 2.0, 100.0), analogs=idx)
    assert identity(on[0]) == identity(CAFFEINE)


def test_analog_exclusion_removes_neighbour(analog_setup, caffeine_group):
    lib, idx, cand = analog_setup
    w = RankWeights(1.0, 0.0, 2.0, 100.0)
    out = rank_molecule(caffeine_group, lib, cand, weights=w, analogs=idx,
                        exclude_lib_ik={identity('CN1C=NC2=C1C(=O)NC(=O)N2C')})
    assert identity(out[0]) == identity(ISOCAFFEINE)


def test_no_neighbours_leaves_order_unchanged(analog_setup, empty_peaks_group):
    lib, idx, cand = analog_setup
    a0 = rank_molecule(empty_peaks_group, lib, cand, weights=RankWeights(analog=0.0), analogs=idx)
    a5 = rank_molecule(empty_peaks_group, lib, cand, weights=RankWeights(analog=5.0), analogs=idx)
    assert a0 == a5 == rank_molecule(empty_peaks_group, lib, cand)


@pytest.mark.parametrize('spec', ['pop=nan', 'lib=inf', 'analog=-inf'])
def test_weights_reject_non_finite(spec):
    with pytest.raises(ValueError):
        RankWeights.parse(spec)


@pytest.mark.parametrize('exc', [ValueError('n_rows mismatch'), MemoryError('boom')])
def test_failing_analog_query_keeps_non_analog_ranking(analog_setup, caffeine_group, exc):
    lib, idx, cand = analog_setup

    class Broken:
        def query(self, *a, **k):
            raise exc

    w = RankWeights(1.0, 0.0, 2.0, 100.0)
    ref = rank_molecule(caffeine_group, lib, cand, weights=w, analogs=None)
    assert rank_molecule(caffeine_group, lib, cand, weights=w, analogs=Broken()) == ref


_ISO, _CAF, _GLU = 'Cn1cnc2c1n(C)c(=O)n(C)c2=O', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C', 'OCC1OC(O)C(O)C(O)C1O'
_BASELINE = {
    ('caff', 0.0): [_ISO, _CAF], ('caff', 3.0): [_ISO, _CAF],
    ('weird', 0.0): [_ISO, _GLU, _CAF, 'CN1C=NC2=C1C(=O)NC(=O)N2C', 'CCCCCCCCCCCCCCCCCCCCC(=O)O', 'C' * 40],
    ('weird', 3.0): [_ISO, _GLU, _CAF, 'CN1C=NC2=C1C(=O)NC(=O)N2C', 'CCCCCCCCCCCCCCCCCCCCC(=O)O', 'C' * 40],
    ('empty', 0.0): [_ISO, _CAF], ('empty', 3.0): [_ISO, _CAF],
}


def test_rank_molecule_unchanged_by_refactor(analog_setup, caffeine_group, weird_mass_group, empty_peaks_group):
    lib, idx, cand = analog_setup
    groups = {'caff': caffeine_group, 'weird': weird_mass_group, 'empty': empty_peaks_group}
    for (name, analog), expected in _BASELINE.items():
        w = RankWeights(1.0, 0.0, 2.0, analog)
        assert rank_molecule(groups[name], lib, cand, weights=w, analogs=idx) == expected, (name, analog)


def test_candidate_frame_columns_and_order(analog_setup, caffeine_group):
    lib, idx, cand = analog_setup
    first, frame = candidate_frame(caffeine_group, lib, cand, weights=RankWeights(1.0, 0.0, 2.0, 3.0), analogs=idx)
    assert set(BASE_FEATURES) <= set(frame.columns) and {'smiles', 'ik14', 'formula', 'fp_row'} <= set(frame.columns)
    assert (np.diff(frame['rule_score'].to_numpy()) <= 0).all()
    assert (frame['rule_rank'].to_numpy() == np.arange(len(frame))).all()
    assert frame.attrs['fps'].shape == (len(frame), 32) and frame.attrs['fps'].dtype == np.uint64
    assert frame['nb_n'].iat[0] >= 1 and frame['mass_err_ppm'].notna().all()


def test_candidate_frame_has_no_in_train(tiny_library, tiny_index, tmp_path, caffeine_group):
    _, frame = candidate_frame(caffeine_group, tiny_library, tiny_index)
    assert 'in_train' not in frame.columns
    flipped = tiny_pool_frame().assign(in_train=lambda d: ~d.in_train)
    path = tmp_path / 'pool_flipped2.parquet'
    write_candidates(flipped, path, row_group_size=2)
    _, frame2 = candidate_frame(caffeine_group, tiny_library, CandidateIndex(path))
    pd.testing.assert_frame_equal(frame[BASE_FEATURES], frame2[BASE_FEATURES])


def test_candidate_frame_without_neighbours_or_hits(analog_setup, empty_peaks_group):
    lib, idx, cand = analog_setup
    first, frame = candidate_frame(empty_peaks_group, lib, cand, weights=RankWeights(1.0, 0.0, 2.0, 3.0), analogs=idx)
    assert first == [] and len(frame) >= 1
    assert (frame['nb_n'] == 0).all() and (frame['lib_cos'] == 0).all()
    assert (frame[['nb_mcos_max', 'nb_mcos_mean', 'nb_tani_max', 'nb_tani_top1']] == 0).all().all()


def test_only_lib_rows_marked(tiny_library, tmp_path, caffeine_group):
    pool = tiny_pool_frame()
    pool = pool[pool.ik14 != 'RYYVLZVUVIJVGH']   # caffeine is a library hit but absent from the pool
    path = tmp_path / 'pool_nocaf.parquet'
    write_candidates(pool, path, row_group_size=2)
    _, frame = candidate_frame(caffeine_group, tiny_library, CandidateIndex(path))
    row = frame[frame['smiles'].map(identity) == identity(CAFFEINE)]
    assert len(row) == 1 and row['in_pool'].iat[0] == 0 and np.isnan(row['mass_err_ppm'].iat[0])
    assert row['lib_cos'].iat[0] > 0.8 and (frame.loc[frame.smiles != row['smiles'].iat[0], 'in_pool'] == 1).all()


def test_candidate_frame_nb_tanimoto_matches_hand_value(analog_setup, caffeine_group):
    from conftest import THEOBROMINE
    lib, idx, cand = analog_setup
    _, frame = candidate_frame(caffeine_group, lib, cand, weights=RankWeights(1.0, 0.0, 2.0, 3.0), analogs=idx)
    assert frame['nb_n'].iat[0] == 1   # single neighbour: theobromine
    expected = tanimoto_one_to_many(morgan_packed([THEOBROMINE])[0], frame.attrs['fps'])
    np.testing.assert_allclose(frame['nb_tani_max'], expected, rtol=1e-6)
    np.testing.assert_allclose(frame['nb_tani_top1'], expected, rtol=1e-6)
    assert (expected > 0).any()


class _StubLTR:
    """Stands in for LTRModel: scores by truth identity, records the frame it was given."""
    def __init__(self, scores, k=3, exc=None):
        self.scores, self.k, self.exc, self.seen = scores, k, exc, None
        self.features = ['pop', 'pop_rel']

    def predict(self, frame):
        self.seen = frame
        if self.exc:
            raise self.exc
        return np.array([self.scores.get(identity(s), 0.0) for s in frame['smiles']])


@pytest.fixture
def isomer_pool_index(tmp_path):
    from conftest import THEOBROMINE
    pool = tiny_pool_frame()
    pool.loc[pool.smiles == THEOBROMINE, 'mono_mass'] = 194.080376   # theobromine now competes at caffeine's mass
    path = tmp_path / 'pool_iso.parquet'
    write_candidates(pool, path, row_group_size=2)
    return CandidateIndex(path)


def test_ltr_reorders_tail_but_not_first(tiny_library, isomer_pool_index, caffeine_group):
    from conftest import THEOBROMINE
    rule = rank_molecule(caffeine_group, tiny_library, isomer_pool_index)
    assert [identity(s) for s in rule] == [identity(s) for s in (CAFFEINE, THEOBROMINE, ISOCAFFEINE)]
    stub = _StubLTR({identity(ISOCAFFEINE): 5.0, identity(CAFFEINE): -9.0})
    out = rank_molecule(caffeine_group, tiny_library, isomer_pool_index, ltr=stub)
    assert [identity(s) for s in out] == [identity(s) for s in (CAFFEINE, ISOCAFFEINE, THEOBROMINE)]
    assert 'pop_rel' in stub.seen.columns and len(stub.seen) == 3   # relative features reach the model


def test_ltr_only_reranks_first_k_rows(tiny_library, isomer_pool_index, caffeine_group):
    from conftest import THEOBROMINE
    stub = _StubLTR({identity(ISOCAFFEINE): 5.0}, k=2)   # isocaffeine is row 3: outside the window
    out = rank_molecule(caffeine_group, tiny_library, isomer_pool_index, ltr=stub)
    assert [identity(s) for s in out] == [identity(s) for s in (CAFFEINE, THEOBROMINE, ISOCAFFEINE)]
    assert len(stub.seen) == 2


def test_ltr_failure_falls_back_to_rule(tiny_library, isomer_pool_index, caffeine_group, caplog):
    rule = rank_molecule(caffeine_group, tiny_library, isomer_pool_index)
    with caplog.at_level('WARNING'):
        out = rank_molecule(caffeine_group, tiny_library, isomer_pool_index,
                            ltr=_StubLTR({}, exc=RuntimeError('boom')))
    assert out == rule and 'boom' in caplog.text


def test_ltr_failure_latches_per_process(tiny_library, isomer_pool_index, caffeine_group, caplog):
    rule = rank_molecule(caffeine_group, tiny_library, isomer_pool_index)
    calls = []

    class Failing(_StubLTR):
        def predict(self, frame):
            calls.append(1)
            raise RuntimeError('no booster')

    stub = Failing({})
    with caplog.at_level('WARNING'):
        a = rank_molecule(caffeine_group, tiny_library, isomer_pool_index, ltr=stub)
        b = rank_molecule(caffeine_group, tiny_library, isomer_pool_index, ltr=stub)
    assert a == b == rule and len(calls) == 1
    assert caplog.text.count('LTR rerank failed') == 1


class _EncStub(_StubLTR):
    def __init__(self, features, k=3):
        super().__init__({}, k=k)
        self.features = features


def test_rank_molecule_enc_probs_used_only_when_model_requests(tiny_library, isomer_pool_index, caffeine_group):
    from casmi.fingerprints import morgan_packed
    from casmi.ltr import unpack_bits
    probs = unpack_bits(morgan_packed([CAFFEINE]))[0].astype(np.float32)
    plain = _EncStub(['pop', 'pop_rel'])
    rank_molecule(caffeine_group, tiny_library, isomer_pool_index, ltr=plain, enc_probs=probs)
    assert 'enc_cos' not in plain.seen.columns   # not requested: not computed
    enc = _EncStub(['pop', 'enc_cos', 'enc_tani', 'enc_cos_rel', 'enc_tani_rel'])
    rank_molecule(caffeine_group, tiny_library, isomer_pool_index, ltr=enc, enc_probs=probs)
    seen = enc.seen.set_index(enc.seen['smiles'].map(identity))
    assert seen.loc[identity(CAFFEINE), 'enc_cos'] == pytest.approx(1.0)
    assert seen['enc_cos'].max() == pytest.approx(1.0) and (seen['enc_cos_rel'] <= 1e-12).all()
    assert seen['enc_cos_rel'].max() == pytest.approx(0.0)
    assert (seen['enc_cos'].drop(identity(CAFFEINE)) < 1.0).all()


def test_rank_molecule_enc_probs_none_gives_zeros_for_enc_model(tiny_library, isomer_pool_index, caffeine_group):
    enc = _EncStub(['pop', 'enc_cos', 'enc_tani', 'enc_cos_rel', 'enc_tani_rel'])
    out = rank_molecule(caffeine_group, tiny_library, isomer_pool_index, ltr=enc, enc_probs=None)
    assert len(out) == 3
    assert (enc.seen[['enc_cos', 'enc_tani', 'enc_cos_rel', 'enc_tani_rel']] == 0).all().all()


def test_rank_molecule_bad_enc_probs_falls_back_to_rule(tiny_library, isomer_pool_index, caffeine_group):
    rule = rank_molecule(caffeine_group, tiny_library, isomer_pool_index)
    enc = _EncStub(['enc_cos'])
    assert rank_molecule(caffeine_group, tiny_library, isomer_pool_index, ltr=enc, enc_probs=np.zeros(5)) == rule


def test_ltr_empty_frame_uses_rule_without_latching():
    from casmi.ranker import ltr_order
    calls = []

    class EmptyRaises(_StubLTR):
        def predict(self, frame):
            calls.append(len(frame))
            if not len(frame):
                raise ValueError('empty input')   # a real booster may reject 0 rows
            return np.zeros(len(frame))

    stub = EmptyRaises({})
    empty = pd.DataFrame({'smiles': [], 'rule_rank': [], 'pop': [], 'fp_row': []})
    assert ltr_order(['CCO'], empty, stub) == ['CCO']
    assert getattr(stub, '_disabled_pid', None) is None and calls == []   # no latch for a molecule without rows
    frame = pd.DataFrame({'smiles': ['CCC', 'CCCC'], 'rule_rank': [0., 1.], 'pop': [1., 0.], 'fp_row': [0, 1]})
    ltr_order([], frame, stub)
    assert calls == [2]   # the model is still used for the next molecule
