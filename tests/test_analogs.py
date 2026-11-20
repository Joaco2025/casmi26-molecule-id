import numpy as np
import pandas as pd
import pytest

from casmi.analogs import AnalogIndex, analog_score
from casmi.data import LIBRARY_COLUMNS, iter_spectra
from casmi.library import SpectralLibrary
from casmi.metric import identity
from casmi.fingerprints import morgan_packed
from conftest import CAFFEINE, GLUCOSE, THEOBROMINE, _row, tiny_train_frame

COLS = ['ik', 'smiles', 'mcos', 'matched']


def _all_rows(idx):
    return np.asarray(idx.rows_by_key[0])


def test_query_finds_structure_and_respects_exclusion(tiny_library, tiny_query_caffeine):
    idx = AnalogIndex.build(tiny_library, exclude_libs=(), workers=1)
    spectra = [(m, w, 195.087652) for m, w in tiny_query_caffeine]
    hits = idx.query(spectra, 'positive', tiny_library, min_matched=3)
    assert list(hits.columns) == COLS
    assert hits.ik.iat[0] == identity(CAFFEINE) and hits.mcos.iat[0] > 0.99
    assert hits.smiles.iat[0] == CAFFEINE
    hits = idx.query(spectra, 'positive', tiny_library, exclude_ik={identity(CAFFEINE)}, min_matched=3)
    assert identity(CAFFEINE) not in set(hits.ik)


def test_query_mode_filter(tiny_library, tiny_query_caffeine):
    idx = AnalogIndex.build(tiny_library, exclude_libs=(), workers=1)
    spectra = [(m, w, 195.087652) for m, w in tiny_query_caffeine]
    assert identity(CAFFEINE) not in set(idx.query(spectra, 'negative', tiny_library, min_matched=1, min_mcos=0.0).ik)


def test_query_finds_shifted_analog(tiny_library):
    # Theobromine-like query shifted by +CH2 (14.01565): only the modified cosine can match it.
    from casmi.spectra import clean_peaks
    shift = 14.01565
    mz = np.array([53.04, 68.05, 96.06, 124.05, 163.06]) + shift
    q = clean_peaks(mz, np.array([0.2, 0.4, 0.6, 1.0, 0.3]), 181.072002 + shift)
    idx = AnalogIndex.build(tiny_library, exclude_libs=(), workers=1)
    hits = idx.query([(q[0], q[1], 181.072002 + shift)], 'positive', tiny_library, min_matched=3)
    assert hits.ik.iat[0] == identity(THEOBROMINE) and hits.mcos.iat[0] > 0.99


def test_build_keys_and_consensus_vectors(tiny_library):
    idx = AnalogIndex.build(tiny_library, exclude_libs=(), workers=1)
    assert list(idx.keys.columns) == ['ik', 'smiles', 'mode']
    assert len(idx.keys) == 3 and idx.vec.shape == (3, 1800) and idx.vec.dtype == np.float16
    assert np.allclose(np.linalg.norm(idx.vec.astype(np.float32), axis=1), 1.0, atol=1e-2)
    rows, ptr = idx.rows_by_key
    assert ptr[0] == 0 and ptr[-1] == len(rows) == len(tiny_library.meta)
    ik = tiny_library.meta.ik.to_numpy()
    for k, key in enumerate(idx.keys.itertuples()):
        assert (ik[rows[ptr[k]:ptr[k + 1]]] == key.ik).all()


def test_build_skips_excluded_libs_and_unknown_adducts(tmp_path):
    frame = tiny_train_frame()
    odd = _row(CAFFEINE, 'C8H10N4O2', 'RYYVLZVUVIJVGH', '[M+X]+', 'positive', 230.0,
               [56.0495, 69.0447, 83.0604, 110.0713], [0.3, 0.5, 0.4, 1.0], 'gnps')
    frame = pd.concat([frame, pd.DataFrame([odd])], ignore_index=True)
    path = tmp_path / 'train.parquet'
    frame.to_parquet(path)
    lib = SpectralLibrary.build(iter_spectra(str(path), LIBRARY_COLUMNS), workers=1)
    idx = AnalogIndex.build(lib, workers=1)   # default excluye enveda-np-examples
    rows = _all_rows(idx)
    meta = lib.meta
    assert not (meta.ingest_lib.iloc[rows] == 'enveda-np-examples').any()
    assert not (meta.adduct.iloc[rows] == '[M+X]+').any()
    assert len(rows) == len(meta) - 2


def test_save_load_roundtrip(tmp_path, tiny_library, tiny_query_caffeine):
    idx = AnalogIndex.build(tiny_library, workers=1)
    idx.save(tmp_path / 'analogs')
    for name in ['vec.npy', 'keys.parquet', 'rows.npy', 'rows_ptr.npy']:
        assert (tmp_path / 'analogs' / name).exists()
    idx2 = AnalogIndex.load(tmp_path / 'analogs', mmap=True)
    assert np.array_equal(np.asarray(idx2.vec), idx.vec) and idx2.keys.equals(idx.keys)
    assert all(np.array_equal(a, b) for a, b in zip(idx2.rows_by_key, idx.rows_by_key))
    spectra = [(m, w, 195.087652) for m, w in tiny_query_caffeine]
    pd.testing.assert_frame_equal(idx2.query(spectra, 'positive', tiny_library, min_matched=3),
                                  idx.query(spectra, 'positive', tiny_library, min_matched=3))


def test_query_without_spectra_returns_empty_frame(tiny_library):
    idx = AnalogIndex.build(tiny_library, workers=1)
    for spectra in ([], [(np.empty(0, np.float32), np.empty(0, np.float32), 195.0)]):
        out = idx.query(spectra, 'positive', tiny_library)
        assert out.empty and list(out.columns) == COLS
    assert list(idx.query([(np.array([300.0]), np.array([1.0]), 400.0)], 'positive', tiny_library).columns) == COLS


def test_build_parallel_chunks_match_serial(tiny_library, monkeypatch):
    import casmi.analogs as analogs
    serial = AnalogIndex.build(tiny_library, exclude_libs=(), workers=1)
    monkeypatch.setattr(analogs, 'ROW_BLOCK', 1)
    parallel = AnalogIndex.build(tiny_library, exclude_libs=(), workers=2)
    assert np.array_equal(parallel.vec, serial.vec) and parallel.keys.equals(serial.keys)


def _queries():
    from casmi.spectra import clean_peaks
    from conftest import CAFF_FRAGS, CAFF_INTS
    caff = clean_peaks(np.array(CAFF_FRAGS), np.array(CAFF_INTS), 195.087652)
    theo = clean_peaks(np.array([53.04, 68.05, 96.06, 124.05, 163.06]) + 14.01565,
                       np.array([0.2, 0.4, 0.6, 1.0, 0.3]), 195.087652)
    glc = clean_peaks(np.array([59.013, 71.013, 89.024, 101.024]), np.array([0.5, 0.6, 1.0, 0.4]), 179.056112)
    return [([(caff[0], caff[1], 195.087652)], 'positive'),
            ([(caff[0], caff[1], 195.087652), (theo[0], theo[1], 195.087652)], 'positive'),
            ([(glc[0], glc[1], 179.056112)], 'negative')]


def test_pruning_does_not_change_results(tiny_library):
    idx = AnalogIndex.build(tiny_library, exclude_libs=(), workers=1)
    for spectra, mode in _queries():
        for mm, mc in [(1, 0.0), (3, 0.0), (3, 0.5), (4, 0.5)]:
            ref = idx.query(spectra, mode, tiny_library, min_matched=mm, min_mcos=mc, prune=False)
            got = idx.query(spectra, mode, tiny_library, min_matched=mm, min_mcos=mc)
            pd.testing.assert_frame_equal(got, ref)
            assert not ref.empty or mc > 0


def test_row_cap_only_lowers_scores(tiny_library):
    idx = AnalogIndex.build(tiny_library, exclude_libs=(), workers=1)
    spectra, mode = _queries()[1]
    ref = idx.query(spectra, mode, tiny_library, min_matched=1, min_mcos=0.0, prune=False).set_index('ik')
    capped = idx.query(spectra, mode, tiny_library, min_matched=1, min_mcos=0.0, max_rows_per_key=1)
    assert len(capped) and all(r.mcos <= ref.mcos[r.ik] + 1e-12 for r in capped.itertuples())


def test_query_rejects_other_library(tiny_library, tmp_path):
    idx = AnalogIndex.build(tiny_library, workers=1)
    frame = pd.concat([tiny_train_frame(), tiny_train_frame().iloc[[2]]], ignore_index=True)
    path = tmp_path / 'other.parquet'
    frame.to_parquet(path)
    other = SpectralLibrary.build(iter_spectra(str(path), LIBRARY_COLUMNS), workers=1)
    spectra, mode = _queries()[0]
    with pytest.raises(ValueError):
        idx.query(spectra, mode, other)
    idx.save(tmp_path / 'idx')
    with pytest.raises(ValueError):
        AnalogIndex.load(tmp_path / 'idx').query(spectra, mode, other)


def test_query_exclude_ik_array_and_peak_validation(tiny_library):
    idx = AnalogIndex.build(tiny_library, exclude_libs=(), workers=1)
    spectra, mode = _queries()[0]
    hits = idx.query(spectra, mode, tiny_library, exclude_ik=np.array([identity(CAFFEINE)]), min_matched=3)
    assert identity(CAFFEINE) not in set(hits.ik)
    m, w, p = spectra[0]
    rev = idx.query([(m[::-1], w[::-1], p)], mode, tiny_library, min_matched=3)
    pd.testing.assert_frame_equal(rev, idx.query(spectra, mode, tiny_library, min_matched=3))
    with pytest.raises(ValueError):
        idx.query([(m, w[:-1], p)], mode, tiny_library)


def test_analog_score_weights_by_mcos():
    fp = morgan_packed([CAFFEINE, THEOBROMINE, GLUCOSE])
    s = analog_score(fp, fp[[1]], np.array([0.9]))
    assert s.dtype == np.float32
    assert s[1] == pytest.approx(1.0) and s[0] > s[2]


def test_analog_score_without_neighbours_is_zero():
    s = analog_score(morgan_packed([CAFFEINE]), np.zeros((0, 32), np.uint64), np.zeros(0))
    assert s.shape == (1,) and not s.any()


def test_analog_score_is_mcos_squared_weighted_mean():
    fp = morgan_packed([CAFFEINE, THEOBROMINE, GLUCOSE])
    s = analog_score(fp[[0]], fp[[1, 2]], np.array([0.9, 0.6]))
    from casmi.fingerprints import tanimoto_matrix
    t = tanimoto_matrix(fp[[1, 2]], fp[[0]])[:, 0]
    assert s[0] == pytest.approx((0.81 * t[0] + 0.36 * t[1]) / (0.81 + 0.36), rel=1e-5)
