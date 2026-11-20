import pandas as pd
import pytest

from casmi.data import iter_spectra
from casmi.library import SpectralLibrary
from casmi.metric import identity
from conftest import CAFFEINE, TINY_ENVEDA_RAW_PRECURSOR


def test_enveda_offset_applied(tiny_train):
    df = pd.concat(iter_spectra(tiny_train, ['ingest_lib', 'ionization_mode', 'precursor_mz', 'ms2_mzs']))
    row = df[df.ingest_lib == 'enveda-180'].iloc[0]
    assert row.precursor_mz == pytest.approx(TINY_ENVEDA_RAW_PRECURSOR - 0.00054858)
    assert row.ms2_mzs[-1] == pytest.approx(138.0662, abs=1e-7)


def test_offset_not_applied_to_other_libs(tiny_train):
    df = pd.concat(iter_spectra(tiny_train, ['ingest_lib', 'ionization_mode', 'precursor_mz']))
    assert df[df.ingest_lib == 'gnps'].precursor_mz.iloc[0] == pytest.approx(195.087652)


def test_library_finds_itself(tiny_library, tiny_query_caffeine):
    hits = tiny_library.query(tiny_query_caffeine, mass=194.080376, mode='positive')
    assert hits.iloc[0].ik == identity(CAFFEINE) and hits.iloc[0].lib_cos > 0.99


def test_library_mass_window_and_exclusion(tiny_library, tiny_query_caffeine):
    assert tiny_library.query(tiny_query_caffeine, mass=180.063388, mode='positive').empty
    rows = tiny_library.meta.row[tiny_library.meta.ik == identity(CAFFEINE)].to_numpy()
    assert tiny_library.query(tiny_query_caffeine, 194.080376, 'positive', exclude_rows=rows).empty


def test_library_mode_filter(tiny_library, tiny_query_caffeine):
    assert tiny_library.query(tiny_query_caffeine, 194.080376, 'negative').empty


def test_meta_src_points_back_to_train_rows(tiny_library, tiny_train):
    train = pd.read_parquet(tiny_train)
    for r in tiny_library.meta.itertuples():
        assert train.normalized_smiles.iat[r.src] == r.smiles and train.ingest_lib.iat[r.src] == r.ingest_lib


def test_library_save_load_roundtrip(tiny_library, tmp_path):
    tiny_library.save(tmp_path)
    lib2 = SpectralLibrary.load(tmp_path)
    assert (lib2.mz == tiny_library.mz).all() and lib2.meta.equals(tiny_library.meta)
