import numpy as np
import pandas as pd
import pytest

CAFFEINE = 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C'
THEOBROMINE = 'CN1C=NC2=C1C(=O)NC(=O)N2C'
GLUCOSE = 'OCC1OC(O)C(O)C(O)C1O'
CAFF_FRAGS = [56.0495, 69.0447, 83.0604, 110.0713, 138.0662]
CAFF_INTS = [0.3, 0.5, 0.4, 0.7, 1.0]
ELECTRON = 0.00054858
TINY_ENVEDA_RAW_PRECURSOR = 195.087652 + ELECTRON


def _row(smiles, formula, ik14, adduct, mode, prec, mzs, ints, lib):
    return dict(ms2_mzs=np.array(mzs, float), ms2_normalized_intensities=np.array(ints, float),
                base_peak_intensity=1e5, adduct=adduct, ionization_mode=mode, instrument_type='timsTOF',
                precursor_mz=prec, collision_energy_ev=[20.0], collision_energy_orig='20',
                collision_energy_orig_units='eV', normalized_smiles=smiles, inchikey=ik14 + '-UHFFFAOYSA-N',
                inchikey14=ik14, molecular_formula=formula, ingest_lib=lib, adduct_orig=adduct,
                precursor_error_ppm=0.0, num_peaks=len(mzs))


def tiny_train_frame():
    e = ELECTRON
    rows = [
        _row(CAFFEINE, 'C8H10N4O2', 'RYYVLZVUVIJVGH', '[M+H]+', 'positive', TINY_ENVEDA_RAW_PRECURSOR,
             [m + e for m in CAFF_FRAGS], CAFF_INTS, 'enveda-180'),
        _row(CAFFEINE, 'C8H10N4O2', 'RYYVLZVUVIJVGH', '[M+H]+', 'positive', 195.087652,
             CAFF_FRAGS, [0.35, 0.45, 0.4, 0.75, 1.0], 'gnps'),
        _row(THEOBROMINE, 'C7H8N4O2', 'YAPQBXQYLJRXSA', '[M+H]+', 'positive', 181.072002,
             [53.04, 68.05, 96.06, 124.05, 163.06], [0.2, 0.4, 0.6, 1.0, 0.3], 'gnps'),
        _row(THEOBROMINE, 'C7H8N4O2', 'YAPQBXQYLJRXSA', '[M+H]+', 'positive', 181.072002,
             [53.04, 68.05, 96.06, 124.05], [0.25, 0.4, 0.5, 1.0], 'massbank'),
        _row(GLUCOSE, 'C6H12O6', 'WQZGKKKJIJFFOK', '[M-H]-', 'negative', 179.056112,
             [59.013, 71.013, 89.024, 101.024, 119.035], [0.6, 0.5, 1.0, 0.7, 0.3], 'gnps'),
        _row(GLUCOSE, 'C6H12O6', 'WQZGKKKJIJFFOK', '[M-H]-', 'negative', 179.056112,
             [59.013, 71.013, 89.024, 101.024], [0.5, 0.6, 1.0, 0.4], 'enveda-np-examples'),
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def tiny_train(tmp_path):
    path = tmp_path / 'train.parquet'
    tiny_train_frame().to_parquet(path)
    return str(path)


@pytest.fixture
def tiny_library(tiny_train):
    from casmi.data import LIBRARY_COLUMNS, iter_spectra
    from casmi.library import SpectralLibrary
    return SpectralLibrary.build(iter_spectra(tiny_train, LIBRARY_COLUMNS), workers=1)


@pytest.fixture
def tiny_query_caffeine():
    from casmi.spectra import clean_peaks
    return [clean_peaks(np.array(CAFF_FRAGS), np.array(CAFF_INTS), 195.087652)]


ISOCAFFEINE = 'Cn1cnc2c1n(C)c(=O)n(C)c2=O'


def tiny_pool_frame():
    return pd.DataFrame({
        'smiles': [CAFFEINE, ISOCAFFEINE, THEOBROMINE, GLUCOSE, 'CCCCCCCCCCCCCCCCCCCCC(=O)O', 'C' * 40],
        'ik14': ['RYYVLZVUVIJVGH', 'ISOMER_OF_CAFF', 'YAPQBXQYLJRXSA', 'WQZGKKKJIJFFOK', 'FAKEC21ACID000', 'FAKEC40000000'],
        'formula': ['C8H10N4O2', 'C8H10N4O2', 'C7H8N4O2', 'C6H12O6', 'C21H42O2', 'C40H82'],
        'mono_mass': [194.080376, 194.080376, 180.064726, 180.063388, 326.318481, 562.641702],
        'n_sid': [500, 3, 300, 900, 10, 1],
        'n_pmid': [2000, 0, 400, 5000, 2, 0],
        'in_coconut': [True, False, True, True, False, False],
        'in_train': [True, False, True, True, False, False],
    })
