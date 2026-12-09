import numpy as np
import pandas as pd

from casmi.library import SpectralLibrary
from casmi.overlay_stage import apply_overlay, choose_slot, insert_at

CAF = 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C'          # caffeine, C8H10N4O2
THEO = 'CN1C(=O)N(C)c2[nH]cnc2C1=O'             # theophylline-like stand-in (other identity)
ETH = 'CCO'
ISO = 'Cn1cnc2c1n(C)c(=O)n(C)c2=O'          # isocaffeine: same formula and mass as caffeine
MZS = [69.0447, 83.0604, 110.0713, 123.0433, 138.0662, 163.0614, 181.0720]
INT = [0.3, 0.4, 0.5, 0.35, 1.0, 0.3, 0.2]


def test_choose_slot():
    cfg = {'tau': 0.80, 'band_lo': 0.72, 'min_matched': 4, 'own_max': 0.90}
    assert choose_slot(0.85, 5, 0.5, cfg) == 1
    assert choose_slot(0.75, 5, 0.5, cfg) == 2
    assert choose_slot(0.70, 5, 0.5, cfg) is None
    assert choose_slot(0.95, 3, 0.5, cfg) is None
    assert choose_slot(0.95, 6, 0.92, cfg) is None
    assert choose_slot(float('nan'), 6, 0.0, cfg) is None


def test_insert_at_moves_existing_identity_and_truncates():
    assert insert_at([THEO, ETH, CAF], CAF, 1) == [CAF, THEO, ETH]          # moved, not duplicated
    assert insert_at([THEO, ETH], CAF, 2) == [THEO, CAF, ETH]
    assert insert_at([THEO] * 1 + [ETH], CAF, 1, max_n=2) == [CAF, THEO]
    assert insert_at([THEO], 'not a smiles', 1) == [THEO]


def _lib(smiles):
    df = pd.DataFrame({'ms2_mzs': [np.array(MZS)], 'ms2_normalized_intensities': [np.array(INT)],
                       'precursor_mz': [195.0877], 'adduct': ['[M+H]+'], 'ionization_mode': ['positive'],
                       'normalized_smiles': [smiles], 'molecular_formula': ['C8H10N4O2'], 'ingest_lib': ['x']})
    return SpectralLibrary.build([df], top_n=64, workers=1)


def _empty_lib():
    df = pd.DataFrame({'ms2_mzs': [np.array([50.0, 60.0, 70.0, 80.0])],
                       'ms2_normalized_intensities': [np.array([1.0, 1.0, 1.0, 1.0])], 'precursor_mz': [47.0],
                       'adduct': ['[M+H]+'], 'ionization_mode': ['positive'], 'normalized_smiles': [ETH],
                       'molecular_formula': ['C2H6O'], 'ingest_lib': ['x']})
    return SpectralLibrary.build([df], top_n=64, workers=1)


def test_apply_overlay_puts_external_hit_first():
    test = pd.DataFrame({'molecule_id': ['m1'], 'ms2_mzs': [np.array(MZS)],
                         'ms2_normalized_intensities': [np.array(INT)], 'precursor_mz': [195.0877],
                         'adduct': ['[M+H]+'], 'ionization_mode': ['positive']})
    sub = pd.DataFrame({'molecule_id': ['m1'], 'smiles': [f'{THEO};{ETH}']})
    new, st = apply_overlay(sub, test, _lib(CAF), _empty_lib())
    assert new['smiles'].iat[0].split(';') == [CAF, THEO, ETH]
    assert st['rank1'] == 1 and st['changed_top1'] == 1
    same, st2 = apply_overlay(sub, test, _lib(CAF), _lib(ISO))   # own library already matches: no overlay
    assert same['smiles'].iat[0] == sub['smiles'].iat[0] and st2['rank1'] == 0
