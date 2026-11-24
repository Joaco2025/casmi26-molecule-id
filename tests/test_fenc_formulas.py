"""Cheap filters of the formula-conditioned encoder (scripts/fenc_formulas.py): pure helpers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import fenc_formulas as F  # noqa: E402
from casmi.fencoder_data import Annotator, parse_formula  # noqa: E402

CAFF_FRAGS = [56.0495, 69.0447, 83.0604, 110.0713, 138.0662]


def _group(adduct='[M+H]+'):
    return pd.DataFrame({'ms2_mzs': [np.array(CAFF_FRAGS + [195.0877])],
                         'ms2_normalized_intensities': [np.array([0.3, 0.5, 0.4, 0.7, 1.0, 0.9])],
                         'precursor_mz': [195.0877], 'adduct': [adduct]})


def test_spectra_of_drops_the_precursor_region_and_unknown_adducts():
    (mz, w, adduct), = F.spectra_of(_group())
    assert mz.tolist() == pytest.approx(CAFF_FRAGS, abs=1e-4) and len(w) == 5 and adduct == '[M+H]+'
    assert F.spectra_of(_group('[2M+H]+')) == []


def test_formula_stats_truth_formula_explains_more_than_a_wrong_one():
    spectra = F.spectra_of(_group())
    ann, tight = Annotator(), Annotator(**F.TIGHT)
    right = F.formula_stats(spectra, parse_formula('C8H10N4O2'), ann, tight)
    wrong = F.formula_stats(spectra, parse_formula('C10H10O4'), ann, tight)
    assert len(right) == len(F.STAT_COLS) and right == pytest.approx(np.ones(6))
    assert wrong[F.STAT_COLS.index('expl_int_t')] < 0.6
    assert F.formula_stats(spectra, parse_formula('C6H6'), ann, tight) is not None
    assert F.formula_stats(F.spectra_of(_group('[M-H2O+H]+')), parse_formula('C6H6'), ann, tight) is None   # no O to lose


def test_window_keys_canonical_and_from_smiles_when_the_pool_formula_is_missing():
    frame = pd.DataFrame({'formula': ['C8H10N4O2', 'O2N4H10C8', '', 'C6H6Fe'],
                          'smiles': ['x', 'x', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C', 'x']})
    assert F.window_keys(frame).tolist() == ['C8H10N4O2', 'C8H10N4O2', 'C8H10N4O2', '']


def test_signal_table_compares_the_truth_formula_with_the_others():
    forms = pd.DataFrame({
        'seed': 0, 'molecule_id': ['a'] * 3 + ['b'] * 2 + ['c'],
        'formula': ['T', 'X', 'Y', 'T', 'X', 'X'], 'n_window': [10, 30, 60, 5, 5, 7],
        'is_truth': [True, False, False, True, False, False],
        'e': [0.9, 0.5, 0.9, 0.2, 0.8, 0.3]})
    mols = pd.DataFrame({'seed': 0, 'molecule_id': ['a', 'b', 'c'], 'cls': ['c2p', 'c2p', 'c2p']})
    r = F.signal_table(forms, mols, 'e')['c2p']
    assert r['n'] == 2                                         # molecule c has no truth formula in the window
    assert r['truth'] == pytest.approx(0.55) and r['others'] == pytest.approx((0.7 + 0.8) / 2)
    assert r['p_truth_gt_other'] == pytest.approx((0.75 + 0.0) / 2)       # a: one win, one tie; b: loses
    assert r['truth_is_max'] == pytest.approx(0.5)
    assert r['other_rows_ge_truth'] == pytest.approx((60 / 90 + 1.0) / 2)
