import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from mist_pairs import (ELEMENTS, ION_MASS, assign_subformulae, featurize, formula_vec, merge_peaks,  # noqa: E402
                        mist_ion, mol_formula, morgan4096, pair_strata, perm_intensities, swap_partner,
                        vec_formula, fp_scores, verdict)

H = 1.00782503223
E = 0.00054858


def _mass(formula):
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    return float(formula_vec(formula) @ np.array([pt.GetMostCommonIsotopeMass(e) for e in ELEMENTS]))


def test_formula_roundtrip_and_order():
    v = formula_vec('C3H8O2')
    assert v[ELEMENTS.index('C')] == 3 and v[ELEMENTS.index('H')] == 8 and v[ELEMENTS.index('O')] == 2
    assert vec_formula(v) == 'C3H8O2'
    assert ELEMENTS[:4] == ['C', 'H', 'As', 'B'] and len(ELEMENTS) == 18


def test_mol_formula_neutral_and_unsupported():
    assert mol_formula('CCO') == 'C2H6O'
    assert mol_formula('CN1C=NC2=C1C(=O)N(C)C(=O)N2C') == 'C8H10N4O2'
    assert mol_formula('C[N+](C)(C)C') is None      # charged: no neutral precursor formula
    assert mol_formula('[Sn]') is None              # element outside the MIST vocabulary
    assert mol_formula('not a smiles') is None


def test_mist_ion_mapping():
    assert mist_ion('[M+H]+') == '[M+H]+'
    assert mist_ion('[M+NH4]+') == '[M+H3N+H]+'
    assert mist_ion('[M-2H2O+H]+') == '[M-H4O2+H]+'
    assert mist_ion('[M-H]-') is None
    assert abs(ION_MASS['[M+H]+'] - (H - E)) < 1e-9


def test_merge_peaks_matches_mist_example():
    # MIST tests/test_canonical_datasets.py::test_merge_ms_spectrum_pools_before_normalization (energies concatenated)
    mz = [20.123441, 30, 50, 60, 20.123442, 40, 20.123443, 102, 70]
    it = [9, 1, 0, -1, 4, 16, 12, 1000, 0.000001]
    np.testing.assert_allclose(merge_peaks(mz, it, 100.0), [[40, 1], [20.123441, np.sqrt(12 / 16)], [30, 0.25]])
    assert merge_peaks([], [], 100.0).shape == (0, 2)


def test_assign_subformulae_matches_mist_example():
    # MIST tests/test_canonical_datasets.py::test_subformula_assignment_recovers_representable_peaks
    frags = ('CH3O', 'C2H5O', 'C3H7O2')
    masses = np.array([_mass(f) + ION_MASS['[M+H]+'] for f in frags] + [999.0])
    forms, inten = assign_subformulae(masses, np.array([0.25, 0.5, 1.0, 0.1]), 'C3H8O2', '[M+H]+')
    assert [vec_formula(f) for f in forms] == list(frags)
    np.testing.assert_allclose(inten, [0.25, 0.5, 1.0])


def test_featurize_layout_top_peaks_and_cls():
    frags = ['CH3O', 'C2H5O', 'C3H7O2']
    mz = [_mass(f) + ION_MASS['[M+H]+'] for f in frags]
    f = featurize(mz, [0.25, 1.0, 0.5], 93.0, 'C3H8O2', '[M+H]+', max_peaks=2)
    assert f['form_vec'].shape == (3, 18) and f['length'] == 3
    # sqrt-normalised, sorted by intensity, 2 kept, then the CLS row with the precursor formula
    assert [vec_formula(v) for v in f['form_vec'][:2]] == ['C2H5O', 'C3H7O2']
    np.testing.assert_allclose(f['intens'], [1.0, np.sqrt(0.5), 1.0], rtol=1e-3)
    assert list(f['peak_type']) == [0, 0, 3]
    assert vec_formula(f['form_vec'][2]) == 'C3H8O2'
    assert list(f['ion_vec']) == [0, 0, 0]


def test_featurize_pads_to_width_and_handles_no_assignment():
    f = featurize([500.0], [1.0], 93.0, 'C3H8O2', '[M+Na]+', max_peaks=10)
    assert f['form_vec'].shape == (11, 18) and f['length'] == 1   # only CLS (peak above parent + 1 dropped)
    assert f['peak_type'][0] == 3 and f['ion_vec'][0] == 1 and f['intens'][0] == 1.0
    assert featurize([50.0], [1.0], 93.0, 'C3H8O2', '[M-H]-') is None


def test_morgan4096_and_scores():
    b = morgan4096('CCO')
    assert b.shape == (4096,) and b.dtype == np.uint8 and 0 < b.sum() < 20
    p = np.stack([b.astype(np.float32), np.full(4096, 0.5, np.float32)])
    cos, tani = fp_scores(p, b)
    assert cos[0] == pytest.approx(1.0) and tani[0] == pytest.approx(1.0)
    assert cos[1] < 1 and 0 < tani[1] < 1


def test_perm_intensities_keeps_mz_and_multiset():
    rng = np.random.default_rng(0)
    mz, it = np.arange(10.0), np.arange(10.0) + 1
    m2, i2 = perm_intensities(mz, it, rng)
    np.testing.assert_array_equal(m2, mz)
    assert sorted(i2) == sorted(it) and not np.array_equal(i2, it)


def test_swap_partner_is_a_different_molecule():
    keys = [('v31', 0, 'a'), ('v31', 0, 'b'), ('v2h', 1, 'c')]
    part = swap_partner(keys)
    assert set(part) == set(keys) and all(part[k] != k for k in keys)


def test_pair_strata_and_verdict():
    pairs = pd.DataFrame({'cname': ['x'] * 4, 'ice_cov': [True, True, False, False],
                          'M_t': [1, 1, 1, 0.0], 'M_l': [0, 0, 0, 1.0], 'mode': ['pos', 'pos', 'neg', 'pos']})
    tab = pair_strata(pairs, ['M'], 'mode')
    assert tab['pos']['all']['M']['share'] == pytest.approx(2 / 3)
    rep = {'pooled': {'ice': {'M': {'share': 0.61}}, 'no_ice': {'M': {'share': 0.56}}}}
    assert verdict(rep, 'M')['pass'] is True
    rep['pooled']['no_ice']['M']['share'] = 0.549
    assert verdict(rep, 'M')['pass'] is False
