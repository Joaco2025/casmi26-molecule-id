import numpy as np
import pandas as pd
import pytest

from casmi.fragscore import (FRAG_BASE, FRAG_FEATURES, H_MASS, PROTON, FragScorer, add_frag_relative,
                             fragment_table)

CH3 = 12.0 + 3 * H_MASS
C2H5 = 24.0 + 5 * H_MASS
CH2OH = 12.0 + 15.99491461956 + 3 * H_MASS
OH = 15.99491461956 + H_MASS
ETHANOL = 24.0 + 15.99491461956 + 6 * H_MASS


def _masses(smiles, max_cuts):
    t = fragment_table(smiles, max_cuts=max_cuts)
    return sorted(np.round(t[0], 4).tolist()), t


def test_ethanol_single_cuts_give_the_four_hand_computed_fragments_plus_the_molecule():
    m, _ = _masses('CCO', 1)
    assert m == sorted(np.round([CH3, OH, C2H5, CH2OH, ETHANOL], 4).tolist())


def test_ethanol_two_cuts_add_single_atoms():
    m, _ = _masses('CCO', 2)
    ch2 = 12.0 + 2 * H_MASS
    assert round(ch2, 4) in m and len(m) == 6


def test_penalty_is_the_bond_dissociation_energy_of_the_cut_bond():
    mass, pen, ncut = fragment_table('CCO', max_cuts=1)
    by_mass = {round(a, 4): (p, n) for a, p, n in zip(mass, pen, ncut)}
    assert by_mass[round(ETHANOL, 4)] == (0.0, 0)
    assert by_mass[round(CH3, 4)][0] == pytest.approx(3.46)      # C-C single 346 kJ/mol / 100
    assert by_mass[round(OH, 4)][0] == pytest.approx(3.58)       # C-O single
    assert by_mass[round(CH3, 4)][1] == 1


def test_ring_needs_two_cuts():
    m1, _ = _masses('C1CCCCC1', 1)
    assert len(m1) == 1                                           # only the molecule
    m2, (mass, pen, ncut) = _masses('C1CCCCC1', 2)
    want = [round(12.0 * n + 2 * n * H_MASS, 4) for n in range(1, 7)]
    assert m2 == sorted(want)
    assert ncut.max() == 2


def test_toluene_phenyl_fragment_from_the_bridge():
    m, _ = _masses('Cc1ccccc1', 1)
    assert round(72.0 + 5 * H_MASS, 4) in m                       # C6H5 = 77.0391


def test_aromatic_ring_cleavage_costs_more_than_a_bridge():
    mass, pen, _ = fragment_table('Cc1ccccc1', max_cuts=2)
    by_mass = dict(zip(np.round(mass, 4), pen))
    assert by_mass[round(72.0 + 5 * H_MASS, 4)] == pytest.approx(3.46)
    c2h2 = round(24.0 + 2 * H_MASS, 4)                            # two aromatic C-C bonds
    assert by_mass[c2h2] == pytest.approx(2 * 5.18)


def test_three_cuts_reach_deeper_fragments():
    n2 = len(fragment_table('CCCCCO', max_cuts=2)[0])
    n3 = len(fragment_table('CCCCCO', max_cuts=3)[0])
    assert n3 >= n2


def test_invalid_or_huge_structures_return_none():
    assert fragment_table('not a smiles') is None
    assert fragment_table('C' * 200, max_atoms=128) is None


def _group(mzs, ints, prec, adduct='[M+H]+', mode='positive'):
    return pd.DataFrame({'ms2_mzs': [np.array(mzs, float)], 'ms2_normalized_intensities': [np.array(ints, float)],
                         'precursor_mz': [prec], 'adduct': [adduct], 'ionization_mode': [mode]})


def test_ethanol_peak_explained_with_one_hydrogen_shift():
    # CH2=OH+ (31.0178) = CH2OH fragment + H+ - H; 40.0 is not explainable; the precursor peak is ignored
    g = _group([31.0178, 40.0, ETHANOL + PROTON], [1.0, 0.5, 1.0], ETHANOL + PROTON)
    f = FragScorer(max_cuts=2).score(['CCO'], g)
    assert list(f.columns) == FRAG_BASE
    r = f.iloc[0]
    assert r['fs_int'] == pytest.approx(1.0 / 1.5)
    assert r['fs_peaks'] == pytest.approx(0.5)
    assert r['fs_top5'] == pytest.approx(0.5)
    assert 0 < r['fs_score'] < r['fs_sqrt']


def test_negative_mode_uses_deprotonated_fragments():
    g = _group([CH2OH - PROTON], [1.0], ETHANOL - PROTON, '[M-H]-', 'negative')
    assert FragScorer(max_cuts=1).score(['CCO'], g).iloc[0]['fs_int'] == pytest.approx(1.0)


def test_tolerance_rejects_far_peaks():
    g = _group([CH3 + PROTON + 0.02], [1.0], ETHANOL + PROTON)
    assert FragScorer(max_cuts=1, ppm=10, abs_tol=0.002).score(['CCO'], g).iloc[0]['fs_int'] == 0.0


def test_spectra_are_averaged_and_bad_inputs_give_nan():
    g = pd.concat([_group([CH3 + PROTON], [1.0], ETHANOL + PROTON), _group([40.0], [1.0], ETHANOL + PROTON)],
                  ignore_index=True)
    f = FragScorer(max_cuts=1).score(['CCO', 'xx'], g)
    assert f.iloc[0]['fs_int'] == pytest.approx(0.5)
    assert np.isnan(f.iloc[1]['fs_int'])
    empty = _group([], [], ETHANOL + PROTON)
    assert np.isnan(FragScorer().score(['CCO'], empty).iloc[0]['fs_int'])


def test_isomers_are_separated_by_their_fragments():
    # CH2=OH+ (31.0178) comes from propan-1-ol (C-C cut next to CH2OH), not from propan-2-ol
    g = _group([31.0178], [1.0], 60.0575 + PROTON)
    f = FragScorer(max_cuts=1).score(['CCCO', 'CC(C)O'], g)
    assert f.iloc[0]['fs_int'] > f.iloc[1]['fs_int']


def test_fragments_are_cached_by_smiles():
    s = FragScorer(max_cuts=1)
    a = s.fragments('CCO')
    assert s.fragments('CCO') is a


def test_relative_features_within_group():
    df = pd.DataFrame({'g': [0, 0, 0, 1], **{c: [0.2, 0.5, np.nan, 0.1] for c in FRAG_BASE}})
    out = add_frag_relative(df, ['g'])
    assert out['fs_sqrt_rel'].tolist()[:2] == pytest.approx([-0.3, 0.0])
    assert out['fs_sqrt_rk'].tolist()[:2] == [1.0, 0.0]
    assert np.isnan(out['fs_sqrt_rel'].iat[2])
    assert out['fs_sqrt_rel'].iat[3] == 0.0
    assert set(FRAG_FEATURES) <= set(out.columns)


def test_three_bridges_are_not_enumerated_but_ring_opening_plus_bridge_is():
    # isobutane's central CH needs three bridge cuts (3 events) -> not enumerated
    ch = round(12.0 + H_MASS, 4)
    assert ch not in _masses('CC(C)C', 3)[0]
    # methylcyclohexane: the ring CH bearing the methyl, alone = 2 ring bonds + the methyl bridge (2 events)
    assert ch in _masses('CC1CCCCC1', 3)[0]
    assert ch not in _masses('CC1CCCCC1', 2)[0]
