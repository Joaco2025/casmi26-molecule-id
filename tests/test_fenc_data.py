"""Formula side of the formula-conditioned encoder: element vectors, precursor-ion atoms and peak subformulas."""
import numpy as np
import pytest

from casmi.chem import ADDUCT_DELTA, formula_mass
from casmi.fencoder_data import (ELECTRON, ELEMENTS, Annotator, annotate, counts_mass, explained_fraction,
                                 formula_key, formula_tokens, parent_ion, parse_formula)

CAFFEINE = 'C8H10N4O2'
CAFF_FRAGS = [56.0495, 69.0447, 83.0604, 110.0713, 138.0662]


def _vec(**kw):
    v = np.zeros(len(ELEMENTS), np.int16)
    for e, n in kw.items():
        v[ELEMENTS.index(e)] = n
    return v


def test_parse_formula_counts_and_rejects_what_it_cannot_represent():
    assert parse_formula(CAFFEINE).tolist() == _vec(C=8, H=10, N=4, O=2).tolist()
    assert parse_formula('C2H5ClO').tolist() == _vec(C=2, H=5, Cl=1, O=1).tolist()
    assert parse_formula('CHCl3').tolist() == _vec(C=1, H=1, Cl=3).tolist()
    for bad in ('C6H6Fe', 'C5H5N+', '', None, 'c6h6', 'C6H6.ClH', float('nan')):
        assert parse_formula(bad) is None


def test_formula_key_does_not_depend_on_how_the_formula_was_written():
    assert formula_key(parse_formula('C8H10N4O2')) == formula_key(parse_formula('O2N4H10C8')) == 'C8H10N4O2'
    assert formula_key(parse_formula('C2H5ClO')) != formula_key(parse_formula('C2H5BrO'))
    assert formula_key(None) == ''


@pytest.mark.parametrize('adduct', list(ADDUCT_DELTA))
def test_parent_ion_mass_matches_the_adduct_table(adduct):
    f = parse_formula('C20H30N2O8')
    p, sign = parent_ion(f, adduct)
    assert sign == (1 if adduct.endswith('+') else -1)
    assert counts_mass(p) - sign * ELECTRON == pytest.approx(formula_mass('C20H30N2O8') + ADDUCT_DELTA[adduct], abs=2e-5)


def test_parent_ion_is_none_for_unknown_adducts_and_impossible_losses():
    assert parent_ion(parse_formula(CAFFEINE), '[2M+H]+') is None
    assert parent_ion(parse_formula('C6H6'), '[M-H2O+H]+') is None     # no oxygen to lose


def test_caffeine_fragments_get_their_subformulas():
    p, sign = parent_ion(parse_formula(CAFFEINE), '[M+H]+')
    a = annotate(np.array(CAFF_FRAGS), p, sign)
    assert a['expl'].all()
    assert a['sub'][4].tolist() == _vec(C=6, H=8, N=3, O=1).tolist()      # 138.0662 = C6H8N3O+
    assert a['sub'][3].tolist() == _vec(C=5, H=8, N=3).tolist()           # 110.0713 = C5H8N3+
    assert (a['sub'] <= p[None, :]).all() and (np.abs(a['err']) <= 1).all() and (a['nalt'] >= 1).all()


def test_wrong_formula_explains_less():
    mz = np.array(CAFF_FRAGS)
    right = annotate(mz, *parent_ion(parse_formula(CAFFEINE), '[M+H]+'), ppm=5.0, abs_tol=0.0005)
    wrong = annotate(mz, *parent_ion(parse_formula('C10H10O4'), '[M+H]+'), ppm=5.0, abs_tol=0.0005)   # no nitrogen
    assert right['expl'].all() and not wrong['expl'][4] and wrong['expl'].sum() < 5
    assert not wrong['sub'][4].any() and wrong['nalt'][4] == 0 and wrong['err'][4] == 0
    it = np.array([0.3, 0.5, 0.4, 0.7, 1.0])
    assert explained_fraction(it, right['expl']) == pytest.approx(1.0)
    assert explained_fraction(it, wrong['expl']) < explained_fraction(it, right['expl'])
    assert explained_fraction(np.zeros(0), np.zeros(0, bool)) == 0.0


def test_impossible_peaks_stay_unexplained():
    p, sign = parent_ion(parse_formula(CAFFEINE), '[M+H]+')
    a = annotate(np.array([138.5, 300.0, 0.3]), p, sign)        # half-integer mass, above the precursor, tiny
    assert not a['expl'].any() and not a['sub'].any()
    assert annotate(np.zeros(0), p, sign)['sub'].shape == (0, len(ELEMENTS))


def test_hydrogen_rich_nonsense_is_rejected_by_the_ring_double_bond_rule():
    # 21.07 would be "H21" (21 hydrogens, no heavy atom) inside C8H30: RDBE far below -1
    p, sign = parent_ion(parse_formula('C8H30'), '[M+H]+')
    assert not annotate(np.array([21 * 1.00782503207 - ELECTRON]), p, sign)['expl'][0]


def test_negative_mode_and_sodium_adducts():
    # glucose [M-H]-: 89.024 = C3H5O3-
    p, sign = parent_ion(parse_formula('C6H12O6'), '[M-H]-')
    a = annotate(np.array([89.0244]), p, sign)
    assert a['expl'][0] and a['sub'][0].tolist() == _vec(C=3, H=5, O=3).tolist()
    # sodiated ion keeps the sodium: [C6H12O6+Na]+ = 203.0526
    p, sign = parent_ion(parse_formula('C6H12O6'), '[M+Na]+')
    a = annotate(np.array([203.0526]), p, sign, ppm=5.0, abs_tol=0.0005)
    assert a['expl'][0] and a['sub'][0].tolist() == _vec(C=6, H=12, O=6, Na=1).tolist()


def test_annotator_caches_grids_and_gives_the_same_answer():
    ann = Annotator()
    mz = np.array(CAFF_FRAGS)
    a = ann(mz, CAFFEINE, '[M+H]+')
    b = ann(mz, CAFFEINE, '[M+H]+')
    ref = annotate(mz, *parent_ion(parse_formula(CAFFEINE), '[M+H]+'))
    assert (a['sub'] == ref['sub']).all() and (b['sub'] == ref['sub']).all() and len(ann._grids) == 1
    none = ann(mz, 'C6H6Fe', '[M+H]+')                                   # unusable formula: nothing explained
    assert not none['expl'].any() and none['pion'] is None


def test_formula_tokens_add_formula_and_annotation_arrays_aligned_with_the_peak_tokens():
    from casmi.encoder_data import token_arrays
    tok = token_arrays([CAFF_FRAGS, CAFF_FRAGS[:2]], [[0.3, 0.5, 0.4, 0.7, 1.0], [1.0, 0.5]], [195.0877, 195.0877],
                       ['[M+H]+', '[M+H]+'], ['positive', 'positive'], n_peaks=8)
    out = formula_tokens(tok, [CAFFEINE, None], ['[M+H]+', '[M+H]+'])
    assert out['mz'] is tok['mz'] and out['form'].shape == (2, len(ELEMENTS)) and out['sub'].shape == (2, 8, len(ELEMENTS))
    assert out['has_form'].tolist() == [True, False]
    assert out['form'][0].tolist() == _vec(C=8, H=10, N=4, O=2).tolist() and not out['form'][1].any()
    assert out['pion'][0].tolist() == _vec(C=8, H=11, N=4, O=2).tolist()
    assert out['expl'][0].tolist() == [True] * 5 + [False] * 3 and not out['expl'][1].any()
    assert out['sub'][0, 4].tolist() == _vec(C=6, H=8, N=3, O=1).tolist()
    assert out['sub'].dtype == np.uint8 and out['err'].dtype == np.float32 and out['nalt'].dtype == np.uint8
    assert out['expl_frac'][0] == pytest.approx(1.0) and out['expl_frac'][1] == 0.0
