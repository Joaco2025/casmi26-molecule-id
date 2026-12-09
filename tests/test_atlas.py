import json

import numpy as np
import pytest

from casmi.atlas import (MODE_ADDUCT, cosine_sqrt, entropy_similarity, parse_response, score_query, sparse_bins,
                         spectrum_at)

BODY = json.dumps({'precursor_mz': 273.0757, 'inchikey': 'AAAAAAAAAAAAAA-UHFFFAOYSA-N', 'pred_spectra': [
    {'collision_energy_ev': 30, 'peaks': [[153.0182, 0.3, 'a'], [153.0182, 0.2, 'b'], [121.0284, 0.0004, 'c'], [273.0757, 0.5, 'd']]},
    {'collision_energy_ev': 10, 'peaks': [[273.0757, 0.9, 'd'], [255.0652, 0.1, 'e']]}]})


def test_parse_response_sums_duplicate_mz_sorts_energies_and_drops_tiny_peaks():
    p = parse_response(BODY)
    assert p['ces'].tolist() == [10, 30] and p['precursor_mz'] == pytest.approx(273.0757)
    hi = p['ce_idx'] == 1
    assert p['mz'][hi].tolist() == pytest.approx([153.0182, 273.0757])
    assert p['inten'][hi].tolist() == pytest.approx([0.5, 0.5])
    assert parse_response('{"error": "restricted"}') is None and parse_response('not json') is None


def test_spectrum_at_takes_the_nearest_energies_once():
    p = parse_response(BODY)
    mz, inten = spectrum_at(p, [28.0])
    assert sorted(mz.tolist()) == pytest.approx([153.0182, 273.0757])
    mz2, _ = spectrum_at(p, [8.0, 12.0, 40.0])            # 8 and 12 both map to 10 eV: used once
    assert len(mz2) == 4


def test_sparse_bins_drop_the_precursor_region_and_merge_within_a_bin():
    k, v = sparse_bins([100.01, 100.04, 200.0, 272.9], [1.0, 2.0, 3.0, 9.0], 273.0, 0.1)
    assert k.tolist() == [1000, 2000] and v.tolist() == [3.0, 3.0]


def test_similarities_are_one_for_identical_and_zero_for_disjoint():
    a = (np.array([10, 20]), np.array([1.0, 3.0]))
    b = (np.array([30]), np.array([2.0]))
    assert entropy_similarity(a, a) == pytest.approx(1.0) and cosine_sqrt(a, a) == pytest.approx(1.0)
    assert entropy_similarity(a, b) == pytest.approx(0.0) and cosine_sqrt(a, b) == 0.0
    assert entropy_similarity(a, (np.zeros(0, np.int64), np.zeros(0))) == 0.0


def test_score_query_uses_the_given_energy_or_the_best_one():
    p = parse_response(BODY)
    ent, cos = score_query([153.018], [1.0], 273.0757, [30.0], p)
    assert ent == pytest.approx(1.0) and cos == pytest.approx(1.0)
    ent_low, _ = score_query([153.018], [1.0], 273.0757, [10.0], p)       # the 10 eV prediction has no such peak
    assert ent_low == 0.0
    ent_any, _ = score_query([153.018], [1.0], 273.0757, [], p)          # unknown energy: best predicted energy
    assert ent_any == pytest.approx(1.0)
    assert MODE_ADDUCT == {'positive': '[M+H]+', 'negative': '[M-H]-'}


def test_molecule_tags_group_instrument_adduct_and_energy():
    from casmi.atlas import molecule_tags
    t = molecule_tags(['LC-ESI-QTOF', 'QTOF'], ['[M+H]+', '[M+H]+'], [20.0, float('nan')])
    assert t == {'inst': 'qtof', 'adduct': 'atlas', 'ce': 'known'}
    t = molecule_tags(['Orbitrap', 'ESI-ITFT'], ['[M+Na]+', '[M+H]+'], [None, float('nan')])
    assert t == {'inst': 'orbitrap', 'adduct': 'partly', 'ce': 'unknown'}
    t = molecule_tags(['QTOF', 'Orbitrap'], ['[M+NH4]+'], [])
    assert t == {'inst': 'mixed', 'adduct': 'other', 'ce': 'unknown'}
    assert molecule_tags([None], ['[M-H]-'], [35])['inst'] == 'other'


def test_fuse_standardises_on_the_set_and_leaves_rows_outside_it_on_the_base_scale():
    from casmi.atlas import fuse
    base = np.array([3.0, 1.0, 2.0, 0.0])            # set = rows 0..2 (mean 2, sd sqrt(2/3)); row 3 outside
    sig = np.array([0.1, 0.9, np.nan, 0.99])
    in_set = np.array([True, True, True, False])
    s0 = fuse(base, sig, in_set, 0.0)
    sd = np.sqrt(2.0 / 3.0)
    assert s0.tolist() == pytest.approx([1 / sd, -1 / sd, 0.0, -2 / sd])       # same order as the base everywhere
    s = fuse(base, sig, in_set, 10.0)
    assert np.argsort(-s).tolist() == [1, 2, 3, 0]   # signal lifts row 1; no-prediction row gets 0; outside row ignored its signal
    assert fuse(base, np.full(4, np.nan), in_set, 5.0).tolist() == pytest.approx(s0.tolist())
    assert fuse(np.ones(3), np.array([0.2, 0.4, 0.3]), np.ones(3, bool), 1.0).argmax() == 1   # constant base: no division by zero


def test_fuse_slots_reorders_only_the_rows_with_a_prediction():
    from casmi.atlas import fuse_slots
    base = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    sig = np.array([0.1, np.nan, 0.9, 0.5, 0.99])
    in_set = np.array([True, True, True, True, False])
    assert fuse_slots(base, sig, in_set, 0.0).tolist() == [0, 1, 2, 3, 4]
    # rows 0, 2, 3 have a prediction: they are re-ranked inside their own positions (0, 2, 3); row 1 (none) and
    # row 4 (outside the set, its signal ignored) do not move
    assert fuse_slots(base, sig, in_set, 100.0).tolist() == [2, 1, 3, 0, 4]
    assert fuse_slots(base[::-1].copy(), sig, in_set, 0.0).tolist() == [4, 3, 2, 1, 0]   # positions follow the base order
    assert fuse_slots(base, np.full(5, np.nan), in_set, 3.0).tolist() == [0, 1, 2, 3, 4]
