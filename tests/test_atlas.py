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
