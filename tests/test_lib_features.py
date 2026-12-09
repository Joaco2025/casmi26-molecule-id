"""Richer library-search features (scripts/lib_features.py, casmi.spectra entropy) and the side-table join of
scripts/ltr_union_cv.py (--side)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from casmi.spectra import clean_peaks_raw, entropy_similarity, entropy_weight  # noqa: E402


def _js_similarity(pa: dict, pb: dict) -> float:
    """Reference: 1 - (2 S(M) - S(A) - S(B)) / ln 4 over peaks keyed by exact m/z (Li et al. 2021, unweighted)."""
    def ent(p):
        v = np.array([x for x in p.values() if x > 0])
        return float(-(v * np.log(v)).sum())
    keys = set(pa) | set(pb)
    m = {k: (pa.get(k, 0.0) + pb.get(k, 0.0)) / 2 for k in keys}
    return 1.0 - (2 * ent(m) - ent(pa) - ent(pb)) / np.log(4)


def test_clean_peaks_raw_keeps_raw_intensity_sum_one_and_top_n():
    mz = np.arange(10, 110, 10, dtype=float)
    it = np.linspace(0.1, 1.0, 10)
    m, p = clean_peaks_raw(mz, it, precursor_mz=500.0, top_n=3, min_rel=0.0)
    assert m.tolist() == [80., 90., 100.]
    assert p.sum() == pytest.approx(1.0) and p.tolist() == pytest.approx([0.8 / 2.7, 0.9 / 2.7, 1.0 / 2.7])


def test_clean_peaks_raw_floor_and_precursor():
    m, _ = clean_peaks_raw(np.array([50., 100., 150., 210.]), np.array([0.001, 1.0, 0.5, 0.9]), 200.0,
                           min_rel=0.002)
    assert m.tolist() == [100., 150.]


def test_entropy_identical_is_one_and_disjoint_is_zero():
    mz = np.array([80., 120., 160.])
    it = np.array([0.2, 1.0, 0.6])
    s, n = entropy_similarity(mz, it, mz, it)
    assert s == pytest.approx(1.0) and n == 3
    s, n = entropy_similarity(mz, it, mz + 5.0, it)
    assert s == pytest.approx(0.0) and n == 0


def test_entropy_matches_jensen_shannon_reference_unweighted():
    a = {80.0: 0.5, 120.0: 0.3, 160.0: 0.2}
    b = {80.0: 0.1, 120.0: 0.6, 200.0: 0.3}
    s, n = entropy_similarity(np.array(list(a)), np.array(list(a.values())), np.array(list(b)),
                              np.array(list(b.values())), weighted=False)
    assert n == 2 and s == pytest.approx(_js_similarity(a, b), abs=1e-9)


def test_entropy_weight_flattens_low_entropy_spectra_only():
    p = entropy_weight(np.array([0.9, 0.05, 0.05]))
    assert p.sum() == pytest.approx(1.0) and p[0] < 0.9               # S < 3: intensities ** (0.25 + 0.25 S)
    flat = np.full(40, 1 / 40)                                        # S = ln 40 > 3: unchanged
    assert entropy_weight(flat).tolist() == pytest.approx(flat.tolist())


def test_entropy_tolerance_window():
    s, n = entropy_similarity(np.array([100.0]), np.array([1.0]), np.array([100.008]), np.array([1.0]), tol=0.01)
    assert n == 1 and s == pytest.approx(1.0)


def _spec(mz, it, prec, adduct, mode='positive'):
    return {'mz': np.asarray(mz, float), 'it': np.asarray(it, float), 'prec': prec, 'adduct': adduct, 'mode': mode}


def test_structure_features_aggregate_over_query_spectra():
    from lib_features import structure_features
    q = [_spec([50., 80., 120.], [0.3, 1.0, 0.5], 200.0, '[M+H]+'),
         _spec([60., 90.], [1.0, 0.4], 200.0, '[M+H]+'),
         _spec([70., 95.], [1.0, 0.4], 198.0, '[M-H]-', 'negative')]
    lib = {'A': [_spec([50., 80., 120.], [0.3, 1.0, 0.5], 200.0, '[M+H]+'),                # = q0
                 _spec([60., 90., 130.], [1.0, 0.4, 0.2], 222.0, '[M+Na]+')],              # ~ q1, other adduct
           'B': [_spec([51., 81.5], [1.0, 1.0], 200.0, '[M+H]+')]}
    f = structure_features(q, lib)
    a, b = f['A'], f['B']
    assert a['lib_nspec'] == 2 and b['lib_nspec'] == 1
    assert a['lib_ent_max'] == pytest.approx(1.0) and a['lib_cos256_max'] == pytest.approx(1.0)
    assert a['lib_same_adduct'] == 1.0
    assert 0 < a['lib_ent_2nd'] < 1.0                                   # q1 vs the [M+Na]+ spectrum
    assert a['lib_ent_mean'] == pytest.approx((1.0 + a['lib_ent_2nd'] + 0.0) / 3)   # q2: no negative spectra
    assert b['lib_ent_max'] == 0.0 and b['lib_cos256_max'] == 0.0 and b['lib_same_adduct'] == 0.0


def test_structure_features_modified_cosine_uses_precursor_shift():
    from lib_features import structure_features
    q = [_spec([50., 100., 150.], [1.0, 1.0, 1.0], 200.0, '[M+H]+')]
    # a library spectrum whose two upper peaks carry the precursor difference (22): plain cosine 1/3 peaks
    lib = {'A': [_spec([50., 122., 172.], [1.0, 1.0, 1.0], 222.0, '[M+Na]+')]}
    f = structure_features(q, lib, min_matched=1)['A']
    assert f['lib_mcos_max'] == pytest.approx(1.0)
    assert f['lib_cos256_max'] == pytest.approx(1.0 / 3) and f['lib_same_adduct'] == 0.0


def test_structure_features_min_matched_zeroes_cosines():
    from lib_features import structure_features
    q = [_spec([50., 100.], [1.0, 1.0], 200.0, '[M+H]+')]
    lib = {'A': [_spec([50., 100.], [1.0, 1.0], 200.0, '[M+H]+')]}
    f = structure_features(q, lib, min_matched=3)['A']
    assert f['lib_cos256_max'] == 0.0 and f['lib_mcos_max'] == 0.0 and f['lib_ent_max'] == pytest.approx(1.0)


def test_window_rows_respects_mass_mode_exclusion_and_candidates():
    from lib_features import window_rows
    mass = np.array([99.0, 100.0, 100.0, 100.0005, 100.0012, 101.0])     # sorted, as the library
    mode = np.array(['positive', 'positive', 'positive', 'negative', 'positive', 'positive'])
    ik = np.array(['X', 'A', 'C', 'A', 'B', 'A'])
    rows = window_rows(mass, mode, ik, 100.0, {'positive'}, exclude=np.array([2]), idents={'A', 'B', 'C'})
    assert rows.tolist() == [1]                    # 2 excluded, 3 wrong mode, 4 at 12 ppm, 5 outside, 0 not a cand
    rows = window_rows(mass, mode, ik, 100.0, {'positive', 'negative'}, exclude=None, idents={'A'}, ppm=10)
    assert rows.tolist() == [1, 3]


def test_join_side_fills_zero_and_keeps_row_order():
    from ltr_union_cv import join_side
    df = pd.DataFrame({'variant': ['v', 'v', 'v', 'w'], 'seed': [0, 0, 1, 0], 'molecule_id': ['a', 'a', 'a', 'a'],
                       'ident': ['X', 'Y', 'X', 'X'], 'f': [1, 2, 3, 4]})
    side = pd.DataFrame({'variant': ['v', 'w'], 'seed': [0, 0], 'molecule_id': ['a', 'a'], 'ident': ['Y', 'X'],
                         'lib_ent_max': [0.5, 0.7], 'lib_nspec': [2, 1]})
    out, cols = join_side(df, side)
    assert cols == ['lib_ent_max', 'lib_nspec']
    assert out['f'].tolist() == [1, 2, 3, 4]
    assert out['lib_ent_max'].tolist() == [0.0, 0.5, 0.0, 0.7] and out['lib_nspec'].tolist() == [0, 2, 0, 1]


def test_join_side_rejects_duplicate_keys():
    from ltr_union_cv import join_side
    df = pd.DataFrame({'variant': ['v'], 'seed': [0], 'molecule_id': ['a'], 'ident': ['X']})
    side = pd.DataFrame({'variant': ['v', 'v'], 'seed': [0, 0], 'molecule_id': ['a', 'a'], 'ident': ['X', 'X'],
                         'g': [1.0, 2.0]})
    with pytest.raises(Exception):
        join_side(df, side)
