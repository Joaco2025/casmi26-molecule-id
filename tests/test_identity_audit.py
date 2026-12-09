import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from identity_audit import merge_twins, shortlist_stats, tie_rr  # noqa: E402

from casmi.metric import identity, std_ik14  # noqa: E402

KETO, ENOL = 'CC(C)=O', 'C=C(C)O'   # acetone / prop-1-en-2-ol: one metric identity, two standard InChIKeys


def test_tie_rr_optimistic_and_pessimistic():
    ids = ['a', 'b', 'c', 'a']
    sc = [1.0, 2.0, 1.0, 0.5]
    assert tie_rr(ids, sc, 'a') == (0.5, 1 / 3, True)
    assert tie_rr(ids, sc, 'b') == (1.0, 1.0, False)
    assert tie_rr(ids, sc, 'z') == (0.0, 0.0, False)
    assert tie_rr([None, 'a'], [9.0, 1.0], 'a') == (1.0, 1.0, False)


def test_tie_rr_respects_k():
    ids = [str(i) for i in range(30)]
    sc = list(range(30, 0, -1))
    assert tie_rr(ids, sc, '24') == (1 / 25, 1 / 25, False)
    assert tie_rr(ids, sc, '25') == (0.0, 0.0, False)


def test_shortlist_stats_counts_duplicates_inside_the_shortlist():
    ids = ['a'] * 50 + [str(i) for i in range(40)]
    sc = list(range(90, 0, -1))
    s = shortlist_stats([], ids, sc, shortlist=60)
    assert s['n_distinct_shortlist'] == 11 and s['n_distinct_all'] == 25 and s['dup_in_shortlist'] == 49


def test_merge_twins_takes_group_max_and_shifts_rel():
    df = pd.DataFrame({'seed': 0, 'molecule_id': 'm', 'ident': ['x', 'x', 'y'], 'smiles': ['p', 'l', 'q'],
                       'lib_cos': [0.0, 0.6, 0.9], 'pop': [5.0, 0.0, 7.0], 'in_coconut': [1.0, 0.0, 0.0],
                       'lib_cos_rel': [-0.9, -0.3, 0.0], 'pop_rel': [-2.0, -7.0, 0.0], 'rule_score': [5.0, 1.2, 8.8],
                       'is_generated': [0, 0, 0]})
    out = merge_twins(df)
    assert out['lib_cos'].tolist() == [0.6, 0.6, 0.9]
    assert out['pop'].tolist() == [5.0, 5.0, 7.0]
    assert out['in_coconut'].tolist() == [1.0, 1.0, 0.0]
    assert np.allclose(out['lib_cos_rel'], [-0.3, -0.3, 0.0])
    assert np.allclose(out['pop_rel'], [-2.0, -2.0, 0.0])
    assert np.allclose(out['rule_score'], [6.2, 6.2, 8.8])
    masked = merge_twins(df, mask=[True, False, True])
    assert masked['lib_cos'].tolist() == [0.0, 0.6, 0.9]


def test_keto_enol_pair_is_one_identity_two_std_keys():
    assert identity(KETO) == identity(ENOL)
    assert std_ik14(KETO) != std_ik14(ENOL)


class _Lib:
    """Library stub: one hit, reported under the enol SMILES (its identity is the keto form's)."""

    def query(self, spectra, mass, mode, exclude_rows=None):
        return pd.DataFrame({'ik': [identity(ENOL)], 'smiles': [ENOL], 'lib_cos': [0.6], 'lib_matched': [5.0]})


class _Idx:
    def __init__(self):
        self.df = pd.DataFrame({'smiles': [KETO, 'CCC=O'], 'ik14': [std_ik14(KETO), std_ik14('CCC=O')],
                                'formula': ['C3H6O', 'C3H6O'], 'mono_mass': [58.041865, 58.041865],
                                'n_sid': [10 ** 5, 10], 'n_pmid': [10 ** 4, 1], 'in_coconut': [False, False],
                                'in_train': [False, False], 'pop': [20.7, 3.0]})

    def query(self, mass, tol, exclude_ik14=None):
        return self.df[~self.df['ik14'].isin(exclude_ik14 or set())].reset_index(drop=True)

    def nearest(self, mass, n):
        return self.df


@pytest.mark.xfail(strict=True, reason='identity audit 2026-11-29: candidate_frame keys library hits by std_ik14 of '
                   'the hit SMILES, so a hit on a tautomer of a pool structure is not credited to the pool row and is '
                   'appended as a separate pop-less library-only row (fix: key lib_hit and the pool by identity)')
def test_library_hit_on_tautomer_is_credited_to_the_pool_row():
    from casmi.ranker import candidate_frame
    group = pd.DataFrame([dict(molecule_id='m', spectrum_id='s0', ms2_mzs=np.array([31.018, 43.018, 59.049]),
                               ms2_normalized_intensities=np.array([0.3, 1.0, 0.5]), adduct='[M+H]+',
                               ionization_mode='positive', precursor_mz=59.049141)])
    _, frame = candidate_frame(group, _Lib(), _Idx())
    keto = frame[[identity(s) == identity(KETO) for s in frame['smiles']]]
    assert len(keto) == 1
    assert keto['lib_cos'].iat[0] == pytest.approx(0.6) and keto['in_pool'].iat[0] == 1.0
