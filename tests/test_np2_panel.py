import numpy as np
import pandas as pd
import pytest

from casmi.validation import Holdout, np_class2_variant


def _holdout():
    q = pd.DataFrame({'molecule_id': ['h1_0000', 'h1_0000', 'h5_0000'], 'cls': [1, 1, 5],
                      'truth_smiles': ['CCO', 'CCO', 'CCCO']})
    return Holdout(queries=q, exclude_rows={'h1_0000': np.array([3]), 'h5_0000': np.array([7])},
                   exclude_lib_ik={'h1_0000': set(), 'h5_0000': {'B'}})


LIB = pd.DataFrame({'row': [3, 5, 6, 7], 'ik': ['A', 'A', 'A', 'B']})


def test_np2_hides_every_library_row_of_the_truth_and_keeps_only_class1():
    out = np_class2_variant(_holdout(), LIB)
    assert sorted(out.queries['molecule_id'].unique()) == ['h1_0000']
    assert set(out.queries['cls']) == {2}
    assert out.exclude_rows['h1_0000'].tolist() == [3, 5, 6]
    assert out.exclude_lib_ik['h1_0000'] == {'A'}
    assert out.exclude_ik14 == {} and out.exclude_ident == {}   # the truth stays in the candidate pool


def test_np2_does_not_modify_the_source_holdout():
    h = _holdout()
    np_class2_variant(h, LIB)
    assert h.exclude_rows['h1_0000'].tolist() == [3] and set(h.queries['cls']) == {1, 5}


def test_np2_raises_when_the_truth_cannot_be_identified():
    h = _holdout()
    h.exclude_rows['h1_0000'] = np.array([99])
    with pytest.raises(ValueError):
        np_class2_variant(h, LIB)
