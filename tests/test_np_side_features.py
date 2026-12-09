import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / f'scripts/{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ns, ae = _load('np_side_features'), _load('augment_export')


def test_lotus_counts_are_log1p_of_distinct_organisms_references_and_triplets():
    df = pd.DataFrame({'ident': ['A', 'A', 'A', 'B', None], 'organism': ['o1', 'o1', 'o2', 'o1', 'o9'],
                       'reference': ['r1', 'r2', 'r3', 'r1', 'r9']})
    out = ns.lotus_counts(df).set_index('ident')
    assert list(out.index) == ['A', 'B']
    assert np.allclose(out.loc['A'], np.log1p([2, 3, 3])) and np.allclose(out.loc['B'], np.log1p([1, 1, 1]))


def test_coconut_features_take_max_level_and_mean_likeness():
    df = pd.DataFrame({'ident': ['A', 'A', 'B'], 'annotation_level': [2, 4, 1], 'np_likeness': [1.0, 2.0, -1.0]})
    out = ns.coconut_features(df).set_index('ident')
    assert out.loc['A', 'coco_annot'] == 4 and out.loc['A', 'coco_npl'] == 1.5 and out.loc['B', 'coco_npl'] == -1.0


def test_augment_keeps_rows_and_order_and_fills_only_the_zero_columns():
    cands = pd.DataFrame({'ident': ['B', 'Z', 'A', None], 'x': [1, 2, 3, 4]})
    side = pd.DataFrame({'ident': ['A', 'B'], 'cnt': [1.0, 2.0], 'lvl': [5.0, 6.0]})
    out = ae.augment(cands, side, zero=['cnt'])
    assert out['x'].tolist() == [1, 2, 3, 4] and out['cnt'].tolist() == [2.0, 0.0, 1.0, 0.0]
    assert out['lvl'].iloc[0] == 6.0 and np.isnan(out['lvl'].iloc[1]) and np.isnan(out['lvl'].iloc[3])


def test_augment_refuses_clashing_columns_and_duplicated_identities():
    cands = pd.DataFrame({'ident': ['A'], 'x': [1]})
    with pytest.raises(ValueError):
        ae.augment(cands, pd.DataFrame({'ident': ['A'], 'x': [2.0]}))
    with pytest.raises(ValueError):
        ae.augment(cands, pd.DataFrame({'ident': ['A', 'A'], 'y': [2.0, 3.0]}))
