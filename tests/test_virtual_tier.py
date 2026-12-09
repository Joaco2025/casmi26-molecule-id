import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import virtual_tier as vt  # noqa: E402
from casmi.metric import identity, std_ik14  # noqa: E402

PHENOL = 'Oc1ccccc1'


def test_product_rows_columns_and_values():
    rows = vt.product_rows(PHENOL, 'ISMKYIIEDPSJCZ', cap=300)
    df = pd.DataFrame(rows, columns=vt.RAW_COLUMNS)
    assert len(df) > 5
    assert df['smiles'].is_unique
    assert (df['ik14'].str.len() == 14).all()
    assert (df['parent_ik14'] == 'ISMKYIIEDPSJCZ').all()
    anisole = df[df['ik14'] == std_ik14('COc1ccccc1')]
    assert len(anisole) == 1 and anisole['formula'].iat[0] == 'C7H8O'
    assert abs(anisole['mono_mass'].iat[0] - 108.057515) < 1e-4
    assert anisole['edit'].iat[0] == 'methylate'
    assert len(vt.product_rows(PHENOL, 'X', cap=3)) == 3
    assert vt.product_rows('garbage', 'X', cap=300) == []


def test_product_rows_v2_edits():
    from casmi.generate import TIER_V2_EDITS
    v2 = pd.DataFrame(vt.product_rows(PHENOL, 'P', cap=300, edits=TIER_V2_EDITS), columns=vt.RAW_COLUMNS)
    v1 = pd.DataFrame(vt.product_rows(PHENOL, 'P', cap=300), columns=vt.RAW_COLUMNS)
    assert set(v1['ik14']) < set(v2['ik14'])
    sul = v2[v2['edit'] == 'sulfate']
    assert len(sul) == 1 and sul['formula'].iat[0] == 'C6H6O4S'
    assert abs(sul['mono_mass'].iat[0] - 173.9987) < 1e-3
    assert vt.EDIT_SETS['v1'] is None and vt.EDIT_SETS['v2'] == TIER_V2_EDITS


def test_product_rows_skips_charged_products():
    rows = vt.product_rows('C[N+](C)(C)CCO', 'X', cap=300)
    assert all('+' not in r[3] and '-' not in r[3] for r in rows)


def test_merge_parents_dedupes_and_filters_mass():
    coco = pd.DataFrame({'smiles': ['CCO', 'c1ccccc1O'], 'ik14': ['A' * 14, 'B' * 14], 'mono_mass': [46.0, 94.0]})
    lotus = pd.DataFrame({'smiles': ['OCC', 'CCCC', 'C' * 120], 'ik14': ['A' * 14, 'C' * 14, 'D' * 14],
                          'mono_mass': [46.0, 58.0, 1682.0]})
    out = vt.merge_parents([('coconut', coco), ('lotus', lotus)], max_mass=1500)
    assert list(out['ik14']) == ['A' * 14, 'B' * 14, 'C' * 14]
    assert list(out['src']) == ['coconut', 'coconut', 'lotus']   # first source wins on duplicates
    assert out['ik14'].is_unique


def test_skeleton_key_is_shared_by_tautomers_only():
    assert vt.skeleton_key('Oc1ccccn1') == vt.skeleton_key('O=c1cccc[nH]1')     # 2-hydroxypyridine / 2-pyridone
    assert vt.skeleton_key('Oc1ccccc1') != vt.skeleton_key('Cc1ccccc1')
    assert vt.skeleton_key('garbage') is None


def test_truth_hits_any_not_self_and_strict():
    truth = 'COc1ccccc1'
    tid, tik = identity(truth), std_ik14(truth)
    rows = pd.DataFrame({'ident': [tid, tid, 'ZZZ'], 'parent_ik14': ['P1', 'P2', 'P3']})
    h = vt.truth_hits(rows, tid, tik, {'P1': 0.9, 'P2': 0.5, 'P3': 0.1}, thr=0.85)
    assert h == {'any': True, 'not_self': True, 'strict': True, 'n_routes': 2, 'n_strict_routes': 1}
    h2 = vt.truth_hits(rows.iloc[:1], tid, tik, {'P1': 0.9}, thr=0.85)
    assert h2['any'] and not h2['strict']
    h3 = vt.truth_hits(rows.iloc[2:], tid, tik, {'P3': 0.1}, thr=0.85)
    assert not h3['any'] and not h3['strict'] and h3['n_routes'] == 0
    self_route = pd.DataFrame({'ident': [tid], 'parent_ik14': [tik]})
    h4 = vt.truth_hits(self_route, tid, tik, {tik: 1.0}, thr=0.85)
    assert h4['any'] and not h4['not_self']


def test_window_counts():
    masses = np.array([100.0, 199.999, 200.0, 200.001, 300.0])
    assert vt.window_count(masses, 200.0, 10.0) == 3       # 10 ppm of 200 = 0.002
    assert vt.window_count(masses, 250.0, 10.0) == 0


def test_parse_holdout_name():
    assert vt.parse_holdout_name('data/artifacts/holdout_v31_s3') == ('v31', 3)
    assert vt.parse_holdout_name('holdout_v2h_s0') == ('v2h', 0)
