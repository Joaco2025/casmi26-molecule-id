"""Pure helpers of scripts/net_stage_oof.py and scripts/net_stage_visible.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import net_stage_oof as no  # noqa: E402
import net_stage_visible as nv  # noqa: E402


def test_top_lists_dedups_by_identity_and_keeps_the_best_rows():
    df = pd.DataFrame({'variant': 'v31', 'seed': 0, 'molecule_id': ['m'] * 5,
                       'cname': 'v31:c1', 'ident': ['A', 'B', 'A', None, 'C'],
                       'smiles': ['a1', 'b', 'a2', 'x', 'c'], 'truth': 'B', 'cv': [0.5, 0.9, 0.7, 2.0, 0.1]})
    out = no.top_lists(df, k=2)
    smiles, idents, truth, cname = out[('v31', 0, 'm')]
    assert smiles == ['b', 'a2'] and idents == ['B', 'A'] and truth == 'B' and cname == 'v31:c1'


def test_rr_of_uses_the_identity_of_each_smiles():
    assert no.rr_of(['x', 'y', 'z'], {'x': 'X', 'y': 'Y', 'z': 'Z'}, 'Y') == 0.5
    assert no.rr_of(['x'], {'x': 'X'}, 'Q') == 0.0


def test_holdout_exclusions_unions_rows_and_library_identities(tmp_path):
    (tmp_path / 'exclusions.json').write_text(json.dumps({'rows': {'a': [3, 1], 'b': [1, 7]}, 'ik14': {}, 'ident': {},
                                                          'lib_ik': {'a': ['X'], 'b': ['Y', 'X']}}))
    rows, idents = no.holdout_exclusions(tmp_path)
    assert rows.tolist() == [1, 3, 7] and idents == {'X', 'Y'}


def test_visible_mrr_by_identity():
    sub = pd.DataFrame({'molecule_id': ['m1', 'm2', 'm3'], 'smiles': ['CCO;CCN', 'CC;CCO', 'C']})
    truth = {'m1': 'OCC', 'm2': 'OCC'}      # m3 has no label
    r = nv.mrr_by_identity(sub, truth)
    assert r['n'] == 2 and np.isclose(r['mrr'], 0.75) and np.isclose(r['hit1'], 0.5)
