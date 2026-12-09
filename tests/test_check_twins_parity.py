import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import check_twins_parity as P  # noqa: E402


def test_parse_family_splits_holdouts_and_encoder_files():
    f = P.parse_family('v2h=o,m,h/s0,h/s1,e/s0.parquet,e/s1.parquet')
    assert f == {'name': 'v2h', 'orig': 'o', 'merged': 'm', 'holdouts': ['h/s0', 'h/s1'],
                 'enc': ['e/s0.parquet', 'e/s1.parquet']}


def test_compare_matches_on_smiles_and_rule_rank_and_counts_differences():
    got = pd.DataFrame({'smiles': ['a', 'b', 'c'], 'rule_rank': [0.0, 1.0, 2.0], 'x': [1.0, np.nan, 3.0]})
    ref = pd.DataFrame({'smiles': ['a', 'b', 'd'], 'rule_rank': [0.0, 1.0, 2.0], 'x': [1.0, np.nan, 9.0]})
    r = P.compare(got, ref, ['x'])
    assert r == {'n_got': 3, 'n_ref': 3, 'n_matched': 2, 'diff': {}}
    ref.loc[0, 'x'] = 1.5
    assert P.compare(got, ref, ['x'])['diff'] == {'x': 1}
    assert P.compare(got, ref, ['rule_rank', 'x'])['diff'] == {'x': 1}   # a key that is also a feature
