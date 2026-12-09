import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from iso_pairs_eval import votes  # noqa: E402
from make_iso_pairs import molecule_pair  # noqa: E402


def test_molecule_pair_picks_truth_and_best_isomer():
    g = pd.DataFrame({'ident': ['A', 'T', 'B'], 'smiles': ['a', 't', 'b'], 'base_score': [3.0, 2.0, 2.5]},
                     index=[10, 11, 12])
    forms = {'a': 'X', 't': 'F', 'b': 'F'}
    assert molecule_pair(g, 'T', forms.get) == (11, 12)
    assert molecule_pair(g, 'Z', forms.get) is None


def test_votes_ties_and_missing():
    pairs = pd.DataFrame({'seed': [0, 0, 0], 'molecule_id': ['m1', 'm2', 'm3'], 'truth_smiles': ['t1', 't2', 't3'],
                          'comp_smiles': ['c1', 'c2', 'c3']})
    sc = pd.DataFrame({'seed': [0] * 5, 'molecule_id': ['m1', 'm1', 'm2', 'm2', 'm3'],
                       'smiles': ['t1', 'c1', 't2', 'c2', 't3'], 'ice_ent': [0.9, 0.1, 0.2, 0.2, 0.5]})
    v = votes(pairs, sc, 'ice_ent')
    assert v.iloc[0] == 1.0 and v.iloc[1] == 0.5 and np.isnan(v.iloc[2])
