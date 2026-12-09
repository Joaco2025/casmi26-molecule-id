"""scripts/judge_pairs.py: truth-vs-leader pairs of the tranche 'truth in 2..25' and the share a judge prefers the truth."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from judge_pairs import pair_of_molecule, prefer_table  # noqa: E402


def _mol(idents, smiles, cv, truth):
    return pd.DataFrame({'ident': idents, 'smiles': smiles, 'cv': cv, 'truth': [truth] * len(idents)})


def test_pair_of_molecule_only_in_the_2_25_tranche_with_best_row_smiles():
    g = _mol(['A', 'B', 'A', 'C'], ['a1', 'b1', 'a2', 'c1'], [5.0, 4.0, 6.0, 1.0], 'B')
    p = pair_of_molecule(g)
    assert p == {'rank': 2, 'truth_smiles': 'b1', 'leader_smiles': 'a2'}   # leader = best row of identity A
    assert pair_of_molecule(_mol(['A', 'B'], ['a', 'b'], [2.0, 1.0], 'A')) is None    # truth is the leader
    assert pair_of_molecule(_mol(['A', 'B'], ['a', 'b'], [2.0, 1.0], 'Z')) is None    # truth absent
    assert pair_of_molecule(_mol(['A', 'B'], ['a', 'b'], [2.0, 1.0], None)) is None
    many = [f'X{i}' for i in range(30)] + ['T']
    g = _mol(many, [s.lower() for s in many], list(np.arange(31, 0, -1.0)), 'T')    # truth 31st: tranche b
    assert pair_of_molecule(g) is None


def test_prefer_table_strict_preference_by_class_and_coverage():
    pairs = pd.DataFrame({'cname': ['x', 'x', 'x', 'y'], 'ice_cov': [True, False, False, True],
                          'J_t': [2.0, 1.0, 1.0, np.nan], 'J_l': [1.0, 1.0, 3.0, 0.0]})
    t = prefer_table(pairs, ['J'], n_boot=50)
    assert t['x']['all']['n'] == 3 and t['x']['all']['J']['share'] == pytest.approx(1 / 3)   # ties do not count
    assert t['x']['ice']['n'] == 1 and t['x']['ice']['J']['share'] == 1.0
    assert t['x']['no_ice']['J']['share'] == 0.0
    assert t['y']['all']['J']['n_scored'] == 0 and t['y']['all']['J']['share'] is None   # NaN pairs are dropped
    assert t['pooled']['all']['n'] == 4 and t['pooled']['all']['J']['n_scored'] == 3
    lo, hi = t['x']['all']['J']['ci95']
    assert lo <= 1 / 3 <= hi
