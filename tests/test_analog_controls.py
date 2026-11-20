import importlib.util
from pathlib import Path

import pandas as pd

_SPEC = importlib.util.spec_from_file_location(
    'analog_controls', Path(__file__).resolve().parents[1] / 'scripts/analog_controls.py')
ac = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ac)


def test_rank_hist_bins_and_absent():
    h = ac.rank_hist([1, 1, 2, 5, 7, 25, None])
    assert h == {'1': 2, '2': 1, '3': 0, '4-5': 1, '6-10': 1, '11-25': 1, '>25_or_absent': 1}


def test_rr_hist_counts_every_value_once():
    h = ac.rr_hist([0.0, 0.03, 0.5, 1.0, 1.0, 0.25])
    assert sum(h.values()) == 6 and h['0'] == 1 and h['1'] == 2 and h['[0.5,1)'] == 1


def test_fixed_neighbours_ignores_query_arguments():
    df = pd.DataFrame({'ik': ['a'], 'smiles': ['CCO'], 'mcos': [0.9], 'matched': [5]})
    assert ac.FixedNeighbours(df).query([], 'positive', None, exclude_ik={'x'}) is df
