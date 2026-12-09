import importlib.util
from pathlib import Path

import pandas as pd

_SPEC = importlib.util.spec_from_file_location('iceberg_oof_cands', Path(__file__).resolve().parents[1] / 'scripts/iceberg_oof_cands.py')
oc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(oc)


def _oof():
    return pd.DataFrame({'variant': ['v31'] * 4 + ['v2h'] * 2, 'seed': [0] * 6, 'molecule_id': ['m'] * 4 + ['n'] * 2,
                         'smiles': ['a', 'b', 'c', 'd', 'x', 'y'], 'cv': [1.0, 4.0, 3.0, 2.0, 1.0, 2.0]})


def test_select_rows_ranks_by_cv_within_molecule_and_keeps_rank_window():
    out = oc.select_rows(_oof(), 'v31', lo=1, hi=3, attempted=set())
    assert out['smiles'].tolist() == ['c', 'd'] and out['base_rank'].tolist() == [1, 2]
    assert list(out.columns) == ['seed', 'molecule_id', 'smiles', 'base_rank']


def test_select_rows_skips_rows_already_attempted():
    out = oc.select_rows(_oof(), 'v31', lo=0, hi=4, attempted={(0, 'm', 'b'), (0, 'm', 'd')})
    assert out['smiles'].tolist() == ['c', 'a'] and out['base_rank'].tolist() == [1, 3]


def test_attempted_keys_reads_every_row_even_unscored():
    s = pd.DataFrame({'seed': [0, 0], 'molecule_id': ['m', 'm'], 'smiles': ['a', 'b'], 'ice_ent': [0.3, float('nan')]})
    assert oc.attempted_keys([s]) == {(0, 'm', 'a'), (0, 'm', 'b')}


def test_merge_scores_first_finite_wins():
    a = pd.DataFrame({'seed': [0, 0], 'molecule_id': ['m', 'm'], 'smiles': ['a', 'b'], 'ice_ent': [0.3, float('nan')]})
    b = pd.DataFrame({'seed': [0, 0], 'molecule_id': ['m', 'm'], 'smiles': ['b', 'a'], 'ice_ent': [0.7, 0.9]})
    m = oc.merge_scores([a, b]).set_index('smiles')['ice_ent']
    assert m['a'] == 0.3 and m['b'] == 0.7 and len(m) == 2
