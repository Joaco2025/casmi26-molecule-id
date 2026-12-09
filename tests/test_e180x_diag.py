import importlib.util
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location('e180x_diag', Path(__file__).resolve().parents[1] / 'scripts/e180x_diag.py')
e180x = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e180x)


def test_demote_free_moves_flagged_to_the_end_stably():
    assert e180x.demote([True, False, True, False], lock_first=False).tolist() == [1, 3, 0, 2]


def test_demote_lock_keeps_rank_one():
    assert e180x.demote([True, False, True, False], lock_first=True).tolist() == [0, 1, 3, 2]


def test_rr_and_synthetic_only():
    assert e180x.rr(['a', 'b', 'c'], 'b') == 0.5 and e180x.rr(['a'], 'z') == 0.0
    meta = pd.DataFrame({'ik': ['A', 'A', 'B', 'C'], 'ingest_lib': ['enveda-180', 'MassBank', 'enveda-180', 'gnps']})
    assert e180x.synthetic_only(meta, ('enveda-180',)) == {'B'}
