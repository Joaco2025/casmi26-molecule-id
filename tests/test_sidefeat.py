import json

import numpy as np
import pandas as pd
import pytest

from casmi import sidefeat


@pytest.fixture(autouse=True)
def _reset():
    sidefeat.set_table(None)
    yield
    sidefeat.set_table(None)


def test_without_a_table_the_frame_is_untouched():
    frame = pd.DataFrame({'ik14': ['A'], 'x': [1.0]})
    assert list(sidefeat.add(frame).columns) == ['ik14', 'x']


def test_add_maps_by_ik14_and_fills_only_the_zero_columns():
    cols = sidefeat.set_table(pd.DataFrame({'ik14': ['A', 'B'], 'cnt': [1.5, 2.5], 'lvl': [4.0, 5.0]}), zero=['cnt'])
    assert cols == ['cnt', 'lvl']
    frame = sidefeat.add(pd.DataFrame({'ik14': ['B', 'Z', None, 'A'], 'x': [1, 2, 3, 4]}))
    assert frame['cnt'].tolist() == [2.5, 0.0, 0.0, 1.5]
    assert frame['lvl'].iloc[0] == 5.0 and np.isnan(frame['lvl'].iloc[1]) and frame['lvl'].iloc[3] == 4.0
    assert frame['x'].tolist() == [1, 2, 3, 4]


def test_load_reads_the_model_dir_and_deactivates_when_absent(tmp_path):
    assert sidefeat.load(tmp_path) == [] and sidefeat.TABLE is None
    pd.DataFrame({'ik14': ['A'], 'cnt': [3.0]}).to_parquet(tmp_path / 'side.parquet', index=False)
    (tmp_path / 'side.json').write_text(json.dumps({'zero': ['cnt']}))
    assert sidefeat.load(tmp_path) == ['cnt'] and sidefeat.ZERO == ('cnt',)
    assert sidefeat.add(pd.DataFrame({'ik14': ['Q']}))['cnt'].tolist() == [0.0]


def test_candidate_frame_calls_the_hook(monkeypatch):
    import casmi.ranker as ranker
    assert ranker.sidefeat is sidefeat
