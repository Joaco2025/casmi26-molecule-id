import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casmi.fingerprints import morgan_packed
from casmi.validation import Holdout

_SPEC = importlib.util.spec_from_file_location('casmi_make_honest',
                                               Path(__file__).resolve().parents[1] / 'scripts/make_honest_holdouts.py')
mh = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mh)


def _src(tmp_path):
    q = pd.DataFrame({'molecule_id': ['m'], 'spectrum_id': ['m_s0'], 'cls': [2], 'truth_smiles': ['CCCCO']})
    Holdout(q, {'m': np.array([0])}, {}, {}, {'m': {'IK0'}}).save(tmp_path / 'holdout_v2_s0')
    iks = np.array(['IK0', 'IK1'])
    fps = morgan_packed(['CCCCO', 'CCCCCO'])
    meta = pd.DataFrame({'row': [0, 1, 2], 'ik': ['IK0', 'IK1', 'IK1']})
    return tmp_path / 'holdout_v2_s0', iks, fps, meta


def test_write_honest_creates_new_dir_and_summary(tmp_path):
    src, iks, fps, meta = _src(tmp_path)
    summ = mh.write_honest(src, tmp_path / 'holdout_v2h_s0', iks, fps, meta, threshold=0.3)
    h = Holdout.load(tmp_path / 'holdout_v2h_s0')
    assert h.exclude_lib_ik['m'] == {'IK0', 'IK1'} and h.exclude_rows['m'].tolist() == [0, 1, 2]
    assert summ['c2']['median_structures'] == 2 and summ['c2']['median_rows'] == 3


def test_write_honest_refuses_existing_dir(tmp_path):
    src, iks, fps, meta = _src(tmp_path)
    (tmp_path / 'holdout_v2h_s0').mkdir()
    with pytest.raises(FileExistsError):
        mh.write_honest(src, tmp_path / 'holdout_v2h_s0', iks, fps, meta)
