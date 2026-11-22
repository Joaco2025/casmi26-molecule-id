import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.fragscore import FRAG_BASE

_spec = importlib.util.spec_from_file_location(
    'train_ltr_frag', Path(__file__).resolve().parents[1] / 'scripts' / 'train_ltr_frag.py')
tlf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tlf)


def test_mask_topn_keeps_fragment_features_only_on_the_best_rows_per_molecule():
    df = pd.DataFrame({'variant': 'honest', 'seed': 0, 'molecule_id': ['a'] * 3 + ['b'] * 2,
                       **{c: [0.1, 0.9, 0.5, 0.3, 0.2] for c in FRAG_BASE}})
    scores = np.array([3.0, 1.0, 2.0, 0.0, 5.0])
    out = tlf.mask_topn(df, scores, 2)
    assert out['fs_int'].isna().tolist() == [False, True, False, False, False]
    # relatives within the kept rows only: a -> rows 0 (0.1) and 2 (0.5)
    assert np.allclose(out['fs_int_rel'].to_numpy()[[0, 2]], [-0.4, 0.0])
    assert out['fs_int_rk'].iat[2] == 0.0
