import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location('dreams_analog_feats',
                                               Path(__file__).resolve().parents[1] / 'scripts/dreams_analog_feats.py')
da = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(da)


def test_merge_top_keeps_the_best_m_across_blocks():
    s1 = np.array([[0.1, 0.9, 0.5]], np.float32)
    bs, bi = da.merge_top(None, None, s1, np.array([10, 11, 12]), 2)
    assert sorted(bi[0].tolist()) == [11, 12]
    bs, bi = da.merge_top(bs, bi, np.array([[0.7, 0.2]], np.float32), np.array([20, 21]), 2)
    assert sorted(bi[0].tolist()) == [11, 20] and np.allclose(sorted(bs[0].tolist()), [0.7, 0.9])


def test_merge_top_with_fewer_rows_than_m_keeps_them_all():
    bs, bi = da.merge_top(None, None, np.array([[0.3, 0.4]], np.float32), np.array([5, 6]), 10)
    assert bi.shape == (1, 2) and sorted(bi[0].tolist()) == [5, 6]


def test_neighbours_take_the_best_row_per_identity_and_drop_hidden_ones():
    row_ik = np.array(['A', 'A', 'B', 'C', 'D'], object)
    iks, sims = da.neighbours(np.array([[0, 1, 2], [3, 4, 2]]), np.array([[0.5, 0.8, 0.6], [0.9, 0.1, 0.7]]),
                              row_ik, {'C'}, 2)
    assert iks == ['A', 'B'] and np.allclose(sims, [0.8, 0.7])


def test_analog_feats_weight_closer_neighbours_more():
    t = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)       # candidate 0 looks like the best neighbour
    f = da.analog_feats(t, np.array([0.9, 0.3]))
    assert f['dre_analog'][0] > f['dre_analog'][1] and f['dre_sharp'][0] > 0.99
    assert f['dre_nb_tani_top1'].tolist() == [1.0, 0.0] and f['dre_nb_tani_max'].tolist() == [1.0, 1.0]
    assert np.allclose(f['dre_sim_top1'], 0.9) and np.allclose(f['dre_sim_mean'], 0.6)


def test_analog_feats_without_neighbours_are_nan():
    f = da.analog_feats(np.zeros((0, 3), np.float32), np.zeros(0))
    assert all(np.isnan(f[k]).all() and f[k].shape == (3,) for k in da.FEATS)
