"""Pure functions of scripts/mass_leak_audit.py (provenance leak in mass_err_ppm)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import mass_leak_audit as ml  # noqa: E402


def _frame():
    return pd.DataFrame({
        'variant': ['a'] * 6 + ['b'] * 2, 'seed': 0,
        'molecule_id': ['m1'] * 5 + ['m2'] + ['m1'] * 2,
        'formula': ['C6H6', 'C6H6', 'C6H6', 'C7H8', '', 'C6H6', 'C6H6', 'C6H6'],
        'mass_err_ppm': [1.234561, 1.234563, 1.234563, 2.5, np.nan, 3.0, -0.004, 0.0004]})


def test_formula_groups_split_by_molecule_and_formula_and_skip_missing():
    gid = ml.formula_groups(_frame())
    assert gid[0] == gid[1] == gid[2] and gid[3] != gid[0]
    assert gid[4] == -1                                  # no formula / NaN mass error
    assert gid[5] not in (gid[0], gid[3])                # other molecule
    assert gid[6] == gid[7] and gid[6] != gid[0]         # other variant


def test_sanitize_one_rounded_value_per_group():
    df = _frame()
    x = ml.sanitize_mass_err(df['mass_err_ppm'].to_numpy(float), ml.formula_groups(df))
    assert x[0] == x[1] == x[2] == 1.23
    assert x[3] == 2.5 and np.isnan(x[4]) and x[5] == 3.0
    assert x[6] == x[7] == 0.0                           # median -0.0018 -> -0.00 == 0.0
    # rows with a mass error but no formula are rounded on their own
    y = ml.sanitize_mass_err(np.array([1.23456, 7.0]), np.array([-1, 0]))
    assert y[0] == 1.23 and y[1] == 7.0


def test_permute_in_groups_keeps_group_multisets_and_leaves_others():
    rng = np.random.default_rng(0)
    gid = np.array([0, 0, 0, 1, -1, 1, 2])
    x = np.array([1.0, 2.0, 3.0, 10.0, 99.0, 20.0, 5.0])
    seen = set()
    for _ in range(30):
        p = ml.permute_in_groups(x, gid, rng)
        assert sorted(p[[0, 1, 2]]) == [1.0, 2.0, 3.0] and sorted(p[[3, 5]]) == [10.0, 20.0]
        assert p[4] == 99.0 and p[6] == 5.0
        seen.add(tuple(p[[0, 1, 2]]))
    assert len(seen) > 1


def test_group_deviation_and_minority():
    df = _frame()
    gid = ml.formula_groups(df)
    d = ml.group_deviation(df['mass_err_ppm'].to_numpy(float), gid)
    assert abs(d[0] - (1.234561 - 1.234563)) < 1e-12 and d[1] == 0.0 and d[3] == 0.0
    assert np.isnan(d[4])
    m = ml.minority(df['mass_err_ppm'].to_numpy(float), gid)
    assert m.tolist()[:4] == [1.0, 0.0, 0.0, 0.0]        # 1 of 3 holds the value -> minority
    assert m[6] == 0.0 and m[7] == 0.0                   # 1 of 2: a tie is not a minority
    assert np.isnan(m[4])


def test_auc_rank_based_with_ties_and_degenerate():
    assert ml.auc([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1]) == 1.0
    assert ml.auc([0.4, 0.3, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert ml.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert abs(ml.auc([0, 1, 1, 0], [0, 1, 0, 1]) - 0.5) < 1e-12
    assert np.isnan(ml.auc([1, 2], [1, 1]))
    assert ml.auc([np.nan, 0.2, 0.9], [1, 0, 1]) == 1.0  # NaN rows dropped


def test_straddle_counts_intervals_split_by_threshold():
    lo = np.array([0.0, 0.5, 2.0])
    hi = np.array([1.0, 0.6, 2.0])                       # third is degenerate (one value): never split
    c = ml.straddle_counts(np.array([0.55, 0.0, 1.0, 2.0, -1.0]), lo, hi)
    assert c.tolist() == [2, 1, 0, 0, 0]                 # lightgbm: x <= t goes left, so lo <= t < hi splits


def test_threshold_bins_and_close_pairs():
    t = np.array([-0.0004, 0.0005, 0.003, 0.5, 0.505, 7.0])
    g = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    b = ml.threshold_bins(t, g, edges=(0.001, 0.01, 1.0))
    assert b['abs<0.001']['n'] == 2 and b['abs<0.001']['gain'] == 3.0
    assert b['abs<0.01']['n'] == 1 and b['abs<1']['n'] == 2 and b['abs>=1']['n'] == 1
    cp = ml.close_pairs(t, g, gap=0.01)
    assert cp['n_pairs'] == 3                            # (-0.0004, 0.0005), (0.0005, 0.003), (0.5, 0.505)


def test_leader_changes_by_identity():
    a = pd.DataFrame({'k': ['x', 'x', 'y', 'y'], 'ident': ['A', 'B', 'C', 'D'], 's1': [2, 1, 1, 2], 's2': [1, 2, 1, 2]})
    assert ml.leader_changes(a, 'k', 's1', 's2') == {'x': True, 'y': False}


def test_inference_clean_frame_matches_export_sanitize():
    import infer_massclean as im
    df = _frame()
    exp = ml.sanitize_mass_err(df['mass_err_ppm'].to_numpy(float), ml.formula_groups(df))
    for (_, _), g in df.groupby(['variant', 'molecule_id'], sort=False):
        one = g.drop(columns=['variant', 'seed', 'molecule_id'])      # inference frames: one molecule, no keys
        got = im.clean_frame(one)['mass_err_ppm'].to_numpy(float)
        assert np.allclose(got, exp[g.index.to_numpy()], equal_nan=True, rtol=0, atol=0)
    assert im.clean_frame(df.iloc[0:0]).empty
    assert df['mass_err_ppm'].iat[0] == 1.234561                     # input untouched


def test_tiny_deviation_indicator_scale_aware():
    x = np.array([100.0, 100.00001, 100.0, 0.5, 0.6, 0.5])
    gid = np.array([0, 0, 0, 1, 1, 1])
    t = ml.tiny_deviation(x, gid, rel=1e-6)
    assert t.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]  # 1e-5 on 100 is tiny; 0.1 on 0.5 is not
