import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import virtual_tier_gates as vg  # noqa: E402
import virtual_tier_rank as vr  # noqa: E402


def _g():
    return pd.DataFrame({'lib_max': [0.0, 0.5, 0.7, 0.9], 'z12': [0.1, 0.7, 1.5, 3.0],
                         'coco_top5': [True, False, True, False], 'n_spectra': [1.0, 2.0, 3.0, 1.0],
                         'any_neg': [False, True, False, None]})


def test_bins_partition():
    b = vg.bins(_g())
    assert list(b['lib_none']) == [True, False, False, False]
    assert list(b['lib_lt0.6']) == [False, True, False, False]
    assert list(b['lib_ge0.8']) == [False, False, False, True]
    assert list(b['z_ge2']) == [False, False, False, True]
    assert list(b['lineage']) == [False, True, False, True]          # lib >= 0.8 or a negative spectrum
    assert (b['lineage'] ^ b['not_lineage']).all()
    for fam in (('lib_none', 'lib_lt0.6', 'lib_0.6_0.8', 'lib_ge0.8'), ('z_lt0.5', 'z_0.5_1', 'z_1_2', 'z_ge2')):
        assert (sum(b[k].astype(int) for k in fam) == 1).all()


def test_gated_and_mask():
    base, pol = np.array([1.0, 0.5, 0.0, 0.2]), np.array([0.5, 1.0, 0.5, 0.2])
    m = vg.gate_mask(_g(), 0.8, 2.0)
    assert list(m) == [True, True, True, False]
    assert list(vg.gated(base, pol, m)) == [0.5, 1.0, 0.5, 0.2]
    assert list(vg.gate_mask(_g(), 2.0, np.inf)) == [True] * 4
    assert list(vg.gate_mask(_g(), 2.0, np.inf, no_coco=True)) == [False, True, False, True]


def test_parse_fixed_gates():
    got = vg.parse_fixed('free@2.0@1.5@1;margin_1.0_1.0@2.0@inf@0')
    assert got == [('free', 2.0, 1.5, True), ('margin_1.0_1.0', 2.0, np.inf, False)]
    assert vg.parse_fixed('') == []


def test_meets_rule():
    ok = {'v31:c3': {'lo': 0.01, 'hi': 0.03}, 'v31:c1': {'lo': -0.002, 'hi': 0.001}, 'v2h:c2': {'lo': -0.001, 'hi': 0.0}}
    assert vg.meets_rule(ok)
    bad = dict(ok, **{'v2h:c2': {'lo': -0.003, 'hi': -0.001}})
    assert not vg.meets_rule(bad)
    none_up = {'v31:c3': {'lo': -0.01, 'hi': 0.03}, 'v31:c1': {'lo': 0.0, 'hi': 0.0}}
    assert not vg.meets_rule(none_up)


def test_gate_inputs_and_lock1_margin_policy():
    x = vr.gate_inputs(['a', 'a', 'b', 'c'], [3.0, 2.5, 1.0, 0.0], [0.0, 0.9, 0.2, 0.0], [0, 0, 1, 0])
    assert x['lib_max'] == 0.9 and x['coco_top5'] is True
    sd = np.std([3.0, 2.5, 1.0, 0.0])
    assert abs(x['z12'] - (3.0 - 1.0) / sd) < 1e-9                  # rank 2 is the next distinct identity
    p = vr.policies()
    assert p['lock1_m0.5'] == dict(start=2, max_tier=10, margin=0.5, z=True)
    # rank 1 locked even if the tier row is far better; it then needs the margin over the row it displaces
    assert vr.merge_lists(['b1', 'b2'], [0.0, -1.0], ['t'], [5.0], start=2, margin=0.5) == ['b1', 't', 'b2']
