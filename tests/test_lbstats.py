import numpy as np

from casmi.lbstats import LB_V3, class_weighted_bootstrap, weighted_score


def test_weighted_score_is_weighted_class_mean():
    rr = {'a': 1.0, 'b': 0.0, 'c': 0.5, 'd': 0.25}
    cls = {'a': 'c1', 'b': 'c1', 'c': 'c3', 'd': 'c2'}
    assert abs(weighted_score(rr, cls, {'c1': 0.5, 'c3': 0.5}) - (0.5 * 0.5 + 0.5 * 0.5)) < 1e-12
    assert set(LB_V3) == {'c1', 'c2', 'c3'} and abs(sum(LB_V3.values()) - 1.0) < 1e-9


def test_class_weighted_bootstrap_diff_and_ci():
    keys = [f'm{i}' for i in range(200)]
    cls = {k: ('c3' if i % 2 else 'c1') for i, k in enumerate(keys)}
    a = {k: 0.0 for k in keys}
    b = {k: (0.2 if cls[k] == 'c3' else 0.0) for k in keys}
    out = class_weighted_bootstrap(a, b, cls, {'c1': 0.5, 'c3': 0.5}, n=200)
    assert abs(out['diff'] - 0.1) < 1e-9
    assert out['lo'] - 1e-9 <= 0.1 <= out['hi'] + 1e-9
    clusters = {k: k[:2] for k in keys}   # few big clusters -> wider CI, same point estimate
    out2 = class_weighted_bootstrap(a, b, cls, {'c1': 0.5, 'c3': 0.5}, n=200, clusters=clusters)
    assert abs(out2['diff'] - 0.1) < 1e-9
    rng = np.random.default_rng(0)
    noisy = {k: (rng.random() if cls[k] == 'c3' else 0.0) for k in keys}
    o3 = class_weighted_bootstrap(a, noisy, cls, {'c1': 0.5, 'c3': 0.5}, n=300)
    assert o3['lo'] < o3['diff'] < o3['hi']
