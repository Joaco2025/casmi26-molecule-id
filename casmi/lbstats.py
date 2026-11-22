"""Class-weighted leaderboard estimates and their paired (cluster) bootstrap.

A score is sum_k w_k * mean(rr over molecules of class k). LB_V3 is the diagnosis' estimate of the hidden-test mix
(reports/diagnose_test_vs_harness.md); LB_EST is the phase-2 mrr_lb_est."""
import numpy as np

LB_V3 = {'c1': 0.14, 'c2': 0.27, 'c3': 0.59}
LB_EST = {'c1': 0.16, 'c2b': 0.45, 'c3': 0.39}


def weighted_score(rr: dict, cls_of: dict, weights: dict) -> float:
    total = 0.0
    for c, w in weights.items():
        vals = [v for m, v in rr.items() if cls_of.get(m) == c]
        total += w * (float(np.mean(vals)) if vals else 0.0)
    return total


def class_weighted_bootstrap(rr_a: dict, rr_b: dict, cls_of: dict, weights: dict, n: int = 2000, seed: int = 0,
                             clusters: dict = None) -> dict:
    """weighted_score(b) - weighted_score(a) over common molecules with a 95 % percentile CI. Units (clusters, or
    molecules when `clusters` is None) are resampled with replacement; each replicate recomputes the per-class
    means from the resampled molecules."""
    common = sorted(set(rr_a) & set(rr_b))
    if not common:
        return {'diff': 0.0, 'lo': 0.0, 'hi': 0.0}
    classes = sorted(weights)
    d = np.array([rr_b[m] - rr_a[m] for m in common])
    cidx = np.array([classes.index(cls_of[m]) if cls_of.get(m) in weights else -1 for m in common])
    unit = [str(clusters.get(m, m)) if clusters else m for m in common]
    _, inv = np.unique(unit, return_inverse=True)
    n_units, k = inv.max() + 1, len(classes)
    sums = np.zeros((n_units, k))
    cnts = np.zeros((n_units, k))
    ok = cidx >= 0
    np.add.at(sums, (inv[ok], cidx[ok]), d[ok])
    np.add.at(cnts, (inv[ok], cidx[ok]), 1.0)
    w = np.array([weights[c] for c in classes])

    def score(s, c):
        means = np.divide(s, c, out=np.zeros_like(s), where=c > 0)
        return means @ w

    diff = float(score(sums.sum(0), cnts.sum(0)))
    idx = np.random.default_rng(seed).integers(0, n_units, size=(n, n_units))
    reps = np.array([score(sums[i].sum(0), cnts[i].sum(0)) for i in idx])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {'diff': diff, 'lo': float(lo), 'hi': float(hi)}
