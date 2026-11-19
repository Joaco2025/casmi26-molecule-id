"""Peak cleaning and greedy one-to-one cosine similarity."""
import numba
import numpy as np


def clean_peaks(mz, it, precursor_mz: float, top_n: int = 64, min_rel: float = 0.01):
    mz = np.asarray(mz, dtype=np.float64).ravel()
    it = np.asarray(it, dtype=np.float64).ravel()
    n = min(mz.size, it.size)
    mz, it = mz[:n], it[:n]
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz <= precursor_mz + 2.0)
    mz, it = mz[keep], it[keep]
    if mz.size:
        keep = it >= min_rel * it.max()
        mz, it = mz[keep], it[keep]
    if mz.size > top_n:
        top = np.argsort(it)[-top_n:]
        mz, it = mz[top], it[top]
    if mz.size == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    order = np.argsort(mz)
    mz, it = mz[order], np.sqrt(it[order])
    it /= np.linalg.norm(it)
    return mz.astype(np.float32), it.astype(np.float32)


@numba.njit(cache=True)
def _greedy_cosine(mz_a, it_a, mz_b, it_b, tol):
    na, nb = mz_a.size, mz_b.size
    if na == 0 or nb == 0:
        return 0.0, 0
    cap = na * nb
    pa = np.empty(cap, np.int64)
    pb = np.empty(cap, np.int64)
    pw = np.empty(cap, np.float64)
    k = 0
    lo = 0
    for i in range(na):
        while lo < nb and mz_b[lo] < mz_a[i] - tol:
            lo += 1
        j = lo
        while j < nb and mz_b[j] <= mz_a[i] + tol:
            pa[k] = i
            pb[k] = j
            pw[k] = it_a[i] * it_b[j]
            k += 1
            j += 1
    if k == 0:
        return 0.0, 0
    order = np.argsort(-pw[:k])
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    score = 0.0
    matched = 0
    for t in range(k):
        q = order[t]
        if not used_a[pa[q]] and not used_b[pb[q]]:
            used_a[pa[q]] = True
            used_b[pb[q]] = True
            score += pw[q]
            matched += 1
    norm = np.sqrt(np.sum(it_a.astype(np.float64) ** 2) * np.sum(it_b.astype(np.float64) ** 2))
    return (score / norm if norm > 0 else 0.0), matched


def cosine(mz_a, it_a, mz_b, it_b, tol: float = 0.01):
    s, n = _greedy_cosine(np.asarray(mz_a, np.float64), np.asarray(it_a, np.float64),
                          np.asarray(mz_b, np.float64), np.asarray(it_b, np.float64), tol)
    return float(s), int(n)
