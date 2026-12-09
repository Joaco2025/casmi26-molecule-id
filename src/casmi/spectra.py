"""Peak cleaning, greedy one-to-one (modified) cosine similarity and binned spectrum vectors."""
import numba
import numpy as np

N_FRAG_BINS = 1200
N_LOSS_BINS = 600
N_BINS = N_FRAG_BINS + N_LOSS_BINS
BIN_OFFSET = 0.3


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
def _collect_pairs(mz_a, it_a, mz_b, it_b, shift, tol, pa, pb, pw, k):
    # Pairs (i, j) with |mz_a[i] - (mz_b[j] + shift)| <= tol; both arrays sorted by m/z.
    na, nb = mz_a.size, mz_b.size
    lo = 0
    for i in range(na):
        while lo < nb and mz_b[lo] + shift < mz_a[i] - tol:
            lo += 1
        j = lo
        while j < nb and mz_b[j] + shift <= mz_a[i] + tol:
            pa[k] = i
            pb[k] = j
            pw[k] = it_a[i] * it_b[j]
            k += 1
            j += 1
    return k


@numba.njit(cache=True)
def _count_pairs(mz_a, mz_b, shift, tol):
    # Number of pairs _collect_pairs would emit (lets _greedy_match allocate exactly).
    na, nb = mz_a.size, mz_b.size
    k = 0
    lo = 0
    hi = 0
    for i in range(na):
        while lo < nb and mz_b[lo] + shift < mz_a[i] - tol:
            lo += 1
        if hi < lo:
            hi = lo
        while hi < nb and mz_b[hi] + shift <= mz_a[i] + tol:
            hi += 1
        k += hi - lo
    return k


@numba.njit(cache=True)
def _match_upper_bound(mz_a, it_a, mz_b, it_b, shift, tol):
    """Allocation-free upper bound of _greedy_match: score_ub = sum_i max_j it_a[i]*it_b[j] over the
    direct (+ shifted if |shift| > tol) candidates of a-peak i, same normalisation; matched_ub = number
    of a-peaks with any candidate. One-to-one greedy score <= score_ub and matched <= matched_ub."""
    na, nb = mz_a.size, mz_b.size
    if na == 0 or nb == 0:
        return 0.0, 0
    use_shift = abs(shift) > tol
    total = 0.0
    n = 0
    for i in range(na):
        best = -1.0
        for p in range(2 if use_shift else 1):
            d = shift if p == 1 else 0.0
            j = np.searchsorted(mz_b, mz_a[i] - tol - d - 1e-6)
            while j < nb and mz_b[j] + d < mz_a[i] - tol:   # same comparison as _collect_pairs
                j += 1
            while j < nb and mz_b[j] + d <= mz_a[i] + tol:
                w = it_a[i] * it_b[j]
                if w > best:
                    best = w
                j += 1
        if best >= 0.0:
            total += best
            n += 1
    norm = np.sqrt(np.sum(it_a.astype(np.float64) ** 2) * np.sum(it_b.astype(np.float64) ** 2))
    return (total / norm if norm > 0 else 0.0), n


@numba.njit(cache=True)
def _greedy_match(mz_a, it_a, mz_b, it_b, shift, tol):
    """Greedy one-to-one matching by product weight over direct pairs and, if |shift| > tol,
    pairs shifted by `shift` (= prec_a - prec_b). Normalised like the plain cosine."""
    na, nb = mz_a.size, mz_b.size
    if na == 0 or nb == 0:
        return 0.0, 0
    use_shift = abs(shift) > tol
    cap = _count_pairs(mz_a, mz_b, 0.0, tol)
    if use_shift:
        cap += _count_pairs(mz_a, mz_b, shift, tol)
    if cap == 0:
        return 0.0, 0
    pa = np.empty(cap, np.int64)
    pb = np.empty(cap, np.int64)
    pw = np.empty(cap, np.float64)
    k = _collect_pairs(mz_a, it_a, mz_b, it_b, 0.0, tol, pa, pb, pw, 0)
    if use_shift:
        k = _collect_pairs(mz_a, it_a, mz_b, it_b, shift, tol, pa, pb, pw, k)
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


@numba.njit(cache=True)
def _greedy_cosine(mz_a, it_a, mz_b, it_b, tol):
    return _greedy_match(mz_a, it_a, mz_b, it_b, 0.0, tol)


@numba.njit(cache=True)
def _modified_cosine(mz_a, it_a, prec_a, mz_b, it_b, prec_b, tol):
    return _greedy_match(mz_a, it_a, mz_b, it_b, prec_a - prec_b, tol)


def cosine(mz_a, it_a, mz_b, it_b, tol: float = 0.01):
    s, n = _greedy_cosine(np.asarray(mz_a, np.float64), np.asarray(it_a, np.float64),
                          np.asarray(mz_b, np.float64), np.asarray(it_b, np.float64), tol)
    return float(s), int(n)


def _sorted64(mz, it):
    mz = np.asarray(mz, np.float64).ravel()
    it = np.asarray(it, np.float64).ravel()
    order = np.argsort(mz, kind='stable')
    return mz[order], it[order]


def modified_cosine(mz_a, it_a, prec_a, mz_b, it_b, prec_b, tol: float = 0.01):
    """Cosine that also matches peaks shifted by the precursor difference (analogs).

    Reduces to `cosine` when |prec_a - prec_b| <= tol."""
    mz_a, it_a = _sorted64(mz_a, it_a)
    mz_b, it_b = _sorted64(mz_b, it_b)
    s, n = _modified_cosine(mz_a, it_a, float(prec_a), mz_b, it_b, float(prec_b), tol)
    return float(s), int(n)


def bin_indices(mz, precursor_mz):
    """Fragment bins floor(mz + 0.3) in [1, 1200) and neutral-loss bins floor(prec - mz + 0.3) in
    [1, 600) offset by 1200. Works elementwise on broadcastable arrays; out-of-range bins are -1."""
    mz = np.asarray(mz, np.float64)
    frag = np.floor(mz + BIN_OFFSET)
    loss = np.floor(np.asarray(precursor_mz, np.float64) - mz + BIN_OFFSET)
    frag = np.where((frag >= 1) & (frag < N_FRAG_BINS), frag, -1).astype(np.int64)
    loss = np.where((loss >= 1) & (loss < N_LOSS_BINS), loss + N_FRAG_BINS, -1).astype(np.int64)
    return frag, loss


def binned_from_weights(mz, w, precursor_mz) -> np.ndarray:
    """Bin peaks whose weights are already transformed (e.g. clean_peaks output, already sqrt + L2);
    no further intensity transform. Result is L2-normalised (zero vector stays zero)."""
    mz = np.asarray(mz, np.float64).ravel()
    w = np.asarray(w, np.float64).ravel()
    n = min(mz.size, w.size)
    mz, w = mz[:n], w[:n]
    v = np.zeros(N_BINS, np.float64)
    frag, loss = bin_indices(mz, precursor_mz)
    for idx in (frag, loss):
        ok = idx >= 0
        np.add.at(v, idx[ok], w[ok])
    norm = np.linalg.norm(v)
    if norm > 0:
        v /= norm
    return v.astype(np.float32)


def binned_vector(mz, it, precursor_mz) -> np.ndarray:
    """1800-dim fragment + neutral-loss vector of a raw spectrum: sqrt intensities, L2 (as clean_peaks),
    then binning (see bin_indices) and L2 renormalisation. Do not pass clean_peaks output here (it would
    be square-rooted twice); use binned_from_weights for already-cleaned peaks."""
    mz = np.asarray(mz, np.float64).ravel()
    it = np.asarray(it, np.float64).ravel()
    n = min(mz.size, it.size)
    mz, it = mz[:n], it[:n]
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    w = np.sqrt(it[keep])
    if w.size:
        w /= np.linalg.norm(w)
    return binned_from_weights(mz[keep], w, precursor_mz)


def modified_cosine_bound(mz_a, it_a, prec_a, mz_b, it_b, prec_b, tol: float = 0.01):
    """Upper bound (score, matched) of modified_cosine for the same inputs (see _match_upper_bound)."""
    mz_a, it_a = _sorted64(mz_a, it_a)
    mz_b, it_b = _sorted64(mz_b, it_b)
    s, n = _match_upper_bound(mz_a, it_a, mz_b, it_b, float(prec_a) - float(prec_b), tol)
    return float(s), int(n)


def clean_peaks_raw(mz, it, precursor_mz: float, top_n: int = 256, min_rel: float = 0.002):
    """The filter of clean_peaks (finite, > 0, <= precursor + 2, >= min_rel * max, top_n by intensity), sorted by
    m/z, but raw intensities scaled to sum 1 (no square root): the input of entropy_similarity."""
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
        return np.empty(0, np.float64), np.empty(0, np.float64)
    order = np.argsort(mz)
    mz, it = mz[order], it[order]
    return mz, it / it.sum()


def entropy_weight(p):
    """Entropy weighting of Li et al. (2021, Nat. Methods 18:1524): with spectral entropy S < 3, intensities are
    raised to 0.25 + 0.25 S and renormalised to sum 1; otherwise unchanged."""
    p = np.asarray(p, np.float64)
    if p.size == 0:
        return p
    p = p / p.sum()
    nz = p[p > 0]
    s = float(-(nz * np.log(nz)).sum())
    if s < 3.0:
        p = p ** (0.25 + 0.25 * s)
        p = p / p.sum()
    return p


@numba.njit(cache=False)
def _entropy_match(mz_a, p_a, mz_b, p_b, tol):
    """Entropy similarity of two spectra whose intensities sum to 1: one-to-one greedy matching (largest product
    first) within tol, each matched pair adds ((a+b) ln(a+b) - a ln a - b ln b) / (2 ln 2); unmatched peaks add 0.
    Equals 1 - (2 S(M) - S(A) - S(B)) / ln 4 when the matching is the peak merge."""
    na, nb = mz_a.size, mz_b.size
    if na == 0 or nb == 0:
        return 0.0, 0
    cap = _count_pairs(mz_a, mz_b, 0.0, tol)
    if cap == 0:
        return 0.0, 0
    pa = np.empty(cap, np.int64)
    pb = np.empty(cap, np.int64)
    pw = np.empty(cap, np.float64)
    k = _collect_pairs(mz_a, p_a, mz_b, p_b, 0.0, tol, pa, pb, pw, 0)
    order = np.argsort(-pw[:k])
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    total = 0.0
    matched = 0
    for t in range(k):
        q = order[t]
        i, j = pa[q], pb[q]
        if not used_a[i] and not used_b[j]:
            used_a[i] = True
            used_b[j] = True
            a, b = p_a[i], p_b[j]
            if a > 0 and b > 0:
                total += (a + b) * np.log(a + b) - a * np.log(a) - b * np.log(b)
            matched += 1
    return total / (2.0 * np.log(2.0)), matched


def entropy_similarity(mz_a, it_a, mz_b, it_b, tol: float = 0.01, weighted: bool = True):
    """(similarity, matched peaks) of two spectra (m/z any order, intensities >= 0, any scale): intensities scaled
    to sum 1, entropy-weighted when `weighted`, then _entropy_match."""
    mz_a, it_a = _sorted64(mz_a, it_a)
    mz_b, it_b = _sorted64(mz_b, it_b)
    if mz_a.size == 0 or mz_b.size == 0 or it_a.sum() <= 0 or it_b.sum() <= 0:
        return 0.0, 0
    pa = entropy_weight(it_a) if weighted else it_a / it_a.sum()
    pb = entropy_weight(it_b) if weighted else it_b / it_b.sum()
    s, n = _entropy_match(mz_a, pa, mz_b, pb, tol)
    return float(s), int(n)
