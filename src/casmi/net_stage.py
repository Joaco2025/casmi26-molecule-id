"""Leader-safe transductive test-test molecular network as a post-process (the public lineage's "N-1c + D-L1").

The host allows transductive use of the test set (forum threads 752297, 751373). Molecules of the SAME query set (the
Kaggle test, or one harness holdout) whose spectra are analogs vote for each other's answers; only ranks 2..25 move.

Recipe (public notebooks, cell `n035net` L1-1.1.0 and the "D-L1" stage 6c of alexchilton's 0.511; read as a recipe,
only the arithmetic is reproduced here, no table or weight is used):
- one consensus spectrum per (molecule, adduct), adducts [M+H]+ and [M-H]- only: each spectrum divided by its own
  maximum, pooled, peaks at or above precursor - 1.5 dropped, m/z rounded to 0.01 (max per bin), the 120 strongest
  bins kept, sqrt intensities, L2 norm; precursor = median precursor_mz of the spectra;
- edge between two molecules when, in an adduct both have, the modified cosine (tolerance 0.0101 Da, greedy one-to-one
  over direct and precursor-shifted pairs) is >= 0.6 with >= 6 matched peaks; edge cosine = best over the adducts;
- train-library anchors (optional): consensus spectrum of the first 8 library rows of every (identity, adduct); per
  query the 5 best identities with modified cosine >= 0.6 and >= 6 peaks (100 exact checks at most per adduct);
- vote(c) = sum_n w_n sum_{r<=5} p_r T(c, top_r(n)) + sum_a w_a T(c, a): n the neighbours, top_r their current lists,
  p_r = 1/r normalised to sum 1, a the anchor structures, w = cosine^4, halved when the precursor difference is no
  known edit mass, T = Tanimoto of Morgan r2 2048-bit fingerprints;
- order = stable argsort of -(z(-log rank) + lam z(vote)) inside the list, lam 0.35; two steps (the second uses the
  neighbours' step-1 lists as evidence);
- rank 1 is then LOCKED to the input leader, the rest keeps the network order. This is stricter than the lineage,
  where the plain N-1c stage before D-L1 could move rank 1 (shielded only for library_max >= 0.90).

Deviations (documented in reports/lessons/net_stage_2026-11-30.md): the exact modified cosine is casmi.spectra's
(numba, skips the shifted pass when |precursor difference| <= tolerance); the anchors come from our SpectralLibrary
(built from train.parquet, top-64 cleaned peaks per row) instead of the raw train.parquet peaks; invalid peaks are
dropped instead of failing the stage. The prefilter for both the test-test pairs and the anchors is the lineage's
binned fragment / neutral-loss dot product, an exact upper bound of the modified cosine (fragment bins of 0.01 Da
within 1 bin, neutral-loss bins within 2), so it never drops an edge.

Entry point: `apply_stage(sub, test, lib, cfg)` -> (submission, stats); never raises, returns `sub` itself on any
error or when nothing changes.
"""
import time

import numpy as np
import pandas as pd

from casmi.chem import ADDUCT_DELTA
from casmi.fingerprints import morgan_packed, tanimoto_matrix
from casmi.spectra import _modified_cosine

ADDUCTS = ('[M+H]+', '[M-H]-')
TAU = 0.6
MIN_MATCHED = 6
TOL = 0.0101
N_PEAKS = 120
GUARD = 1.5
LAM = 0.35
N_EVIDENCE = 5
STEPS = 2
LIB_K = 5
LIB_TOP_M = 100
LIB_ROWS = 8
OFF_EDIT = 0.5
# edit masses (Da) of the lineage's mass-plausibility rule (common natural-product edits)
EDITS = (2.01565, 14.01565, 15.0109, 15.99491, 18.01056, 28.0313, 30.01056, 31.98983, 33.96103,
         42.01056, 43.98983, 68.0626, 79.95681, 86.00039, 104.02621, 132.04226, 146.03678,
         146.05791, 152.01096, 162.03169, 162.05282, 176.03209, 176.04734)
DEFAULTS = dict(lam=LAM, steps=STEPS, mass=True, anchors=True, tau=TAU, min_matched=MIN_MATCHED, budget_s=1800.0)
_KEY = 10_000_000   # group * _KEY + 0.01-Da bin (bins < 1e7, i.e. m/z < 100,000)


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('net stage time budget exhausted')


# ---------------------------------------------------------------- spectra

def consensus(rows, prec: float, n_peaks: int = N_PEAKS):
    """(mz, amp, prec) of one molecule and adduct from its spectra `rows` [(mz, intensity), ...], or None when no
    peak survives (see module docstring)."""
    ms, ws = [], []
    for mz, it in rows:
        mz = np.asarray(mz, np.float64).ravel()
        it = np.asarray(it, np.float64).ravel()
        n = min(mz.size, it.size)
        mz, it = mz[:n], it[:n]
        ok = np.isfinite(mz) & np.isfinite(it) & (it >= 0)
        mz, it = mz[ok], it[ok]
        if not mz.size:
            continue
        ms.append(mz)
        ws.append(it / max(float(it.max()), 1e-9))
    if not ms:
        return None
    mz, w = np.concatenate(ms), np.concatenate(ws)
    keep = mz < prec - GUARD
    mz, w = mz[keep], w[keep]
    if not mz.size:
        return None
    bins, inv = np.unique(np.round(mz, 2), return_inverse=True)
    mx = np.zeros(bins.size)
    np.maximum.at(mx, inv, w)
    top = np.argsort(-mx, kind='stable')[:n_peaks]          # ties: lower m/z first (bins are sorted)
    b, amp = bins[top], np.sqrt(mx[top])
    amp = amp / max(float(np.linalg.norm(amp)), 1e-12)
    o = np.argsort(b)
    return b[o], amp[o], float(prec)


def build_spectra(test: pd.DataFrame, allowed=None, adducts=ADDUCTS, deadline=None) -> dict:
    """{molecule_id: {adduct: (mz, amp, prec)}} for the network adducts (test-schema rows: molecule_id, adduct,
    precursor_mz, ms2_mzs, ms2_normalized_intensities)."""
    add = test['adduct'].astype(str)
    t = test[add.isin(adducts)]
    out = {}
    for (mid, a), g in t.groupby([t['molecule_id'].astype(str), t['adduct'].astype(str)], sort=True):
        _check(deadline)
        if allowed is not None and mid not in allowed:
            continue
        prec = float(np.median(pd.to_numeric(g['precursor_mz'], errors='coerce').to_numpy(float)))
        if not np.isfinite(prec):
            continue
        s = consensus(zip(g['ms2_mzs'], g['ms2_normalized_intensities']), prec)
        if s is not None:
            out.setdefault(mid, {})[a] = s
    return out


def mcos(a, b, tol: float = TOL):
    """(modified cosine, matched peaks) of two consensus spectra (mz, amp, prec)."""
    s, n = _modified_cosine(np.ascontiguousarray(a[0], np.float64), np.ascontiguousarray(a[1], np.float64),
                            float(a[2]), np.ascontiguousarray(b[0], np.float64), np.ascontiguousarray(b[1], np.float64),
                            float(b[2]), tol)
    return float(s), int(n)


# ---------------------------------------------------------------- prefilter (exact upper bound)

def _flat(specs):
    sizes = np.array([len(s[0]) for s in specs], np.int64)
    ptr = np.zeros(len(specs) + 1, np.int64)
    ptr[1:] = np.cumsum(sizes)
    mz = np.concatenate([np.asarray(s[0], np.float64) for s in specs]) if specs else np.zeros(0)
    amp = np.concatenate([np.asarray(s[1], np.float64) for s in specs]) if specs else np.zeros(0)
    prec = np.array([float(s[2]) for s in specs], np.float64)
    return ptr, mz, amp, prec


def _bins(ptr, mz, prec):
    row = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    frag = np.rint(mz * 100).astype(np.int64)
    loss = np.rint((prec[row] - mz) * 100).astype(np.int64)
    return row, frag, loss


def _matrix(row, bins, amp, offsets, n, width):
    from scipy import sparse
    r = np.concatenate([row] * len(offsets))
    c = np.clip(np.concatenate([bins + o for o in offsets]), 0, width - 1)
    v = np.concatenate([amp] * len(offsets))
    return sparse.csr_matrix((v, (r, c)), shape=(n, width))


class BoundIndex:
    """Reference side of the prefilter: S(q, r) = sum of amplitude products over fragment pairs within 1 bin of
    0.01 Da plus neutral-loss pairs (precursor - m/z) within 2 bins >= modified cosine(q, r) at TOL 0.0101."""

    def __init__(self, ptr, mz, amp, prec, width=None):
        row, frag, loss = _bins(ptr, mz, prec)
        self.width = int(width if width is not None else max(frag.max(initial=0), loss.max(initial=0)) + 4)
        n = len(ptr) - 1
        self.F = _matrix(row, frag, amp, (0,), n, self.width).T.tocsr()
        self.N = _matrix(row, loss, amp, (0,), n, self.width).T.tocsr()

    def scores(self, ptr, mz, amp, prec):
        row, frag, loss = _bins(ptr, mz, prec)
        n = len(ptr) - 1
        QF = _matrix(row, frag, amp, (-1, 0, 1), n, self.width)
        QN = _matrix(row, loss, amp, (-2, -1, 0, 1, 2), n, self.width)
        return (QF @ self.F + QN @ self.N).tocsr()


def _width(*flats):
    w = 0
    for ptr, mz, _, prec in flats:
        if len(mz):
            _, frag, loss = _bins(ptr, mz, prec)
            w = max(w, int(frag.max()), int(loss.max()))
    return w + 4


def bound_matrix(queries, refs):
    """Sparse (len(queries), len(refs)) upper bound of the modified cosine (see BoundIndex)."""
    fq, fr = _flat(queries), _flat(refs)
    return BoundIndex(*fr, width=_width(fq, fr)).scores(*fq)


# ---------------------------------------------------------------- test-test graph

def spectral_graph(spectra: dict, tau: float = TAU, min_matched: int = MIN_MATCHED, deadline=None):
    """(graph {mid: [(neighbour, cosine)]}, deltas {(a, b): (|prec_a - prec_b|, prec_a, prec_b)} with a < b, stats).
    Edge cosine = best over the shared adducts (first adduct in sorted order on ties); the precursor difference is
    the one of that adduct."""
    ids = sorted(spectra)
    best = {}
    checked = 0
    for add in sorted({a for s in spectra.values() for a in s}):
        mids = [m for m in ids if add in spectra[m]]
        if len(mids) < 2:
            continue
        specs = [spectra[m][add] for m in mids]
        S = bound_matrix(specs, specs).tocoo()
        keep = (S.row < S.col) & (S.data >= tau - 1e-9)
        for i, j in sorted(zip(S.row[keep].tolist(), S.col[keep].tolist())):
            _check(deadline)
            a, b = specs[i], specs[j]
            cos, k = mcos(a, b)
            checked += 1
            if k >= min_matched and cos >= tau:
                key = (mids[i], mids[j])
                if key not in best or cos > best[key][0]:
                    best[key] = (cos, abs(a[2] - b[2]), a[2], b[2])
    graph, deltas = {}, {}
    for (x, y), (cos, d, pa, pb) in sorted(best.items()):
        graph.setdefault(x, []).append((y, cos))
        graph.setdefault(y, []).append((x, cos))
        deltas[(x, y)] = (d, pa, pb)
    return graph, deltas, {'edges': len(best), 'pairs_checked': checked}


def edit_plausible(delta: float, prec_a: float, prec_b: float) -> bool:
    tol = max(0.01, 10e-6 * max(prec_a, prec_b))
    delta = abs(delta)
    return delta <= tol or any(abs(delta - e) <= tol for e in EDITS)


# ---------------------------------------------------------------- library anchors

def library_index(lib, exclude_rows=None, exclude_idents=None, max_rows: int = LIB_ROWS, adducts=ADDUCTS,
                  group_chunk: int = 20000, deadline=None) -> dict:
    """Consensus spectra of the first `max_rows` rows (train file order, meta 'src') of every (identity, adduct) of a
    SpectralLibrary-like object (mz, it [sqrt + L2 of clean_peaks], npk, meta with src, ik, smiles, struct_mass,
    adduct). Rows in `exclude_rows` (meta positions) and identities in `exclude_idents` are left out (harness).
    -> {'spectra': {adduct: dict(ptr, mz, amp, prec, ident)}, 'structures': {ident: smiles of the first row},
        'groups': n}."""
    meta = lib.meta
    add = meta['adduct'].astype(str).to_numpy(object)
    ik = meta['ik'].to_numpy(object)
    sel = np.isin(add, list(adducts)) & pd.notna(ik)
    if exclude_rows is not None and len(exclude_rows):
        sel &= ~np.isin(np.arange(len(meta)), np.asarray(exclude_rows, np.int64))
    if exclude_idents:
        sel &= ~pd.Series(ik).isin(set(exclude_idents)).to_numpy()
    rows = np.flatnonzero(sel)
    rows = rows[np.argsort(meta['src'].to_numpy()[rows], kind='stable')]
    codes, uniq = pd.factorize(pd.Series(ik[rows]).astype(str) + '|' + pd.Series(add[rows]), sort=False)
    keep = pd.Series(codes).groupby(codes).cumcount().to_numpy() < max_rows
    rows, codes = rows[keep], codes[keep]
    o = np.argsort(codes, kind='stable')
    rows, codes = rows[o], codes[o]
    n_groups = len(uniq)
    prec_row = meta['struct_mass'].to_numpy(float)[rows] + pd.Series(add[rows]).map(ADDUCT_DELTA).to_numpy(float)
    gprec = pd.Series(prec_row).groupby(codes).median().reindex(range(n_groups)).to_numpy(float)
    G, B, A = [], [], []
    for g0 in range(0, n_groups, group_chunk):
        _check(deadline)
        lo, hi = np.searchsorted(codes, [g0, g0 + group_chunk])
        if hi <= lo:
            continue
        r, g = rows[lo:hi], codes[lo:hi]
        M = np.asarray(lib.mz[r], np.float64)
        W = np.asarray(lib.it[r], np.float64) ** 2                    # clean_peaks stores sqrt intensities
        k = np.asarray(lib.npk[r], np.int64)
        valid = np.arange(M.shape[1])[None, :] < k[:, None]
        W = np.where(valid, W, 0.0)
        W = W / np.maximum(W.max(1), 1e-9)[:, None]
        ok = valid & np.isfinite(M) & (M < gprec[g][:, None] - GUARD)
        gg = np.broadcast_to(g[:, None], M.shape)[ok].astype(np.int64)
        m, w = M[ok], W[ok]
        comb = gg * _KEY + np.rint(np.round(m, 2) * 100).astype(np.int64)
        o = np.lexsort((-w, comb))
        comb, w = comb[o], w[o]
        first = np.ones(comb.size, bool)
        first[1:] = comb[1:] != comb[:-1]
        comb, w = comb[first], w[first]
        ug, ub = comb // _KEY, comb % _KEY
        o = np.lexsort((ub, -w, ug))
        ug, ub, w = ug[o], ub[o], w[o]
        start = np.ones(ug.size, bool)
        start[1:] = ug[1:] != ug[:-1]
        idx = np.arange(ug.size)
        pos = idx - np.maximum.accumulate(np.where(start, idx, 0))
        top = pos < N_PEAKS
        ug, ub, amp = ug[top], ub[top], np.sqrt(w[top])
        norm = np.sqrt(np.bincount(ug - g0, weights=amp * amp, minlength=group_chunk))
        amp = amp / np.maximum(norm[ug - g0], 1e-12)
        o = np.lexsort((ub, ug))
        G.append(ug[o])
        B.append(ub[o])
        A.append(amp[o])
    G = np.concatenate(G) if G else np.zeros(0, np.int64)
    B = np.concatenate(B) if B else np.zeros(0, np.int64)
    A = np.concatenate(A) if A else np.zeros(0)
    counts = np.bincount(G, minlength=n_groups)
    start_all = np.zeros(n_groups + 1, np.int64)
    start_all[1:] = np.cumsum(counts)
    first_row = rows[np.searchsorted(codes, np.arange(n_groups))] if n_groups else np.zeros(0, np.int64)
    gik, gadd = ik[first_row], add[first_row]
    gsmi = meta['smiles'].to_numpy(object)[first_row]
    present = np.flatnonzero(counts > 0)
    spectra = {}
    for a in adducts:
        gs = present[gadd[present] == a]
        sizes = counts[gs]
        ptr = np.zeros(gs.size + 1, np.int64)
        ptr[1:] = np.cumsum(sizes)
        take = np.repeat(start_all[gs] - ptr[:-1], sizes) + np.arange(ptr[-1])
        spectra[a] = dict(ptr=ptr, mz=B[take] / 100.0, amp=A[take], prec=gprec[gs], ident=gik[gs])
    structures = {}
    for x in present:
        if isinstance(gsmi[x], str) and gsmi[x]:
            structures.setdefault(gik[x], gsmi[x])
    return {'spectra': spectra, 'structures': structures, 'groups': int(present.size)}


def library_edges(spectra: dict, lib_spectra: dict, tau: float = TAU, min_matched: int = MIN_MATCHED,
                  top_m: int = LIB_TOP_M, k: int = LIB_K, block: int = 64, deadline=None):
    """({query: [(ident, cosine, |dprec|, query prec, library prec)] best k by (-cosine, ident)}, stats). Best
    cosine per (query, identity) over the adducts (first sorted adduct on ties)."""
    best = {}
    checked = 0
    for add in sorted(lib_spectra):
        lab = lib_spectra[add]
        n = len(lab['prec'])
        qs = sorted(m for m in spectra if add in spectra[m])
        if not n or not qs:
            continue
        qflat = _flat([spectra[q][add] for q in qs])
        lflat = (lab['ptr'], lab['mz'], lab['amp'], lab['prec'])
        bi = BoundIndex(*lflat, width=_width(qflat, lflat))
        for s0 in range(0, len(qs), block):
            _check(deadline)
            blk = qs[s0:s0 + block]
            S = bi.scores(*_flat([spectra[q][add] for q in blk]))
            for i, q in enumerate(blk):
                lo, hi = S.indptr[i], S.indptr[i + 1]
                cols, vals = S.indices[lo:hi], S.data[lo:hi]
                ok = vals >= tau - 1e-9
                cols, vals = cols[ok], vals[ok]
                if cols.size > top_m:
                    o = np.lexsort((cols, -vals))[:top_m]
                    cols = cols[o]
                qs_ = spectra[q][add]
                for j in sorted(int(c) for c in cols):
                    p0, p1 = lab['ptr'][j], lab['ptr'][j + 1]
                    ls = (lab['mz'][p0:p1], lab['amp'][p0:p1], float(lab['prec'][j]))
                    cos, mt = mcos(qs_, ls)
                    checked += 1
                    if mt >= min_matched and cos >= tau:
                        key = (q, lab['ident'][j])
                        if key not in best or cos > best[key][0]:
                            best[key] = (cos, abs(qs_[2] - ls[2]), qs_[2], ls[2])
    per = {}
    for (q, ident), v in best.items():
        per.setdefault(q, []).append((ident,) + v)
    out = {q: sorted(v, key=lambda e: (-e[1], e[0]))[:k] for q, v in per.items()}
    return out, {'anchor_pairs_checked': checked}


# ---------------------------------------------------------------- votes and orders

class FpCache:
    """Packed Morgan r2 2048 (casmi.fingerprints) per SMILES, computed once."""

    def __init__(self):
        self.fp = {}

    def __call__(self, smiles):
        miss = [s for s in dict.fromkeys(smiles) if s not in self.fp]
        if miss:
            self.fp.update(zip(miss, morgan_packed(miss)))
        return np.stack([self.fp[s] for s in smiles]) if smiles else np.zeros((0, 32), np.uint64)


def network_scores(lists: dict, graph: dict, deltas: dict, fp, evidence=None, lib_edges=None, structures=None,
                   mass: bool = True, n_evidence: int = N_EVIDENCE, deadline=None) -> dict:
    """{mid: votes aligned with lists[mid]} for molecules with >= 1 neighbour or anchor and >= 2 candidates."""
    ev = lists if evidence is None else evidence
    lib_edges = lib_edges or {}
    out = {}
    for mid, cands in lists.items():
        _check(deadline)
        nb, an = graph.get(mid, []), lib_edges.get(mid, [])
        if (not nb and not an) or len(cands) < 2:
            continue
        C = fp(list(cands))
        s = np.zeros(len(cands))
        for nbr, cos in nb:
            top = list(ev.get(nbr, []))[:n_evidence]
            if not top:
                continue
            p = 1.0 / np.arange(1, len(top) + 1)
            p /= p.sum()
            w = cos ** 4
            if mass:
                d, pa, pb = deltas[(min(mid, nbr), max(mid, nbr))]
                w *= 1.0 if edit_plausible(d, pa, pb) else OFF_EDIT
            s += w * (p @ tanimoto_matrix(fp(top), C).astype(np.float64))
        for ident, cos, d, qp, lp in an:
            w = cos ** 4
            if mass:
                w *= 1.0 if edit_plausible(d, qp, lp) else OFF_EDIT
            s += w * tanimoto_matrix(fp([structures[ident]]), C)[0].astype(np.float64)
        out[mid] = s
    return out


def rerank(lists: dict, scores: dict, lam: float = LAM) -> dict:
    """z(-log rank) + lam z(vote), stable; lists without votes or with constant votes stay as they are."""
    out = {}
    for mid, cands in lists.items():
        s = scores.get(mid)
        if s is None or len(cands) < 2 or np.ptp(s) <= 1e-12:
            out[mid] = list(cands)
            continue
        base = -np.log(np.arange(1, len(cands) + 1, dtype=float))
        base = (base - base.mean()) / max(float(base.std()), 1e-12)
        net = (s - s.mean()) / max(float(s.std()), 1e-12)
        comb = base + float(lam) * net
        order = sorted(range(len(cands)), key=lambda i: (-comb[i], i))
        out[mid] = [cands[i] for i in order]
    return out


def lock_first(base: dict, arm: dict) -> dict:
    """base[mid][0] at rank 1, the arm order below it."""
    out = {}
    for mid, cands in arm.items():
        cands = list(cands)
        if sorted(base[mid]) != sorted(cands):
            raise ValueError(f'{mid}: base and network lists are not permutations')
        lead = base[mid][0]
        at = cands.index(lead)
        out[mid] = [lead] + cands[:at] + cands[at + 1:]
    return out


def rerank_network(lists: dict, spectra: dict, index=None, lam: float = LAM, steps: int = STEPS, mass: bool = True,
                   tau: float = TAU, min_matched: int = MIN_MATCHED, deadline=None, graph=None, anchors=None):
    """(lists with ranks 2.. reordered, stats). `index` from library_index (None: no anchors). `graph` =
    spectral_graph(...) output and `anchors` = library_edges(...) output can be passed to reuse them."""
    t = time.monotonic()
    if graph is None:
        graph = spectral_graph(spectra, tau, min_matched, deadline)
    graph_, deltas, gstats = graph
    t_graph = time.monotonic() - t
    lib_edges, structures, astats = {}, {}, {}
    t = time.monotonic()
    if index is not None:
        if anchors is None:
            anchors = library_edges(spectra, index['spectra'], tau, min_matched, deadline=deadline)
        lib_edges, astats = anchors
        structures = index['structures']
    t_anchor = time.monotonic() - t
    t = time.monotonic()
    graph_ = {m: v for m, v in graph_.items() if m in lists}
    lib_edges = {m: v for m, v in lib_edges.items() if m in lists}
    fp = FpCache()
    kw = dict(lib_edges=lib_edges, structures=structures, mass=mass, deadline=deadline)
    step = rerank(lists, network_scores(lists, graph_, deltas, fp, None, **kw), lam)
    for _ in range(int(steps) - 1):
        step = rerank(lists, network_scores(lists, graph_, deltas, fp, step, **kw), lam)
    out = lock_first(lists, step)
    stats = dict(molecules=len(lists), with_spectra=sum(m in spectra for m in lists), edges=gstats['edges'],
                 with_edges=sum(1 for m in lists if graph_.get(m)),
                 with_anchors=sum(1 for m in lists if lib_edges.get(m)),
                 anchor_edges=sum(len(v) for v in lib_edges.values()),
                 lists_changed=sum(out[m] != list(lists[m]) for m in lists),
                 leader_changes=sum(out[m][0] != lists[m][0] for m in lists),
                 pairs_checked=gstats['pairs_checked'], **astats,
                 t_graph=round(t_graph, 2), t_anchor=round(t_anchor, 2), t_votes=round(time.monotonic() - t, 2))
    return out, stats


# ---------------------------------------------------------------- stage

def apply_stage(sub: pd.DataFrame, test: pd.DataFrame, lib=None, cfg=None):
    """(submission, stats). Ranks 2..25 of every list reordered by the network; rank 1, the set of candidates and the
    row order are kept. Any error or timeout returns `sub` itself (stats['status'] = 'failed: ...'); so does a run
    that changes nothing. cfg keys: DEFAULTS (lam, steps, mass, anchors, tau, min_matched, budget_s)."""
    t0 = time.monotonic()
    cfg = {**DEFAULTS, **(cfg or {})}
    try:
        deadline = t0 + float(cfg['budget_s'])
        _check(deadline)
        ids = sub['molecule_id'].astype(str).tolist()
        lists = {}
        for mid, field in zip(ids, sub['smiles'].astype(str)):
            cands = field.split(';')
            if mid in lists or not cands or any(not c for c in cands):
                raise ValueError(f'{mid}: repeated id or empty candidate')
            lists[mid] = cands
        spectra = build_spectra(test, set(lists), deadline=deadline)
        t = time.monotonic()
        index = library_index(lib, deadline=deadline) if (lib is not None and cfg['anchors']) else None
        t_index = time.monotonic() - t
        out, stats = rerank_network(lists, spectra, index, lam=float(cfg['lam']), steps=int(cfg['steps']),
                                    mass=bool(cfg['mass']), tau=float(cfg['tau']),
                                    min_matched=int(cfg['min_matched']), deadline=deadline)
        for m in lists:
            if out[m][0] != lists[m][0] or sorted(out[m]) != sorted(lists[m]):
                raise ValueError(f'{m}: leader or candidate set changed')
        stats.update(status='applied', library_groups=index['groups'] if index else 0, t_index=round(t_index, 2),
                     seconds=round(time.monotonic() - t0, 2))
        if not stats['lists_changed']:
            return sub, stats
        new = sub.copy()
        new['smiles'] = [';'.join(out[m]) for m in ids]
        return new, stats
    except Exception as exc:   # noqa: BLE001 - the stage must never cost the submission
        return sub, {'status': f'failed: {type(exc).__name__}: {exc}'[:300],
                     'seconds': round(time.monotonic() - t0, 2)}
