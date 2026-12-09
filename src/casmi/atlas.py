"""ICEBERG PubChem atlas (iceberg-ms.mit.edu): predicted MS/MS of PubChem structures, 20 collision energies per
structure, adducts [M+H]+ and [M-H]- only. External resource approved by the user on 2026-11-24 (host approval:
forum thread 745134; data/external/SOURCES.md). This module only parses responses and scores a query spectrum
against a prediction; the network code is scripts/atlas_fetch.py."""
import json
import math

import numpy as np

MODE_ADDUCT = {'positive': '[M+H]+', 'negative': '[M-H]-'}


def parse_response(text, min_inten: float = 0.001):
    """Compact prediction from a /api/query_smiles JSON body: {'precursor_mz', 'inchikey', 'ces' (k,) int32 sorted,
    'mz' float32, 'inten' float32, 'ce_idx' uint8 (index into ces)}; peaks with the same m/z at one energy are
    summed (the atlas lists one row per fragment), then peaks below `min_inten` dropped. None without spectra."""
    try:
        d = json.loads(text)
        specs = d.get('pred_spectra') or []
    except (ValueError, AttributeError):
        return None
    by_ce = {}
    for s in specs:
        acc = by_ce.setdefault(int(round(float(s['collision_energy_ev']))), {})
        for p in s.get('peaks') or []:
            acc[float(p[0])] = acc.get(float(p[0]), 0.0) + float(p[1])
    if not by_ce:
        return None
    ces = sorted(by_ce)
    mz, inten, idx = [], [], []
    for i, ce in enumerate(ces):
        for m in sorted(by_ce[ce]):
            if by_ce[ce][m] >= min_inten:
                mz.append(m)
                inten.append(by_ce[ce][m])
                idx.append(i)
    return {'precursor_mz': float(d.get('precursor_mz') or float('nan')), 'inchikey': d.get('inchikey'),
            'ces': np.asarray(ces, np.int32), 'mz': np.asarray(mz, np.float32), 'inten': np.asarray(inten, np.float32),
            'ce_idx': np.asarray(idx, np.uint8)}


def energy(pred: dict, i: int):
    """(mz, inten) of the i-th predicted energy."""
    k = pred['ce_idx'] == i
    return pred['mz'][k].astype(np.float64), pred['inten'][k].astype(np.float64)


def spectrum_at(pred: dict, ces):
    """Sum of the predicted spectra at the energies nearest to each value of `ces` (a merged acquisition lists
    several): (mz, inten), duplicates not merged (the binning does it)."""
    pick = sorted({int(np.argmin(np.abs(pred['ces'] - float(c)))) for c in ces})
    parts = [energy(pred, i) for i in pick]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def sparse_bins(mz, inten, precursor_mz: float, width: float):
    """(sorted unique integer bins, summed intensities) of the peaks below precursor - 1 (m/z rounded to `width`)."""
    mz, inten = np.asarray(mz, np.float64), np.asarray(inten, np.float64)
    keep = np.isfinite(mz) & np.isfinite(inten) & (inten > 0)
    if precursor_mz is not None and np.isfinite(precursor_mz):
        keep &= mz < precursor_mz - 1.0
    if not keep.any():
        return np.zeros(0, np.int64), np.zeros(0)
    keys, inv = np.unique(np.round(mz[keep] / width).astype(np.int64), return_inverse=True)
    return keys, np.bincount(inv, weights=inten[keep], minlength=len(keys))


def _aligned(a, b):
    keys = np.union1d(a[0], b[0])
    x, y = np.zeros(len(keys)), np.zeros(len(keys))
    x[np.searchsorted(keys, a[0])] = a[1]
    y[np.searchsorted(keys, b[0])] = b[1]
    return x, y


def entropy_similarity(a, b) -> float:
    """Spectral-entropy similarity of two sparse spectra (keys, values): 1 identical, 0 disjoint or empty."""
    if a[1].sum() <= 0 or b[1].sum() <= 0:
        return 0.0
    x, y = _aligned(a, b)
    p, q = x / x.sum(), y / y.sum()

    def h(v):
        v = v[v > 0]
        return float(-(v * np.log(v)).sum())
    return float(1.0 - (2 * h((p + q) / 2) - h(p) - h(q)) / math.log(4))


def cosine_sqrt(a, b) -> float:
    if a[1].sum() <= 0 or b[1].sum() <= 0:
        return 0.0
    x, y = _aligned(a, b)
    x, y = np.sqrt(x), np.sqrt(y)
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / den) if den > 0 else 0.0


def score_query(q_mz, q_inten, q_precursor, q_ces, pred: dict, width: float = 0.1):
    """(entropy similarity, sqrt cosine) of one query spectrum against a prediction. With collision energies the
    prediction is the sum of the nearest predicted energies; without them, the best single predicted energy."""
    q = sparse_bins(q_mz, q_inten, q_precursor, width)
    if not len(q[0]):
        return 0.0, 0.0
    ces = [c for c in (q_ces if q_ces is not None else []) if c is not None and np.isfinite(c) and c > 0]
    if ces:
        p = sparse_bins(*spectrum_at(pred, ces), pred['precursor_mz'], width)
        return entropy_similarity(q, p), cosine_sqrt(q, p)
    best = (0.0, 0.0)
    for i in range(len(pred['ces'])):
        p = sparse_bins(*energy(pred, i), pred['precursor_mz'], width)
        e = entropy_similarity(q, p)
        if e > best[0]:
            best = (e, cosine_sqrt(q, p))
    return best


def _instrument_family(name) -> str:
    s = str(name).upper() if name is not None else ''
    if 'TOF' in s:
        return 'qtof'
    if 'ORBITRAP' in s or 'FT' in s:
        return 'orbitrap'
    return 'other'


def molecule_tags(instrument_types, adducts, ces) -> dict:
    """Tags of one molecule's query spectra, to break a result down: instrument family (qtof / orbitrap / other, or
    mixed), whether its adducts are the two the atlas predicts (atlas / partly / other) and whether any collision
    energy is known."""
    fam = {_instrument_family(i) for i in instrument_types}
    ok = [a in MODE_ADDUCT.values() for a in adducts]
    known = False
    for c in ces:
        try:
            known = known or math.isfinite(float(c))
        except (TypeError, ValueError):
            pass
    return {'inst': fam.pop() if len(fam) == 1 else 'mixed',
            'adduct': 'atlas' if ok and all(ok) else 'partly' if any(ok) else 'other',
            'ce': 'known' if known else 'unknown'}


def fuse(base, sig, in_set, lam: float) -> np.ndarray:
    """base + lam * signal on one molecule's rows, both standardised on the rows of `in_set` (the candidates whose
    prediction was requested). Rows outside the set, and rows without a prediction, get no signal term, so every row
    stays on the same scale and the list can be re-ordered as a whole (the base need not rank the set first)."""
    base, sig, in_set = np.asarray(base, float), np.asarray(sig, float), np.asarray(in_set, bool)
    b = base[in_set]
    sd = b.std() if len(b) else 0.0
    out = (base - b.mean()) / sd if sd > 0 else np.zeros(len(base))
    ok = in_set & np.isfinite(sig)
    if ok.sum() >= 2 and sig[ok].std() > 0:
        out[ok] += lam * (sig[ok] - sig[ok].mean()) / sig[ok].std()
    return out


def fuse_slots(base, sig, in_set, lam: float) -> np.ndarray:
    """Row order (best first) where only the rows of `in_set` that have a prediction are re-ranked, by
    z(base) + lam * z(signal) among themselves, inside the positions they hold in the base order. A row without a
    prediction (not in the atlas, or withheld by its authors) keeps its base position: no evidence, no movement."""
    base, sig, in_set = np.asarray(base, float), np.asarray(sig, float), np.asarray(in_set, bool)
    order = np.argsort(-base, kind='stable')
    cov = in_set & np.isfinite(sig)
    if cov.sum() < 2:
        return order

    def z(x):
        return (x - x.mean()) / x.std() if x.std() > 0 else np.zeros(len(x))
    slots = np.flatnonzero(cov[order])
    rows = order[slots]                                       # covered rows, in base order
    out = order.copy()
    out[slots] = rows[np.argsort(-(z(base[rows]) + lam * z(sig[rows])), kind='stable')]
    return out
