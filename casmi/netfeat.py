"""Transductive test-test network features (allowed per the competition forum, thread 752297).

Query molecules of the SAME query set (the Kaggle test, or one holdout simulating it) whose spectra are similar
(modified cosine >= threshold with >= min_matched peaks, same ionization mode) are neighbours. Each candidate of a
molecule is scored against its neighbours' current top candidates (rule order: `first` + frame, as
`ranker.assemble`): structurally similar compounds give similar spectra, so a candidate close to what the
neighbours are confidently identified as gets support. No label is used anywhere.

Entry point for inference and for the LTR dataset: `query_set_features(queries, frames)`, where `frames` maps each
molecule_id to its rule output `(first, frame)` from `ranker.candidate_frame` (frame.attrs['fps'], optional fp_row).
"""
import numba
import numpy as np
import pandas as pd

from .fingerprints import morgan_packed, tanimoto_matrix
from .metric import identity
from .ranker import SHORTLIST
from .spectra import _modified_cosine, clean_peaks

THRESHOLD = 0.6
MIN_MATCHED = 4          # as AnalogIndex.query
TOL = 0.01
MAX_NEIGHBOURS = 10
N_TOP = 3
NET_BASE = ['net_n', 'net_mcos_max', 'net_t1_max', 'net_t3_max', 'net_vote', 'net_conf_t1']
NET_FEATURES = NET_BASE + ['net_t1_max_rel', 'net_vote_rel']   # *_rel from ltr.add_relative


@numba.njit(parallel=True, cache=True)
def _best_by_spectrum(mz, it, ptr, prec, mode, mol, n_mol, tol, min_matched):
    """best[i, m] = max modified cosine of spectrum i with any spectrum j > i of molecule m (same mode, other
    molecule, >= min_matched matched peaks); -1 when none."""
    n = prec.size
    best = np.full((n, n_mol), -1.0, np.float32)
    for i in numba.prange(n):
        a0, a1 = ptr[i], ptr[i + 1]
        for j in range(i + 1, n):
            if mol[j] == mol[i] or mode[j] != mode[i]:
                continue
            b0, b1 = ptr[j], ptr[j + 1]
            s, k = _modified_cosine(mz[a0:a1], it[a0:a1], prec[i], mz[b0:b1], it[b0:b1], prec[j], tol)
            if k >= min_matched and s > best[i, mol[j]]:
                best[i, mol[j]] = s
    return best


def spectral_network(queries: pd.DataFrame, threshold: float = THRESHOLD, min_matched: int = MIN_MATCHED,
                     tol: float = TOL, max_neighbours: int = MAX_NEIGHBOURS) -> dict:
    """{molecule_id: [(neighbour_id, mcos), ...]} sorted by mcos (desc), at most `max_neighbours`; every molecule of
    `queries` is a key (possibly with []). Molecule similarity = best pair of its clean_peaks spectra."""
    mids = list(dict.fromkeys(queries['molecule_id']))
    mol_idx = {m: i for i, m in enumerate(mids)}
    mzs, its, precs, modes, mols = [], [], [], [], []
    for m, a, b, p, mode in zip(queries['molecule_id'], queries['ms2_mzs'], queries['ms2_normalized_intensities'],
                                queries['precursor_mz'], queries['ionization_mode']):
        if p is None or not np.isfinite(p):
            continue
        cm, ci = clean_peaks(a, b, float(p))
        if cm.size == 0:
            continue
        mzs.append(cm.astype(np.float64))
        its.append(ci.astype(np.float64))
        precs.append(float(p))
        modes.append(0 if mode == 'positive' else 1)
        mols.append(mol_idx[m])
    out = {m: [] for m in mids}
    if len(precs) < 2:
        return out
    ptr = np.zeros(len(precs) + 1, np.int64)
    ptr[1:] = np.cumsum([x.size for x in mzs])
    best = _best_by_spectrum(np.concatenate(mzs), np.concatenate(its), ptr, np.array(precs), np.array(modes, np.int64),
                             np.array(mols, np.int64), len(mids), float(tol), int(min_matched))
    mol_arr = np.array(mols)
    sim = np.full((len(mids), len(mids)), -1.0, np.float32)
    np.maximum.at(sim, mol_arr, best)        # rows: molecule of spectrum i
    sim = np.maximum(sim, sim.T)
    np.fill_diagonal(sim, -1.0)
    for i, m in enumerate(mids):
        js = np.flatnonzero(sim[i] >= threshold)
        js = js[np.argsort(-sim[i, js], kind='stable')][:max_neighbours]
        out[m] = [(mids[j], float(sim[i, j])) for j in js]
    return out


def net_features(cand_fps: dict, tops: dict, conf: dict, network: dict, n_top: int = N_TOP) -> dict:
    """Per molecule, a dict of NET_BASE arrays aligned with cand_fps[mid] (n, 32):
    net_n (neighbours), net_mcos_max, net_t1_max = max_j T(c, top1_j), net_t3_max = max_j max_{r<n_top} T(c, top_r_j),
    net_vote = sum_j mcos_j T(c, top1_j), net_conf_t1 = max_j conf_j T(c, top1_j). `tops[j]` (m, 32) are the
    neighbour's top candidates in order; `conf[j]` its confidence (best library cosine). No neighbour -> zeros."""
    out = {}
    for mid, fps in cand_fps.items():
        n = len(fps)
        f = {c: np.zeros(n) for c in NET_BASE}
        neigh = [(j, s) for j, s in network.get(mid, []) if j in tops and len(tops[j])]
        if neigh and n:
            f['net_n'][:] = len(neigh)
            f['net_mcos_max'][:] = max(s for _, s in neigh)
            for j, s in neigh:
                t = tanimoto_matrix(np.ascontiguousarray(tops[j][:n_top]), fps).astype(float)   # (<=n_top, n)
                t1 = t[0]
                f['net_t1_max'] = np.maximum(f['net_t1_max'], t1)
                f['net_t3_max'] = np.maximum(f['net_t3_max'], t.max(0))
                f['net_vote'] += s * t1
                f['net_conf_t1'] = np.maximum(f['net_conf_t1'], float(conf.get(j, 0.0)) * t1)
        out[mid] = f
    return out


def _cand_fps(frame: pd.DataFrame) -> np.ndarray:
    fps = frame.attrs['fps']
    if 'fp_row' in frame.columns:
        return np.ascontiguousarray(fps[frame['fp_row'].to_numpy()])
    if len(fps) != len(frame):
        raise ValueError(f'frame has {len(frame)} rows but attrs["fps"] has {len(fps)}')
    return np.ascontiguousarray(fps)


def top_prefix(first: list, ordered: list, n_top: int = N_TOP) -> list:
    """assemble(first, ordered)[:n_top] without canonicalising the whole shortlist: stops after n_top outputs."""
    out, seen = [], set()
    for smi in (list(first) + list(ordered))[:SHORTLIST]:
        key = identity(smi)
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(smi)
        if len(out) == n_top:
            break
    return out


def top_fps(first: list, frame: pd.DataFrame, n_top: int = N_TOP) -> np.ndarray:
    """Packed Morgan of the molecule's first n_top rule outputs (`first` prefix, then the frame order)."""
    top = top_prefix(first, frame['smiles'].head(SHORTLIST).tolist(), n_top)
    return morgan_packed(top) if top else np.zeros((0, 32), np.uint64)


def query_set_features(queries: pd.DataFrame, frames: dict, threshold: float = THRESHOLD,
                       min_matched: int = MIN_MATCHED, n_top: int = N_TOP, network: dict = None) -> dict:
    """{molecule_id: DataFrame[NET_BASE]} row-aligned with frames[mid][1]. `frames`: {mid: (first, frame)} of the
    whole query set; `queries`: its spectra rows (molecule_id, ms2_mzs, ms2_normalized_intensities, precursor_mz,
    ionization_mode). `network` (from spectral_network) can be passed to reuse it."""
    if network is None:
        network = spectral_network(queries[queries['molecule_id'].isin(set(frames))], threshold, min_matched)
    tops = {m: top_fps(first, fr, n_top) for m, (first, fr) in frames.items()}
    conf = {m: float(fr['lib_cos'].max()) if len(fr) else 0.0 for m, (_, fr) in frames.items()}
    feats = net_features({m: _cand_fps(fr) for m, (_, fr) in frames.items()}, tops, conf, network, n_top)
    return {m: pd.DataFrame(feats[m], columns=NET_BASE) for m in frames}
