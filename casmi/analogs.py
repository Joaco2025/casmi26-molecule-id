"""Consensus spectral vectors per (structure, mode) and analog search by modified cosine.

Library rows are already clean_peaks output (sqrt intensities, L2-normalised), so their stored
intensities are binned as-is (no second sqrt). Query spectra are expected in the same cleaned form
(clean_peaks output plus the precursor m/z), as in SpectralLibrary.query.
"""
import multiprocessing as mp
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from casmi.chem import ADDUCT_DELTA
from casmi.fingerprints import tanimoto_matrix
from casmi.spectra import N_BINS, _greedy_match, _match_upper_bound, bin_indices, binned_from_weights

KEY_COLUMNS = ['ik', 'smiles', 'mode']
HIT_COLUMNS = ['ik', 'smiles', 'mcos', 'matched']
ROW_BLOCK = 8192        # library rows per dense build block (8192 x 1800 float64 bincount ~ 118 MB)
QUERY_BLOCK = 65536     # index rows per float16 -> float32 block in the preselection matmul

_BUILD_ARRAYS = None    # (mz, it, npk) shared with forked build workers


def library_precursors(lib) -> np.ndarray:
    """Precursor m/z of each library row: struct_mass + ADDUCT_DELTA[adduct] (NaN if adduct unknown)."""
    delta = lib.meta['adduct'].map(ADDUCT_DELTA).to_numpy(np.float64, na_value=np.nan)
    return lib.meta['struct_mass'].to_numpy(np.float64) + delta


def _consensus_block(mz, it, npk, prec, starts) -> np.ndarray:
    """Mean of per-row L2-normalised binned vectors for groups of rows starting at `starts`,
    renormalised; returns float16 (len(starts), N_BINS)."""
    b, width = mz.shape
    mz = np.asarray(mz, np.float64)
    w = np.asarray(it, np.float64)
    live = np.arange(width)[None, :] < np.asarray(npk)[:, None]
    frag, loss = bin_indices(mz, np.asarray(prec, np.float64)[:, None])
    base = (np.arange(b, dtype=np.int64) * N_BINS)[:, None]
    flat, weights = [], []
    for idx in (frag, loss):
        ok = live & (idx >= 0)
        flat.append((base + idx)[ok])
        weights.append(w[ok])
    dense = np.bincount(np.concatenate(flat), np.concatenate(weights), minlength=b * N_BINS)
    dense = dense.reshape(b, N_BINS)
    norm = np.linalg.norm(dense, axis=1, keepdims=True)
    dense /= np.where(norm > 0, norm, 1.0)
    out = np.add.reduceat(dense, starts, axis=0)
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    out /= np.where(norm > 0, norm, 1.0)
    return out.astype(np.float16)


def _build_task(args):
    rows, prec, starts = args
    mz, it, npk = _BUILD_ARRAYS
    return _consensus_block(mz[rows], it[rows], npk[rows], prec, starts)


@numba.njit(cache=True)
def _best_per_key(q_mz, q_it, q_ptr, q_prec, l_mz, l_it, l_npk, l_prec, key_ptr, tol, min_matched,
                  min_mcos, max_rows, prune):
    """Best modified cosine per key (rows key_ptr[g]:key_ptr[g+1]) over all (row, query spectrum) pairs
    with >= min_matched matched peaks; -1 if none. Returns (score, matched, local row index).

    With `prune`, rows are visited by descending allocation-free upper bound (_match_upper_bound) and
    the scan stops once the bound cannot beat the key's best so far or min_mcos; at most `max_rows`
    rows (the highest-bound ones) are evaluated exactly. Without the cap the per-key max is exact."""
    nk = key_ptr.size - 1
    ns = q_ptr.size - 1
    best = np.full(nk, -1.0)
    best_n = np.zeros(nk, np.int64)
    best_r = np.full(nk, -1, np.int64)
    for g in range(nk):
        a, b = key_ptr[g], key_ptr[g + 1]
        nr = b - a
        ub = np.full((nr, ns), -1.0)
        row_ub = np.full(nr, -1.0)
        if prune:
            for t in range(nr):
                r = a + t
                kk = l_npk[r]
                for s in range(ns):
                    qa, qb = q_ptr[s], q_ptr[s + 1]
                    u, m = _match_upper_bound(q_mz[qa:qb], q_it[qa:qb], l_mz[r, :kk], l_it[r, :kk],
                                              q_prec[s] - l_prec[r], tol)
                    if m >= min_matched:
                        ub[t, s] = u
                        if u > row_ub[t]:
                            row_ub[t] = u
            order = np.argsort(-row_ub, kind='mergesort')
            limit = min(nr, max_rows)
        else:
            order = np.arange(nr)
            limit = nr
        for o in range(limit):
            t = order[o]
            r = a + t
            if prune and (row_ub[t] < 0.0 or row_ub[t] < min_mcos or row_ub[t] <= best[g]):
                break
            kk = l_npk[r]
            for s in range(ns):
                if prune and (ub[t, s] < 0.0 or ub[t, s] <= best[g]):
                    continue
                qa, qb = q_ptr[s], q_ptr[s + 1]
                sc, m = _greedy_match(q_mz[qa:qb], q_it[qa:qb], l_mz[r, :kk], l_it[r, :kk],
                                      q_prec[s] - l_prec[r], tol)
                if m >= min_matched and sc > best[g]:
                    best[g] = sc
                    best_n[g] = m
                    best_r[g] = t
    return best, best_n, best_r


class AnalogIndex:
    def __init__(self, vec: np.ndarray, keys: pd.DataFrame, rows: np.ndarray, rows_ptr: np.ndarray,
                 n_rows: int = None):
        self.vec, self.keys, self.n_rows = vec, keys, n_rows   # n_rows: len(lib.meta) at build time
        self.rows_by_key = (rows, rows_ptr)
        self._ik = keys['ik'].to_numpy()
        modes = keys['mode'].to_numpy()
        self._mode_range = {}
        for m in pd.unique(modes):
            pos = np.flatnonzero(modes == m)
            self._mode_range[m] = (int(pos[0]), int(pos[-1]) + 1)
        self._prec_cache = (None, None)

    @classmethod
    def build(cls, lib, exclude_libs=('enveda-np-examples',), workers: int = 16) -> 'AnalogIndex':
        global _BUILD_ARRAYS
        meta = lib.meta
        prec = library_precursors(lib)
        npk = np.asarray(lib.npk)
        valid = np.isfinite(prec) & (npk > 0) & ~meta['ingest_lib'].isin(list(exclude_libs)).to_numpy()
        sel = pd.DataFrame({'row': np.flatnonzero(valid).astype(np.int64),
                            'ik': meta['ik'].to_numpy()[valid], 'mode': meta['mode'].to_numpy()[valid],
                            'smiles': meta['smiles'].to_numpy()[valid]})
        sel = sel.sort_values(['mode', 'ik', 'row'], kind='stable', ignore_index=True)
        if sel.empty:
            return cls(np.zeros((0, N_BINS), np.float16), pd.DataFrame(columns=KEY_COLUMNS),
                       np.zeros(0, np.int64), np.zeros(1, np.int64), len(meta))
        mode, ik = sel['mode'].to_numpy(), sel['ik'].to_numpy()
        new = np.ones(len(sel), bool)
        new[1:] = (mode[1:] != mode[:-1]) | (ik[1:] != ik[:-1])
        starts = np.flatnonzero(new)
        rows = sel['row'].to_numpy(np.int64)
        ptr = np.append(starts, len(sel)).astype(np.int64)
        keys = sel.loc[starts, KEY_COLUMNS].reset_index(drop=True)

        chunk = starts // ROW_BLOCK          # consecutive keys whose first row falls in the same block
        cuts = np.append(np.flatnonzero(np.diff(chunk)) + 1, len(starts))
        tasks, k0 = [], 0
        for k1 in cuts:
            r = rows[ptr[k0]:ptr[k1]]
            tasks.append((r, prec[r], ptr[k0:k1] - ptr[k0]))
            k0 = k1
        vec = np.empty((len(keys), N_BINS), np.float16)
        _BUILD_ARRAYS = (lib.mz, lib.it, npk)
        try:
            if workers > 1 and len(tasks) > 1:
                with mp.get_context('fork').Pool(min(workers, len(tasks))) as pool:
                    parts = pool.imap(_build_task, tasks)
                    k0 = 0
                    for part in parts:
                        vec[k0:k0 + len(part)] = part
                        k0 += len(part)
            else:
                k0 = 0
                for t in tasks:
                    part = _build_task(t)
                    vec[k0:k0 + len(part)] = part
                    k0 += len(part)
        finally:
            _BUILD_ARRAYS = None
        return cls(vec, keys, rows, ptr, len(meta))

    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / 'vec.npy', np.asarray(self.vec, np.float16))
        self.keys.to_parquet(path / 'keys.parquet', index=False)
        np.save(path / 'rows.npy', self.rows_by_key[0])
        np.save(path / 'rows_ptr.npy', self.rows_by_key[1])
        if self.n_rows is not None:
            np.save(path / 'n_rows.npy', np.int64(self.n_rows))

    @classmethod
    def load(cls, path, mmap: bool = True) -> 'AnalogIndex':
        path = Path(path)
        mode = 'r' if mmap else None
        n_rows = int(np.load(path / 'n_rows.npy')) if (path / 'n_rows.npy').exists() else None
        return cls(np.load(path / 'vec.npy', mmap_mode=mode), pd.read_parquet(path / 'keys.parquet'),
                   np.load(path / 'rows.npy'), np.load(path / 'rows_ptr.npy'), n_rows)

    def _lib_prec(self, lib) -> np.ndarray:
        if self._prec_cache[0] is not lib:
            self._prec_cache = (lib, library_precursors(lib))
        return self._prec_cache[1]

    def preselect(self, qvec: np.ndarray, mode: str, exclude_ik=None, top_n: int = 200) -> np.ndarray:
        """Key indices of the `top_n` best dot products (max over query vectors) within `mode`."""
        if mode not in self._mode_range or len(qvec) == 0:
            return np.zeros(0, np.int64)
        a, b = self._mode_range[mode]
        scores = np.empty(b - a, np.float32)
        qt = np.ascontiguousarray(qvec.T, np.float32)
        for s in range(a, b, QUERY_BLOCK):
            e = min(s + QUERY_BLOCK, b)
            block = np.asarray(self.vec[s:e], np.float32)
            scores[s - a:e - a] = (block @ qt).max(axis=1)
        if exclude_ik is not None and len(exclude_ik):
            scores[np.isin(self._ik[a:b], list(exclude_ik))] = -np.inf
        cand = np.flatnonzero(np.isfinite(scores))
        if cand.size > top_n:
            cand = cand[np.argpartition(-scores[cand], top_n - 1)[:top_n]]
        return cand + a

    def query(self, spectra: list, mode: str, lib, exclude_ik=None, top_n: int = 200, k: int = 10,
              min_matched: int = 4, min_mcos: float = 0.5, tol: float = 0.01, max_rows_per_key: int = 64,
              prune: bool = True) -> pd.DataFrame:
        """Top-k analog structures. Query spectra are (mz, it, precursor_mz) in clean_peaks form.
        `max_rows_per_key` (None = no cap) bounds the exact modified cosines per key to its highest
        upper-bound rows; `prune=False` evaluates every row of every preselected key (reference path)."""
        empty = pd.DataFrame({'ik': pd.Series(dtype=object), 'smiles': pd.Series(dtype=object),
                              'mcos': pd.Series(dtype=float), 'matched': pd.Series(dtype=np.int64)})
        if self.n_rows is not None and len(lib.meta) != self.n_rows:
            raise ValueError(f'library has {len(lib.meta)} rows but the index was built on {self.n_rows}')
        clean = []
        for m, w, p in spectra:
            m = np.asarray(m, np.float64).ravel()
            w = np.asarray(w, np.float64).ravel()
            if m.size != w.size:
                raise ValueError(f'query spectrum has {m.size} m/z values but {w.size} intensities')
            if m.size:
                order = np.argsort(m, kind='stable')
                clean.append((m[order], w[order], float(p)))
        spectra = clean
        if not spectra:
            return empty
        qvec = np.stack([binned_from_weights(m, w, p) for m, w, p in spectra])
        sel = self.preselect(qvec, mode, exclude_ik, top_n)
        if sel.size == 0:
            return empty
        rows_all, ptr = self.rows_by_key
        lens = ptr[sel + 1] - ptr[sel]
        rows = np.concatenate([rows_all[ptr[i]:ptr[i + 1]] for i in sel])

        q_ptr = np.zeros(len(spectra) + 1, np.int64)
        q_ptr[1:] = np.cumsum([m.size for m, _, _ in spectra])
        q_mz = np.concatenate([m for m, _, _ in spectra])
        q_it = np.concatenate([w for _, w, _ in spectra])
        q_prec = np.array([p for _, _, p in spectra], np.float64)
        key_ptr = np.zeros(sel.size + 1, np.int64)
        key_ptr[1:] = np.cumsum(lens)
        cap = np.iinfo(np.int64).max if max_rows_per_key is None else int(max_rows_per_key)
        best, best_n, best_t = _best_per_key(q_mz, q_it, q_ptr, q_prec,
                                             np.asarray(lib.mz[rows], np.float64),
                                             np.asarray(lib.it[rows], np.float64),
                                             np.asarray(lib.npk[rows], np.int64), self._lib_prec(lib)[rows],
                                             key_ptr, tol, min_matched, min_mcos, cap, prune)
        ok = (best >= 0) & (best >= min_mcos)
        if not ok.any():
            return empty
        hits = pd.DataFrame({'key': sel[ok], 'row': rows[key_ptr[:-1][ok] + best_t[ok]],
                             'mcos': best[ok], 'matched': best_n[ok]})
        hits = hits.sort_values('mcos', ascending=False, kind='stable').head(k)
        smiles = lib.meta['smiles'].to_numpy()
        return pd.DataFrame({'ik': self._ik[hits['key'].to_numpy()], 'smiles': smiles[hits['row'].to_numpy()],
                             'mcos': hits['mcos'].to_numpy(float), 'matched': hits['matched'].to_numpy(np.int64)})


def analog_score_from_matrix(t: np.ndarray, neigh_mcos: np.ndarray) -> np.ndarray:
    """analog_score from a precomputed (n_neigh, n_cand) Tanimoto matrix."""
    w = np.asarray(neigh_mcos, np.float64) ** 2
    if t.shape[0] == 0 or t.shape[1] == 0 or w.sum() <= 0:
        return np.zeros(t.shape[1], np.float32)
    return ((w[:, None] * t).sum(axis=0) / w.sum()).astype(np.float32)


def analog_score(cand_fps: np.ndarray, neigh_fps: np.ndarray, neigh_mcos: np.ndarray) -> np.ndarray:
    """Per candidate: sum_k mcos_k^2 * Tanimoto(c, n_k) / sum_k mcos_k^2 (zeros without neighbours)."""
    n = len(cand_fps)
    if len(neigh_fps) == 0 or n == 0:
        return np.zeros(n, np.float32)
    # small a, large b: blocks run over the candidates
    return analog_score_from_matrix(tanimoto_matrix(neigh_fps, cand_fps), neigh_mcos)
