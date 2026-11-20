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
from casmi.spectra import N_BINS, _greedy_match, bin_indices, binned_from_weights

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
def _best_per_row(q_mz, q_it, q_ptr, q_prec, l_mz, l_it, l_npk, l_prec, tol, min_matched):
    """Best modified cosine of each library row over the query spectra (pairs with fewer than
    `min_matched` matched peaks are ignored; -1 if none qualifies)."""
    n = l_npk.size
    best = np.full(n, -1.0)
    best_n = np.zeros(n, np.int64)
    for r in range(n):
        k = l_npk[r]
        for s in range(q_ptr.size - 1):
            a, b = q_ptr[s], q_ptr[s + 1]
            sc, m = _greedy_match(q_mz[a:b], q_it[a:b], l_mz[r, :k], l_it[r, :k], q_prec[s] - l_prec[r], tol)
            if m >= min_matched and sc > best[r]:
                best[r] = sc
                best_n[r] = m
    return best, best_n


class AnalogIndex:
    def __init__(self, vec: np.ndarray, keys: pd.DataFrame, rows: np.ndarray, rows_ptr: np.ndarray):
        self.vec, self.keys = vec, keys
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
                       np.zeros(0, np.int64), np.zeros(1, np.int64))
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
        return cls(vec, keys, rows, ptr)

    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / 'vec.npy', np.asarray(self.vec, np.float16))
        self.keys.to_parquet(path / 'keys.parquet', index=False)
        np.save(path / 'rows.npy', self.rows_by_key[0])
        np.save(path / 'rows_ptr.npy', self.rows_by_key[1])

    @classmethod
    def load(cls, path, mmap: bool = True) -> 'AnalogIndex':
        path = Path(path)
        mode = 'r' if mmap else None
        return cls(np.load(path / 'vec.npy', mmap_mode=mode), pd.read_parquet(path / 'keys.parquet'),
                   np.load(path / 'rows.npy'), np.load(path / 'rows_ptr.npy'))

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
        if exclude_ik:
            scores[np.isin(self._ik[a:b], list(exclude_ik))] = -np.inf
        cand = np.flatnonzero(np.isfinite(scores))
        if cand.size > top_n:
            cand = cand[np.argpartition(-scores[cand], top_n - 1)[:top_n]]
        return cand + a

    def query(self, spectra: list, mode: str, lib, exclude_ik=None, top_n: int = 200, k: int = 10,
              min_matched: int = 4, min_mcos: float = 0.5, tol: float = 0.01) -> pd.DataFrame:
        empty = pd.DataFrame({'ik': pd.Series(dtype=object), 'smiles': pd.Series(dtype=object),
                              'mcos': pd.Series(dtype=float), 'matched': pd.Series(dtype=np.int64)})
        spectra = [(np.asarray(m, np.float64).ravel(), np.asarray(w, np.float64).ravel(), float(p))
                   for m, w, p in spectra if len(m)]
        if not spectra:
            return empty
        qvec = np.stack([binned_from_weights(m, w, p) for m, w, p in spectra])
        sel = self.preselect(qvec, mode, exclude_ik, top_n)
        if sel.size == 0:
            return empty
        rows_all, ptr = self.rows_by_key
        lens = ptr[sel + 1] - ptr[sel]
        rows = np.concatenate([rows_all[ptr[i]:ptr[i + 1]] for i in sel])
        key_of_row = np.repeat(sel, lens)

        q_ptr = np.zeros(len(spectra) + 1, np.int64)
        q_ptr[1:] = np.cumsum([m.size for m, _, _ in spectra])
        q_mz = np.concatenate([m for m, _, _ in spectra])
        q_it = np.concatenate([w for _, w, _ in spectra])
        q_prec = np.array([p for _, _, p in spectra], np.float64)
        best, best_n = _best_per_row(q_mz, q_it, q_ptr, q_prec,
                                     np.asarray(lib.mz[rows], np.float64), np.asarray(lib.it[rows], np.float64),
                                     np.asarray(lib.npk[rows], np.int64), self._lib_prec(lib)[rows],
                                     tol, min_matched)
        ok = (best >= 0) & (best >= min_mcos)
        if not ok.any():
            return empty
        hits = pd.DataFrame({'key': key_of_row[ok], 'row': rows[ok], 'mcos': best[ok], 'matched': best_n[ok]})
        hits = hits.sort_values('mcos', ascending=False, kind='stable').drop_duplicates('key').head(k)
        smiles = lib.meta['smiles'].to_numpy()
        return pd.DataFrame({'ik': self._ik[hits['key'].to_numpy()], 'smiles': smiles[hits['row'].to_numpy()],
                             'mcos': hits['mcos'].to_numpy(float), 'matched': hits['matched'].to_numpy(np.int64)})
