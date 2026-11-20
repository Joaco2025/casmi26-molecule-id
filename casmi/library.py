"""Reference spectral library: cleaned peak arrays indexed by structure mass."""
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from casmi.chem import formula_mass
from casmi.metric import identity
from casmi.spectra import _greedy_cosine, clean_peaks

META_COLUMNS = ['row', 'src', 'ik', 'smiles', 'formula', 'struct_mass', 'adduct', 'mode', 'ingest_lib']


def _identities(smiles: list, workers: int) -> dict:
    if workers <= 1:
        return {s: identity(s) for s in smiles}
    with Pool(workers) as pool:
        return dict(zip(smiles, pool.map(identity, smiles, chunksize=2000)))


class SpectralLibrary:
    def __init__(self, mz: np.ndarray, it: np.ndarray, npk: np.ndarray, meta: pd.DataFrame):
        self.mz, self.it, self.npk, self.meta = mz, it, npk, meta
        self._mass = meta['struct_mass'].to_numpy()
        self._mode = meta['mode'].to_numpy()
        self._ik = meta['ik'].to_numpy()

    @classmethod
    def build(cls, batches: Iterable[pd.DataFrame], top_n: int = 64, workers: int = 16) -> 'SpectralLibrary':
        mzs, its, npks, metas = [], [], [], []
        for df in batches:
            mass = df['molecular_formula'].map(formula_mass)
            df = df.assign(struct_mass=mass)[mass.notna() & df['normalized_smiles'].notna()]
            n = len(df)
            mz = np.zeros((n, top_n), np.float32)
            it = np.zeros((n, top_n), np.float32)
            npk = np.zeros(n, np.int16)
            for i, (a, b, p) in enumerate(zip(df['ms2_mzs'], df['ms2_normalized_intensities'], df['precursor_mz'])):
                m, w = clean_peaks(a, b, p, top_n=top_n)
                mz[i, :m.size], it[i, :w.size], npk[i] = m, w, m.size
            mzs.append(mz); its.append(it); npks.append(npk)
            metas.append(pd.DataFrame({'src': df.index.to_numpy(np.int64),
                                       'smiles': df['normalized_smiles'].to_numpy(),
                                       'formula': df['molecular_formula'].to_numpy(),
                                       'struct_mass': df['struct_mass'].to_numpy(float),
                                       'adduct': df['adduct'].to_numpy(),
                                       'mode': df['ionization_mode'].to_numpy(),
                                       'ingest_lib': df['ingest_lib'].to_numpy()}))
        meta = pd.concat(metas, ignore_index=True)
        mz, it, npk = np.concatenate(mzs), np.concatenate(its), np.concatenate(npks)
        ids = _identities(meta['smiles'].unique().tolist(), workers)
        meta['ik'] = meta['smiles'].map(ids)
        keep = (meta['ik'].notna() & (npk > 0)).to_numpy()
        meta, mz, it, npk = meta[keep], mz[keep], it[keep], npk[keep]
        order = np.argsort(meta['struct_mass'].to_numpy(), kind='stable')
        meta = meta.iloc[order].reset_index(drop=True)
        meta.insert(0, 'row', np.arange(len(meta), dtype=np.int64))
        return cls(mz[order], it[order], npk[order], meta[META_COLUMNS])

    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / 'mz.npy', self.mz)
        np.save(path / 'it.npy', self.it)
        np.save(path / 'npk.npy', self.npk)
        self.meta.to_parquet(path / 'meta.parquet', index=False)

    @classmethod
    def load(cls, path, mmap: bool = False) -> 'SpectralLibrary':
        path = Path(path)
        mode = 'r' if mmap else None
        return cls(np.load(path / 'mz.npy', mmap_mode=mode), np.load(path / 'it.npy', mmap_mode=mode),
                   np.load(path / 'npk.npy'), pd.read_parquet(path / 'meta.parquet'))

    def query(self, spectra: list, mass: float, mode: str, ppm_tol: float = 10.0,
              exclude_rows=None, min_matched: int = 3) -> pd.DataFrame:
        cols = ['ik', 'smiles', 'lib_cos', 'lib_matched']
        spectra = [(np.asarray(m, np.float64), np.asarray(w, np.float64)) for m, w in spectra if len(m)]
        lo = np.searchsorted(self._mass, mass * (1 - ppm_tol * 1e-6), 'left')
        hi = np.searchsorted(self._mass, mass * (1 + ppm_tol * 1e-6), 'right')
        if not spectra or hi <= lo:
            return pd.DataFrame(columns=cols)
        rows = np.arange(lo, hi)
        rows = rows[self._mode[lo:hi] == mode]
        if exclude_rows is not None and len(exclude_rows):
            rows = rows[~np.isin(rows, exclude_rows)]
        best = {}
        for r in rows:
            k = int(self.npk[r])
            ref_mz = np.asarray(self.mz[r, :k], np.float64)
            ref_it = np.asarray(self.it[r, :k], np.float64)
            for qm, qi in spectra:
                s, n = _greedy_cosine(qm, qi, ref_mz, ref_it, 0.01)
                if n >= min_matched and s > best.get(self._ik[r], (-1.0, 0, 0))[0]:
                    best[self._ik[r]] = (s, n, r)
        if not best:
            return pd.DataFrame(columns=cols)
        out = pd.DataFrame([(ik, self.meta.smiles.iat[r], s, n) for ik, (s, n, r) in best.items()], columns=cols)
        return out.sort_values('lib_cos', ascending=False, ignore_index=True)
