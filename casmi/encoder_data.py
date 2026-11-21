"""Torch-free spectrum tokenisation for the peak-transformer encoder, and the encoder's train/val split.

Peaks are (m/z, sqrt-normalised intensity) as produced by `clean_peaks`; the neutral loss (precursor - m/z) is
computed inside the model. The precursor token is (m/z, adduct id, mode id)."""
import hashlib

import numpy as np
import pandas as pd

from casmi.chem import ADDUCT_DELTA
from casmi.spectra import clean_peaks

ADDUCT_VOCAB = list(ADDUCT_DELTA)
MODE_VOCAB = ['positive', 'negative']
N_PEAKS = 64


def _ids(values, vocab) -> np.ndarray:
    index = {v: i for i, v in enumerate(vocab)}
    return np.array([index.get(v, len(vocab)) for v in values], np.int64)


def token_arrays(mz_list, it_list, prec, adducts, modes, n_peaks: int = N_PEAKS) -> dict:
    """Pad/mask a batch of spectra: keep the `n_peaks` most intense peaks, sorted by m/z; unknown adduct/mode -> len(vocab)."""
    b = len(mz_list)
    mz = np.zeros((b, n_peaks), np.float32)
    it = np.zeros((b, n_peaks), np.float32)
    mask = np.zeros((b, n_peaks), bool)
    for i, (m, w) in enumerate(zip(mz_list, it_list)):
        m, w = np.asarray(m, np.float32).ravel(), np.asarray(w, np.float32).ravel()
        n = min(m.size, w.size)
        m, w = m[:n], w[:n]
        if n > n_peaks:
            top = np.argsort(w, kind='stable')[-n_peaks:]
            m, w = m[top], w[top]
        order = np.argsort(m, kind='stable')
        m, w = m[order], w[order]
        mz[i, :m.size], it[i, :w.size], mask[i, :m.size] = m, w, True
    return {'mz': mz, 'it': it, 'mask': mask, 'prec': np.asarray(prec, np.float32).reshape(b),
            'adduct': _ids(adducts, ADDUCT_VOCAB), 'mode': _ids(modes, MODE_VOCAB)}


def _precursors(meta: pd.DataFrame) -> np.ndarray:
    """Same values as casmi.analogs.library_precursors, computed only for the rows of `meta`."""
    delta = meta['adduct'].map(ADDUCT_DELTA).to_numpy(np.float64, na_value=np.nan)
    return meta['struct_mass'].to_numpy(np.float64) + delta


def library_tokens(lib, rows, n_peaks: int = N_PEAKS) -> dict:
    """Tokens of library rows (already clean_peaks output, sorted by m/z, zero-padded); width is always `n_peaks`."""
    rows = np.asarray(rows, np.int64)
    meta = lib.meta.iloc[rows]
    mz = np.asarray(lib.mz[rows], np.float32)[:, :n_peaks]
    it = np.asarray(lib.it[rows], np.float32)[:, :n_peaks]
    mask = np.arange(mz.shape[1])[None, :] < np.asarray(lib.npk)[rows][:, None]
    mz, it = np.where(mask, mz, 0).astype(np.float32), np.where(mask, it, 0).astype(np.float32)
    pad = n_peaks - mz.shape[1]
    if pad > 0:
        mz, it, mask = (np.pad(a, ((0, 0), (0, pad))) for a in (mz, it, mask))
    return {'mz': mz, 'it': it, 'mask': mask, 'prec': _precursors(meta).astype(np.float32),
            'adduct': _ids(meta['adduct'], ADDUCT_VOCAB), 'mode': _ids(meta['mode'], MODE_VOCAB)}


def query_tokens(queries: pd.DataFrame):
    """Tokens of test-format spectra (cleaned with `clean_peaks`) and the molecule_id of each kept row; empty spectra are skipped."""
    mzs, its, prec, adducts, modes, mids = [], [], [], [], [], []
    for r in queries.itertuples(index=False):
        m, w = clean_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if m.size == 0:
            continue
        mzs.append(m); its.append(w); prec.append(r.precursor_mz)
        adducts.append(r.adduct); modes.append(r.ionization_mode); mids.append(r.molecule_id)
    return token_arrays(mzs, its, prec, adducts, modes), np.asarray(mids, dtype=object)


def split_of(ik: str) -> str:
    """Deterministic ~5% validation split by structure identity."""
    return 'val' if int(hashlib.sha1(ik.encode()).hexdigest(), 16) % 20 == 0 else 'train'


def encoder_rows(lib, exclude_ik: set) -> pd.DataFrame:
    """Library rows usable for encoder training: finite precursor (known adduct), peaks present, identity not excluded."""
    meta = lib.meta
    ok = np.isfinite(_precursors(meta)) & (np.asarray(lib.npk) > 0) & ~meta['ik'].isin(exclude_ik).to_numpy()
    out = meta.loc[ok, ['row', 'ik', 'mode']].reset_index(drop=True)
    out['split'] = out['ik'].map(split_of)
    return out
