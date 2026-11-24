"""Torch-free use of the formula-conditioned encoder's predictions: storage per (molecule, formula) and the similarity
of each candidate with the prediction made under ITS OWN formula.

A prediction set is a directory with index.parquet (molecule_id, formula key, expl_frac, n_spectra; formula '' = the
formula-free prediction of the same model) and probs.npy (float16, row-aligned). Candidates whose formula has no
prediction fall back to the formula-free row. No truth, no popularity, no `in_train`."""
from pathlib import Path

import numpy as np
import pandas as pd

FENC_COLS = ['fenc_cos', 'fenc_tani', 'fenc_expl', 'fenc_known']


def save_pairs(out_dir, index: pd.DataFrame, probs: np.ndarray) -> None:
    """Write a prediction set to a NEW directory (FileExistsError otherwise: never overwrite)."""
    d = Path(out_dir)
    d.mkdir(parents=True)
    if len(index) != len(probs):
        raise ValueError(f'index rows ({len(index)}) != probs rows ({len(probs)})')
    index.reset_index(drop=True).to_parquet(d / 'index.parquet', index=False)
    np.save(d / 'probs.npy', np.asarray(probs, np.float16))


class FencPred:
    """Lazy reader of a prediction set (probs memory-mapped: cheap to share with forked workers)."""

    def __init__(self, directory):
        d = Path(directory)
        self.index = pd.read_parquet(d / 'index.parquet')
        self.probs = np.load(d / 'probs.npy', mmap_mode='r')
        self._rows = {m: np.asarray(r) for m, r in self.index.groupby('molecule_id', sort=False).indices.items()}
        self._formula = self.index['formula'].to_numpy()
        self._expl = self.index['expl_frac'].to_numpy(np.float32)

    def __len__(self):
        return len(self._rows)

    def of(self, molecule_id):
        """({formula key: i}, probs (k, n_bits) float32, expl_frac (k,)) of one molecule, or None."""
        rows = self._rows.get(molecule_id)
        if rows is None:
            return None
        keys = {f: i for i, f in enumerate(self._formula[rows])}
        return keys, np.asarray(self.probs[rows], np.float32), self._expl[rows]


def fenc_features(cand_fps: np.ndarray, fkeys, keys: dict, probs: np.ndarray, expl: np.ndarray) -> dict:
    """Per candidate (packed Morgan `cand_fps`, formula key `fkeys`): fenc_cos / fenc_tani = casmi.ltr.encoder_features
    against the prediction under the candidate's own formula, fenc_expl = explained intensity under that formula,
    fenc_known = 1 when that formula had a prediction; otherwise the formula-free row ('' in `keys`) is used, or 0."""
    from casmi.ltr import encoder_features   # lazy: lightgbm only inside the worker
    fkeys = np.asarray(fkeys, dtype=object)
    n = len(fkeys)
    out = {'fenc_cos': np.zeros(n), 'fenc_tani': np.zeros(n), 'fenc_expl': np.zeros(n), 'fenc_known': np.zeros(n, np.int8)}
    free = keys.get('')
    for k in pd.unique(fkeys):
        rows = np.flatnonzero(fkeys == k)
        j = keys.get(k) if k else None
        known = j is not None
        if not known:
            j = free
        if j is None:
            continue
        f = encoder_features(cand_fps[rows], probs[j])
        out['fenc_cos'][rows], out['fenc_tani'][rows] = f['enc_cos'], f['enc_tani']
        if known:
            out['fenc_expl'][rows], out['fenc_known'][rows] = float(expl[j]), 1
    return out


# ---------------------------------------------------------------------------------- the encoder columns of the LTR
FENC_LTR_FEATURES = ['fenc_cos', 'fenc_tani', 'fenc_expl', 'fenc_cos_rel', 'fenc_tani_rel']
_FENC_REL = {'fenc_cos': 'fenc_cos_rel', 'fenc_tani': 'fenc_tani_rel'}


def candidate_features(cand_fps: np.ndarray, fkeys, plain=None, fenc=None, mode: str = 'replace') -> dict:
    """Encoder columns of one molecule's candidate rows for an LTR experiment.
    `plain` = a plain encoder's probabilities (n_bits,) -> enc_cos / enc_tani.
    `fenc`  = FencPred.of(molecule) (or None: zeros) -> mode 'replace': enc_cos / enc_tani hold the formula-conditioned
              similarities (same feature names, so the unmodified training scripts run); mode 'add': fenc_cos,
              fenc_tani, fenc_expl next to whatever enc_* the rows have (or `plain`, when given)."""
    from casmi.ltr import encoder_features
    if mode not in ('replace', 'add'):
        raise ValueError(mode)
    n, out = len(cand_fps), {}
    if plain is not None:
        f = encoder_features(cand_fps, plain)
        out['enc_cos'], out['enc_tani'] = f['enc_cos'], f['enc_tani']
    if mode == 'replace' and plain is not None:
        return out
    f = fenc_features(cand_fps, fkeys, *fenc) if fenc is not None else \
        {'fenc_cos': np.zeros(n), 'fenc_tani': np.zeros(n), 'fenc_expl': np.zeros(n)}
    if mode == 'replace':
        return {'enc_cos': f['fenc_cos'], 'enc_tani': f['fenc_tani']}
    out.update({c: f[c] for c in ('fenc_cos', 'fenc_tani', 'fenc_expl')})
    return out


def patch_ltr_features():
    """Make casmi.ltr (and every script that imported its lists) treat FENC_LTR_FEATURES as encoder features, in THIS
    process only: nothing on disk changes. Idempotent; returns a function that undoes it."""
    import casmi.ltr as ltr
    added = [f for f in FENC_LTR_FEATURES if f not in ltr.ENC_FEATURES]
    ltr.ENC_FEATURES.extend(added)
    new_rel = {k: v for k, v in _FENC_REL.items() if k not in ltr._REL_SOURCES}
    ltr._REL_SOURCES.update(new_rel)

    def undo():
        for f in added:
            if f in ltr.ENC_FEATURES:
                ltr.ENC_FEATURES.remove(f)
        for k in new_rel:
            ltr._REL_SOURCES.pop(k, None)
    return undo
