"""Torch-free formula side of the formula-conditioned encoder (MIST-style input; own code, no external weights).

For a molecular formula F and an adduct, every peak of a spectrum is annotated with the subformula of the precursor
ion that explains it: the element counts g <= P (P = atoms of the precursor ion, e.g. F + H for [M+H]+) whose mass
matches the peak within max(ppm, abs_tol). Hydrogens are solved by rounding, so only the heavy-atom combinations are
enumerated. A subformula must keep 2*RDBE >= -3 (rules out hydrogen-only nonsense); among the matches the one with
the smallest mass error wins and `nalt` counts them. The neutral loss is P - g.

`formula_tokens` adds these arrays to the token dict of `casmi.encoder_data`. Nothing here uses popularity,
databases or `in_train`; the formula is the candidate's (allowed as model input: forum thread 745832)."""
import re
from collections import OrderedDict

import numba
import numpy as np

from casmi.chem import MONO

ELEMENTS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'Si', 'B', 'Se', 'Na', 'K']
N_ELEM = len(ELEMENTS)
MASS = np.array([MONO[e] for e in ELEMENTS], np.float64)
ELECTRON = 0.00054858
_H = ELEMENTS.index('H')
_HEAVY = [i for i in range(N_ELEM) if i != _H]
# 2 * RDBE = 2 + sum(counts * _RDBE2)
_RDBE2 = np.array([{'C': 2, 'Si': 2, 'N': 1, 'P': 1, 'B': 1, 'O': 0, 'S': 0, 'Se': 0}.get(e, -1) for e in ELEMENTS], np.int64)
MIN_RDBE2 = -3
MAX_GRID = 4_000_000
PPM, ABS_TOL = 15.0, 0.002       # the tolerance of casmi.fragscore
_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')

# atoms added to the neutral formula to get the precursor ion, and its charge sign (all z = 1)
ADDUCT_ATOMS = {
    '[M+H]+': ({'H': 1}, 1),
    '[M+NH4]+': ({'N': 1, 'H': 4}, 1),
    '[M-H2O+H]+': ({'H': -1, 'O': -1}, 1),
    '[M-2H2O+H]+': ({'H': -3, 'O': -2}, 1),
    '[M+Na]+': ({'Na': 1}, 1),
    '[M+K]+': ({'K': 1}, 1),
    '[M-H]-': ({'H': -1}, -1),
    '[M-H2O-H]-': ({'H': -3, 'O': -1}, -1),
    '[M+CH2O2-H]-': ({'C': 1, 'H': 1, 'O': 2}, -1),
    '[M+Cl]-': ({'Cl': 1}, -1),
}


def parse_formula(formula):
    """Element counts (N_ELEM,) int16 in ELEMENTS order; None for anything else than a plain neutral formula over
    ELEMENTS (charges, salts, other elements, non-strings)."""
    if not isinstance(formula, str) or not formula:
        return None
    tokens = _TOKEN.findall(formula)
    if ''.join(e + n for e, n in tokens) != formula:
        return None
    out = np.zeros(N_ELEM, np.int16)
    for element, count in tokens:
        if element not in MONO or element not in ELEMENTS:
            return None
        out[ELEMENTS.index(element)] += int(count) if count else 1
    return out


def formula_key(counts) -> str:
    """Canonical string of an element vector (ELEMENTS order, count 1 omitted); '' for None."""
    if counts is None:
        return ''
    return ''.join(f'{e}{int(n) if n != 1 else ""}' for e, n in zip(ELEMENTS, counts) if n > 0)


def counts_mass(counts) -> float:
    return float(np.asarray(counts, np.float64) @ MASS)


def parent_ion(counts, adduct):
    """(atoms of the precursor ion (N_ELEM,) int16, charge sign) or None (unknown adduct, or a loss the formula
    cannot afford)."""
    spec = ADDUCT_ATOMS.get(adduct) if isinstance(adduct, str) else None
    if spec is None or counts is None:
        return None
    p = np.asarray(counts, np.int16).copy()
    for e, n in spec[0].items():
        p[ELEMENTS.index(e)] += n
    return None if (p < 0).any() else (p, spec[1])


def heavy_grid(counts_p):
    """(mass, 2*RDBE contribution, dims) of every heavy-atom combination <= counts_p (C order over _HEAVY), or None
    when there are more than MAX_GRID of them."""
    dims = tuple(int(counts_p[i]) + 1 for i in _HEAVY)
    if int(np.prod(dims, dtype=np.int64)) > MAX_GRID:
        return None
    hm, hr = np.zeros(1), np.zeros(1, np.int64)
    for i, d in zip(_HEAVY, dims):
        k = np.arange(d)
        hm = (hm[:, None] + k[None, :] * MASS[i]).ravel()
        hr = (hr[:, None] + k[None, :] * _RDBE2[i]).ravel()
    return hm, hr, dims


@numba.njit(cache=True)
def _search(targets, tols, hm, hr, h_max, mh, min_rdbe2):
    n = targets.size
    best = np.full(n, -1, np.int64)
    bh = np.zeros(n, np.int64)
    berr = np.zeros(n, np.float64)
    nalt = np.zeros(n, np.int64)
    top = h_max * mh
    for i in range(n):
        t, tol = targets[i], tols[i]
        be = np.inf
        for j in range(hm.size):
            d = t - hm[j]
            if d < -tol or d > top + tol:
                continue
            h = int(np.floor(d / mh + 0.5))
            if h < 0 or h > h_max or (h == 0 and hm[j] == 0.0):
                continue
            e = d - h * mh
            if abs(e) > tol or 2 + hr[j] - h < min_rdbe2:
                continue
            nalt[i] += 1
            if abs(e) < be:
                be = abs(e)
                best[i], bh[i], berr[i] = j, h, e
    return best, bh, berr, nalt


def annotate(mz, counts_p, sign, ppm: float = PPM, abs_tol: float = ABS_TOL, grid=None) -> dict:
    """Best subformula of the precursor ion `counts_p` for each m/z: sub (n, N_ELEM) int16 (zeros when unexplained),
    expl (n,) bool, err (n,) float32 = signed mass error / tolerance, nalt (n,) int16 = matching subformulas."""
    mz = np.ascontiguousarray(mz, np.float64).ravel()
    n = mz.size
    out = {'sub': np.zeros((n, N_ELEM), np.int16), 'expl': np.zeros(n, bool), 'err': np.zeros(n, np.float32),
           'nalt': np.zeros(n, np.int16)}
    grid = grid if grid is not None else heavy_grid(counts_p)
    if n == 0 or grid is None:
        return out
    hm, hr, dims = grid
    tols = np.maximum(mz * ppm * 1e-6, abs_tol)
    best, bh, berr, nalt = _search(mz + sign * ELECTRON, tols, hm, hr, int(counts_p[_H]), MASS[_H], MIN_RDBE2)
    ok = best >= 0
    if ok.any():
        heavy = np.stack(np.unravel_index(best[ok], dims), axis=1)
        sub = np.zeros((int(ok.sum()), N_ELEM), np.int16)
        sub[:, _HEAVY] = heavy
        sub[:, _H] = bh[ok]
        out['sub'][ok] = sub
        out['err'][ok] = (berr[ok] / tols[ok]).astype(np.float32)
    out['expl'] = ok
    out['nalt'] = np.minimum(nalt, 32767).astype(np.int16)
    return out


def explained_fraction(it, expl) -> float:
    """Fraction of the intensity carried by the explained peaks (0 for an empty spectrum)."""
    it = np.asarray(it, np.float64).ravel()
    total = it.sum()
    return float(it[np.asarray(expl, bool).ravel()].sum() / total) if total > 0 else 0.0


class Annotator:
    """`annotate` with an LRU cache of heavy-atom grids keyed by the precursor-ion atoms."""

    def __init__(self, ppm: float = PPM, abs_tol: float = ABS_TOL, cache_size: int = 256):
        self.ppm, self.abs_tol, self.cache_size = ppm, abs_tol, cache_size
        self._grids = OrderedDict()

    def grid(self, counts_p):
        key = tuple(int(x) for x in counts_p)
        if key in self._grids:
            self._grids.move_to_end(key)
            return self._grids[key]
        g = heavy_grid(counts_p)
        self._grids[key] = g
        if len(self._grids) > self.cache_size:
            self._grids.popitem(last=False)
        return g

    def __call__(self, mz, formula, adduct) -> dict:
        """`annotate` output plus form (counts of the neutral formula or None) and pion (precursor-ion atoms or None).
        `formula` is a string or an element vector; an unusable formula or adduct explains nothing."""
        if isinstance(formula, str):
            form = parse_formula(formula)
        elif formula is None or isinstance(formula, float):
            form = None
        else:
            form = np.asarray(formula, np.int16)
        ion = parent_ion(form, adduct)
        if ion is None:
            n = np.asarray(mz).size
            return {'sub': np.zeros((n, N_ELEM), np.int16), 'expl': np.zeros(n, bool), 'err': np.zeros(n, np.float32),
                    'nalt': np.zeros(n, np.int16), 'form': form, 'pion': None}
        out = annotate(mz, ion[0], ion[1], self.ppm, self.abs_tol, self.grid(ion[0]))
        out['form'], out['pion'] = form, ion[0]
        return out


def formula_tokens(tok: dict, formulas, adducts, annotator: Annotator = None) -> dict:
    """Token dict of `casmi.encoder_data.token_arrays` / `library_tokens` plus, per spectrum: form (N_ELEM) int16,
    has_form bool, pion (N_ELEM) int16, expl_frac float32, and per peak: sub (N_ELEM) uint8, expl bool,
    err float32, nalt uint8. `formulas` are strings, element vectors or None (None = no formula given)."""
    ann = annotator or Annotator()
    mz, it, mask = np.asarray(tok['mz']), np.asarray(tok['it']), np.asarray(tok['mask'], bool)
    b, n = mz.shape
    out = dict(tok)
    out.update(form=np.zeros((b, N_ELEM), np.int16), has_form=np.zeros(b, bool), pion=np.zeros((b, N_ELEM), np.int16),
               expl_frac=np.zeros(b, np.float32), sub=np.zeros((b, n, N_ELEM), np.uint8), expl=np.zeros((b, n), bool),
               err=np.zeros((b, n), np.float32), nalt=np.zeros((b, n), np.uint8))
    for i, (f, a) in enumerate(zip(formulas, adducts)):
        m = mask[i]
        r = ann(mz[i][m], f, a)
        if r['form'] is None:
            continue
        out['form'][i], out['has_form'][i] = r['form'], True
        if r['pion'] is None:
            continue
        out['pion'][i] = r['pion']
        idx = np.flatnonzero(m)
        out['sub'][i, idx] = np.minimum(r['sub'], 255).astype(np.uint8)
        out['expl'][i, idx], out['err'][i, idx] = r['expl'], r['err']
        out['nalt'][i, idx] = np.minimum(r['nalt'], 255).astype(np.uint8)
        out['expl_frac'][i] = explained_fraction(it[i][m], r['expl'])
    return out


def library_formula_tokens(lib, rows, annotator: Annotator = None, n_peaks: int = 64) -> dict:
    """`formula_tokens` of library rows, each annotated with its own (true) formula and adduct: the training input."""
    from casmi.encoder_data import library_tokens
    rows = np.asarray(rows, np.int64)
    meta = lib.meta.iloc[rows]
    return formula_tokens(library_tokens(lib, rows, n_peaks), meta['formula'].tolist(), meta['adduct'].tolist(),
                          annotator)
