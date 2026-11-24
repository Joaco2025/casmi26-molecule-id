"""In-silico fragmentation scoring (MetFrag-style): a popularity-free spectrum-explanation feature family.

Fragments of a candidate are the connected pieces left after removing a set S of at most `max_cuts` bonds. A ring
bond only splits a fragment off together with a second bond of the same ring system, so a ring cleavage costs two
cuts (S is enumerated with that pruning: every ring system contributes 0 or >= 2 bonds). Heavy atoms carry their
implicit hydrogens; the fragment penalty is the sum of the bond-dissociation energies (kJ/mol / 100) of the bonds on
its boundary, the minimum over the ways of reaching the same mass. At most two cleavage events (a bridge, or a
ring opening of 2-3 bonds of one ring system): three bridges are not enumerated (MetFrag tree depth 2). The
whole molecule is a fragment with penalty 0.

Ions: neutral fragment + charge carrier (H+ / -H+; also Na+ or K+ for those adducts) + k hydrogens, |k| <= h_shift
(penalty h_pen per hydrogen). A peak is explained when an ion lies within max(ppm, abs_tol); its explanation is the
ion with the lowest penalty. Peaks at or above precursor_mz - 0.5 (the unfragmented precursor) are ignored.

Per spectrum (peaks: finite, > 0, >= 1 % of the base peak, top 50 by intensity), averaged over the molecule's spectra:
  fs_int     explained fraction of the relative intensity
  fs_sqrt    explained fraction of sqrt intensity
  fs_peaks   explained fraction of the peaks
  fs_top5    explained fraction of the 5 most intense peaks
  fs_score   sum_expl w exp(-pen / 5) / sum w, w = sqrt(I) (m/z)^0.6  (bond-energy weighted, MetFrag-like)
  fs_pen     sqrt-intensity weighted mean penalty of the explained peaks (NaN when none)
  fs_decoy   fs_sqrt of the peaks shifted by +7 and -13 Da (chance level of this fragment set; same mass defect)
  fs_excess  fs_sqrt - fs_decoy
  fs_nfrag   log1p(number of distinct fragment masses)  (not averaged: a property of the candidate)
add_frag_relative adds x_rel = x - max(x) and x_rk = 0-based descending rank within a candidate list.
No popularity, database or `in_train` information is used.
"""
import warnings
from collections import OrderedDict

import numba
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
_PT = Chem.GetPeriodicTable()

H_MASS = 1.00782503207
PROTON = 1.007276
CARRIERS = {'Na': 22.989221, 'K': 38.963158}
FRAG_BASE = ['fs_int', 'fs_sqrt', 'fs_peaks', 'fs_top5', 'fs_score', 'fs_pen', 'fs_decoy', 'fs_excess', 'fs_nfrag']
FRAG_REL_SOURCES = ['fs_int', 'fs_sqrt', 'fs_top5', 'fs_score', 'fs_excess']
FRAG_FEATURES = FRAG_BASE + [f'{c}_rel' for c in FRAG_REL_SOURCES] + [f'{c}_rk' for c in FRAG_REL_SOURCES]
DECOY_SHIFTS = (7.0, -13.0)
SCORE_TAU = 5.0
MAX_PEAKS = 50

# bond-dissociation energies, kJ/mol (textbook averages); key: (sorted element pair, order) with order 1, 2, 3 or 1.5
_BDE = {
    ('C', 'C', 1): 346, ('C', 'C', 2): 602, ('C', 'C', 3): 835, ('C', 'C', 1.5): 518,
    ('C', 'N', 1): 305, ('C', 'N', 2): 615, ('C', 'N', 3): 887, ('C', 'N', 1.5): 460,
    ('C', 'O', 1): 358, ('C', 'O', 2): 799, ('C', 'O', 1.5): 400,
    ('C', 'S', 1): 272, ('C', 'S', 2): 573, ('C', 'S', 1.5): 400,
    ('C', 'P', 1): 264, ('C', 'F', 1): 485, ('C', 'Cl', 1): 327, ('C', 'Br', 1): 285, ('C', 'I', 1): 213,
    ('C', 'Si', 1): 318, ('C', 'Se', 1): 243, ('C', 'B', 1): 356,
    ('N', 'N', 1): 167, ('N', 'N', 2): 418, ('N', 'N', 3): 942, ('N', 'N', 1.5): 400,
    ('N', 'O', 1): 201, ('N', 'O', 2): 607, ('N', 'O', 1.5): 400,
    ('O', 'O', 1): 146, ('O', 'P', 1): 335, ('O', 'P', 2): 544, ('O', 'S', 1): 265, ('O', 'S', 2): 522,
    ('N', 'S', 1): 210, ('N', 'P', 1): 290, ('S', 'S', 1): 226, ('O', 'Si', 1): 452, ('B', 'O', 1): 536,
}
_ORDER = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 1.5}


def bond_energy(a: str, b: str, order) -> float:
    a, b = sorted((a, b))
    e = _BDE.get((a, b, order))
    if e is None:
        e = _BDE.get((a, b, 1), 300) * (order if order else 1)
    return e / 100.0


@numba.njit(cache=True)
def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@numba.njit(cache=True)
def _process(n, eu, ev, ebde, amass, s, ns, parent, cmass, out_m, out_p, out_c, k):
    for i in range(n):
        parent[i] = i
    for e in range(eu.size):
        skip = False
        for t in range(ns):
            if s[t] == e:
                skip = True
        if skip:
            continue
        ra, rb = _find(parent, eu[e]), _find(parent, ev[e])
        if ra != rb:
            parent[ra] = rb
    for i in range(n):
        cmass[i] = 0.0
    for i in range(n):
        cmass[_find(parent, i)] += amass[i]
    for t in range(ns):
        ru, rv = _find(parent, eu[s[t]]), _find(parent, ev[s[t]])
        if ru == rv:
            continue
        for r in (ru, rv):
            done = False   # each root once per S
            for t2 in range(t):
                a2, b2 = _find(parent, eu[s[t2]]), _find(parent, ev[s[t2]])
                if a2 != b2 and (a2 == r or b2 == r):
                    done = True
            if done:
                continue
            pen, nc = 0.0, 0
            for t2 in range(ns):
                a2, b2 = _find(parent, eu[s[t2]]), _find(parent, ev[s[t2]])
                if (a2 == r) != (b2 == r):
                    pen += ebde[s[t2]]
                    nc += 1
            if k >= out_m.size:
                return -1
            out_m[k] = cmass[r]
            out_p[k] = pen
            out_c[k] = nc
            k += 1
    return k


@numba.njit(cache=True)
def _enumerate(n, eu, ev, eblock, ebde, amass, max_cuts, out_m, out_p, out_c):
    """Raw fragments (mass, penalty, cuts) for every pruned bond set of size <= max_cuts; -1 when out_* overflow."""
    E = eu.size
    parent = np.empty(n, np.int64)
    cmass = np.empty(n, np.float64)
    s = np.empty(3, np.int64)
    k = 0
    for a in range(E):
        if eblock[a] < 0:
            s[0] = a
            k = _process(n, eu, ev, ebde, amass, s, 1, parent, cmass, out_m, out_p, out_c, k)
            if k < 0:
                return -1
        if max_cuts < 2:
            continue
        for b in range(a + 1, E):
            ba, bb = eblock[a], eblock[b]
            if (ba < 0 and bb < 0) or (ba >= 0 and ba == bb):
                s[0], s[1] = a, b
                k = _process(n, eu, ev, ebde, amass, s, 2, parent, cmass, out_m, out_p, out_c, k)
                if k < 0:
                    return -1
            if max_cuts < 3:
                continue
            for c in range(b + 1, E):
                bc = eblock[c]
                if ba < 0 and bb < 0 and bc < 0:   # three bridges = three cleavage events (limit: two)
                    continue
                ok = True
                for x in (ba, bb, bc):
                    if x >= 0 and (int(ba == x) + int(bb == x) + int(bc == x)) < 2:
                        ok = False
                if not ok:
                    continue
                s[0], s[1], s[2] = a, b, c
                k = _process(n, eu, ev, ebde, amass, s, 3, parent, cmass, out_m, out_p, out_c, k)
                if k < 0:
                    return -1
    return k


def _graph(mol):
    n = mol.GetNumAtoms()
    amass = np.array([_PT.GetMostCommonIsotopeMass(a.GetSymbol())
                      + a.GetTotalNumHs() * H_MASS for a in mol.GetAtoms()], np.float64)
    bonds = list(mol.GetBonds())
    eu = np.array([b.GetBeginAtomIdx() for b in bonds], np.int64)
    ev = np.array([b.GetEndAtomIdx() for b in bonds], np.int64)
    ebde = np.array([bond_energy(b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol(),
                                 _ORDER.get(b.GetBondType(), 1)) for b in bonds], np.float64)
    # ring systems: atoms joined by ring bonds (a coarse 2-edge-connected block; only used for pruning)
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    ring = [b.IsInRing() for b in bonds]
    for b, r in zip(bonds, ring):
        if r:
            root[find(b.GetBeginAtomIdx())] = find(b.GetEndAtomIdx())
    eblock = np.array([find(b.GetBeginAtomIdx()) if r else -1 for b, r in zip(bonds, ring)], np.int64)
    return n, eu, ev, eblock, ebde, amass


def fragment_table(smiles, max_cuts: int = 3, max_atoms: int = 128, big_bonds: int = 110):
    """(mass, penalty, n_cuts) arrays of the distinct fragment masses (rounded to 1e-5 Da, minimum penalty), the
    molecule included; None for unparsable structures or more than `max_atoms` heavy atoms. Molecules with more than
    `big_bonds` bonds are enumerated with at most 2 cuts (cost grows as bonds^3)."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_atoms:
        return None
    n, eu, ev, eblock, ebde, amass = _graph(mol)
    if eu.size > big_bonds:
        max_cuts = min(max_cuts, 2)
    cap = 32768
    while True:
        out_m, out_p, out_c = np.empty(cap), np.empty(cap), np.empty(cap, np.int64)
        k = _enumerate(n, eu, ev, eblock, ebde, amass, int(max_cuts), out_m, out_p, out_c)
        if k >= 0:
            break
        cap *= 4
    m = np.concatenate([[amass.sum()], out_m[:k]])
    p = np.concatenate([[0.0], out_p[:k]])
    c = np.concatenate([[0], out_c[:k]])
    key = np.round(m, 5)
    order = np.lexsort((p, key))
    key, m, p, c = key[order], m[order], p[order], c[order]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    return m[first], p[first], c[first]


@numba.njit(cache=True)
def _match(peaks, ions, ion_pen, ppm, abs_tol):
    """Lowest ion penalty within tolerance of each (sorted) peak; inf when unexplained. `ions` sorted ascending."""
    out = np.full(peaks.size, np.inf)
    lo = 0
    for i in range(peaks.size):
        tol = max(peaks[i] * ppm * 1e-6, abs_tol)
        while lo < ions.size and ions[lo] < peaks[i] - tol:
            lo += 1
        j = lo
        while j < ions.size and ions[j] <= peaks[i] + tol:
            if ion_pen[j] < out[i]:
                out[i] = ion_pen[j]
            j += 1
    return out


def _carriers(adduct, mode):
    neg = (mode == 'negative') or (isinstance(adduct, str) and adduct.endswith('-'))
    if neg:
        return (-PROTON,)
    out = [PROTON]
    if isinstance(adduct, str):
        for el, m in CARRIERS.items():
            if f'+{el}]' in adduct:
                out.append(m)
    return tuple(out)


def _prep_peaks(mz, it, prec):
    mz = np.asarray(mz, np.float64).ravel()
    it = np.asarray(it, np.float64).ravel()
    n = min(mz.size, it.size)
    mz, it = mz[:n], it[:n]
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - 0.5)
    mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return None
    it = it / it.max()
    keep = it >= 0.01
    mz, it = mz[keep], it[keep]
    if mz.size > MAX_PEAKS:
        top = np.argsort(-it, kind='stable')[:MAX_PEAKS]
        mz, it = mz[top], it[top]
    order = np.argsort(mz, kind='stable')
    mz, it = mz[order], it[order]
    top5 = np.zeros(mz.size, bool)
    top5[np.argsort(-it, kind='stable')[:5]] = True
    w = np.sqrt(it) * mz ** 0.6
    return mz, it, np.sqrt(it), w, top5


class FragScorer:
    """Fragment tables cached by SMILES (LRU, `cache_size`), ion tables by (SMILES, carriers)."""

    def __init__(self, max_cuts: int = 3, ppm: float = 15.0, abs_tol: float = 0.002, h_shift: int = 2,
                 h_pen: float = 0.5, cache_size: int = 50000, max_atoms: int = 128):
        self.max_cuts, self.ppm, self.abs_tol, self.h_shift, self.h_pen = max_cuts, ppm, abs_tol, h_shift, h_pen
        self.cache_size, self.max_atoms = cache_size, max_atoms
        self._frag = OrderedDict()
        self._ions = OrderedDict()

    def _lru(self, cache, key, make):
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        val = make()
        cache[key] = val
        if len(cache) > self.cache_size:
            cache.popitem(last=False)
        return val

    def fragments(self, smiles):
        return self._lru(self._frag, smiles, lambda: fragment_table(smiles, self.max_cuts, self.max_atoms))

    def ions(self, smiles, carriers):
        def make():
            t = self.fragments(smiles)
            if t is None:
                return None
            m, p, _ = t
            ks = np.arange(-self.h_shift, self.h_shift + 1)
            ion = (m[:, None, None] + np.asarray(carriers)[None, :, None] + ks[None, None, :] * H_MASS).ravel()
            pen = (p[:, None, None] + np.zeros(len(carriers))[None, :, None]
                   + self.h_pen * np.abs(ks)[None, None, :]).ravel()
            o = np.argsort(ion, kind='stable')
            return ion[o], pen[o], len(m)
        return self._lru(self._ions, (smiles, carriers), make)

    def _spectra(self, group):
        out = []
        for mz, it, prec, add, mode in zip(group['ms2_mzs'], group['ms2_normalized_intensities'],
                                           group['precursor_mz'], group['adduct'], group['ionization_mode']):
            pk = _prep_peaks(mz, it, float(prec))
            if pk is not None:
                out.append((pk, _carriers(add, mode)))
        return out

    def _one(self, ions, pen, pk):
        mz, it, sq, w, top5 = pk
        best = _match(mz, ions, pen, self.ppm, self.abs_tol)
        ex = np.isfinite(best)
        dec = np.mean([np.sum(sq[np.isfinite(_match(mz + d, ions, pen, self.ppm, self.abs_tol))]) / sq.sum()
                       for d in DECOY_SHIFTS])
        f_sqrt = sq[ex].sum() / sq.sum()
        return (it[ex].sum() / it.sum(), f_sqrt, ex.mean(), ex[top5].mean(),
                float(np.sum(w[ex] * np.exp(-best[ex] / SCORE_TAU)) / w.sum()),
                float(np.sum(sq[ex] * best[ex]) / sq[ex].sum()) if ex.any() else np.nan, dec, f_sqrt - dec)

    def score(self, smiles_list, group: pd.DataFrame) -> pd.DataFrame:
        """FRAG_BASE features of each candidate against the molecule's spectra (`group`: ms2_mzs,
        ms2_normalized_intensities, precursor_mz, adduct, ionization_mode); NaN rows for unusable candidates or
        molecules without usable peaks."""
        spectra = self._spectra(group)
        res = np.full((len(smiles_list), len(FRAG_BASE)), np.nan)
        for i, smi in enumerate(smiles_list):
            vals, nfrag = [], None
            for pk, car in spectra:
                t = self.ions(smi, car)
                if t is None:
                    break
                vals.append(self._one(t[0], t[1], pk))
                nfrag = t[2]
            if vals:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    res[i, :8] = np.nanmean(np.array(vals, float), axis=0)
            if nfrag is None and not spectra:
                t = self.fragments(smi)
                nfrag = len(t[0]) if t is not None else None
            if nfrag is not None:
                res[i, 8] = np.log1p(nfrag)
        return pd.DataFrame(res, columns=FRAG_BASE)


def add_frag_relative(df: pd.DataFrame, by) -> pd.DataFrame:
    """x_rel = x - max(x) and x_rk = 0-based descending rank ('min' ties) within groups `by`, for FRAG_REL_SOURCES.
    NaN stays NaN (and is ignored by max and rank)."""
    out = df.copy()
    g = out.groupby(list(by), sort=False)
    for c in FRAG_REL_SOURCES:
        out[f'{c}_rel'] = out[c] - g[c].transform('max')
        out[f'{c}_rk'] = g[c].rank(ascending=False, method='min') - 1.0
    return out
