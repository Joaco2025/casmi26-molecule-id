"""Phase-1 rule ranker: library matches first, then the mass-matched pool ordered by the popularity prior."""
import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from casmi.analogs import analog_score
from casmi.chem import ADDUCT_DELTA, neutral_mass
from casmi.fingerprints import morgan_packed
from casmi.metric import identity, std_ik14
from casmi.spectra import clean_peaks

log = logging.getLogger(__name__)
PROTON = ADDUCT_DELTA['[M+H]+']
PPM_LADDER = (10.0, 20.0, 50.0)
SHORTLIST = 60
MAX_OUT = 25


@dataclass(frozen=True)
class RankWeights:
    """Linear score weights; `in_train` is deliberately not a weight (it would leak holdout truths)."""
    pop: float = 1.0
    coconut: float = 1.0
    lib: float = 2.0
    analog: float = 0.0

    @classmethod
    def parse(cls, spec: str) -> 'RankWeights':
        """Parse 'pop=1,coconut=0,lib=2,analog=3'; missing keys keep their defaults."""
        vals = {}
        for part in spec.split(','):
            key, sep, val = part.strip().partition('=')
            if not sep or key not in cls.__dataclass_fields__:
                raise ValueError(f'invalid rank weight {part!r}; keys: pop, coconut, lib, analog')
            try:
                vals[key] = float(val)
                finite = math.isfinite(vals[key])
            except ValueError:
                raise ValueError(f'invalid rank weight value in {part!r}') from None
            if not finite:
                raise ValueError(f'rank weight must be finite in {part!r}')
        return cls(**vals)


def molecule_mass(group: pd.DataFrame):
    masses = [neutral_mass(p, a) for p, a in zip(group['precursor_mz'], group['adduct'])]
    masses = [m for m in masses if m is not None]
    if masses:
        return float(np.median(masses))
    sign = np.where(group['ionization_mode'] == 'negative', 1.0, -1.0)
    return float(np.median(group['precursor_mz'].to_numpy() + sign * PROTON))


def _pool(idx, mass, exclude_ik14) -> pd.DataFrame:
    for tol in PPM_LADDER:
        df = idx.query(mass, tol, exclude_ik14=exclude_ik14)
        if len(df):
            return df
    df = idx.nearest(mass, MAX_OUT)
    return df[~df['ik14'].isin(exclude_ik14 or set())]


def library_hits(group: pd.DataFrame, lib, mass: float, exclude_rows=None) -> pd.DataFrame:
    """Query each ionization mode with its own spectra; keep the best cosine per structure."""
    parts = []
    for mode, g in group.groupby('ionization_mode', sort=True):
        spectra = [clean_peaks(a, b, p) for a, b, p in
                   zip(g['ms2_mzs'], g['ms2_normalized_intensities'], g['precursor_mz'])]
        parts.append(lib.query([s for s in spectra if s[0].size], mass, mode, exclude_rows=exclude_rows))
    hits = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else parts[0]
    hits = hits.sort_values('lib_cos', ascending=False, kind='stable').drop_duplicates('ik')
    return hits.reset_index(drop=True)


def analog_neighbours(group: pd.DataFrame, analogs, lib, exclude_lib_ik=None) -> pd.DataFrame:
    """Spectral analogs per ionization mode; best mcos per structure (columns ik, smiles, mcos, matched)."""
    parts = []
    for mode, g in group.groupby('ionization_mode', sort=True):
        spectra = [clean_peaks(a, b, p) + (p,) for a, b, p in
                   zip(g['ms2_mzs'], g['ms2_normalized_intensities'], g['precursor_mz'])]
        spectra = [s for s in spectra if s[0].size]
        if spectra:
            parts.append(analogs.query(spectra, mode, lib, exclude_ik=exclude_lib_ik))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame({'ik': [], 'smiles': [], 'mcos': [], 'matched': []})
    hits = pd.concat(parts, ignore_index=True)
    return hits.sort_values('mcos', ascending=False, kind='stable').drop_duplicates('ik').reset_index(drop=True)


def rank_molecule(group: pd.DataFrame, lib, idx, tau: float = 0.80, exclude_rows=None,
                  exclude_ik14=None, exclude_ident=None,
                  weights: RankWeights = RankWeights(), analogs=None, exclude_lib_ik=None) -> list:
    mass = molecule_mass(group)
    hits = library_hits(group, lib, mass, exclude_rows)

    first = hits[hits['lib_cos'] >= tau]['smiles'].tolist()
    pool = _pool(idx, mass, exclude_ik14)
    lib_cos = {}
    for smi, cos in zip(hits['smiles'], hits['lib_cos']):
        lib_cos.setdefault(std_ik14(smi), (cos, smi))
    score = pool['pop'].to_numpy(float) * weights.pop + pool['in_coconut'].to_numpy(float) * weights.coconut + \
        weights.lib * np.array([lib_cos.get(k, (0.0, None))[0] for k in pool['ik14']])
    rest = pd.DataFrame({'smiles': pool['smiles'], 'score': score})
    only_lib = [(s, weights.lib * c) for k, (c, s) in lib_cos.items() if k not in set(pool['ik14'])]
    if analogs is not None and weights.analog != 0:
        try:   # a broken analog index must degrade to the non-analog ranking, not to the nearest-mass fallback
            neigh = analog_neighbours(group, analogs, lib, exclude_lib_ik)
            if len(neigh):
                fps = morgan_packed(rest['smiles'].tolist() + [s for s, _ in only_lib])
                bonus = weights.analog * analog_score(fps, morgan_packed(neigh['smiles'].tolist()),
                                                      neigh['mcos'].to_numpy(float))
                new_scores = rest['score'].to_numpy(float) + bonus[:len(rest)]
                new_only = [(s, v + b) for (s, v), b in zip(only_lib, bonus[len(rest):])]
                rest['score'], only_lib = new_scores, new_only
        except (ValueError, MemoryError) as exc:
            log.warning('analog bonus skipped for %s: %s', group['molecule_id'].iat[0]
                        if 'molecule_id' in group and len(group) else '?', exc)
    if only_lib:
        rest = pd.concat([rest, pd.DataFrame(only_lib, columns=['smiles', 'score'])], ignore_index=True)
    rest = rest.sort_values('score', ascending=False, kind='stable')['smiles'].tolist()

    out, seen = [], set(exclude_ident or ())
    for smi in (first + rest)[:SHORTLIST]:
        key = identity(smi)
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(smi)
        if len(out) == MAX_OUT:
            break
    return out
