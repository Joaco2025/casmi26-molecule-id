"""Phase-1 rule ranker: library matches first, then the mass-matched pool ordered by the popularity prior."""
import logging
import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from casmi import sidefeat
from casmi.analogs import analog_score_from_matrix
from casmi.chem import ADDUCT_DELTA, neutral_mass
from casmi.fingerprints import morgan_packed, tanimoto_matrix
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


BASE_FEATURES = ['lib_cos', 'lib_matched', 'in_pool', 'analog_score', 'nb_n', 'nb_mcos_max', 'nb_mcos_mean',
                 'nb_tani_max', 'nb_tani_top1', 'pop', 'log_nsid', 'log_npmid', 'in_coconut', 'mass_err_ppm',
                 'n_pool', 'n_same_formula', 'frac_same_formula', 'is_pos', 'n_spectra', 'adduct_code',
                 'rule_score', 'rule_rank']


def candidate_frame(group: pd.DataFrame, lib, idx, tau: float = 0.80, exclude_rows=None, exclude_ik14=None,
                    weights: RankWeights = RankWeights(), analogs=None, exclude_lib_ik=None):
    """Every candidate (mass pool + library hits outside it) with per-candidate features, sorted by rule score.

    Returns (first, frame): `first` are the library SMILES with lib_cos >= tau; `frame.attrs['fps']` holds the
    packed Morgan fingerprints, row-aligned with `frame` (`fp_row` indexes it). `in_train` is never a feature."""
    mass = molecule_mass(group)
    hits = library_hits(group, lib, mass, exclude_rows)
    first = hits[hits['lib_cos'] >= tau]['smiles'].tolist()
    pool = _pool(idx, mass, exclude_ik14)
    lib_hit = {}
    for smi, cos, nm in zip(hits['smiles'], hits['lib_cos'], hits['lib_matched']):
        lib_hit.setdefault(std_ik14(smi), (float(cos), smi, float(nm)))
    pool_ik = pool['ik14'].tolist()
    pool_set = set(pool_ik)
    only_lib = [(k, v) for k, v in lib_hit.items() if k not in pool_set]

    smiles = pool['smiles'].tolist() + [v[1] for _, v in only_lib]
    n_pool = len(pool)
    n_all = len(smiles)
    fps = morgan_packed(smiles)
    cos = np.array([lib_hit.get(k, (0.0,))[0] for k in pool_ik] + [v[0] for _, v in only_lib], float)
    matched = np.array([lib_hit.get(k, (0.0, None, 0.0))[2] for k in pool_ik] + [v[2] for _, v in only_lib], float)
    pad = np.zeros(n_all - n_pool)
    pop = np.concatenate([pool['pop'].to_numpy(float), pad])
    coco = np.concatenate([pool['in_coconut'].to_numpy(float), pad])
    log_sid = np.concatenate([np.log1p(pool['n_sid'].to_numpy(float)), pad])
    log_pm = np.concatenate([np.log1p(pool['n_pmid'].to_numpy(float)), pad])
    mass_err = np.concatenate([(pool['mono_mass'].to_numpy(float) - mass) / mass * 1e6, np.full(n_all - n_pool, np.nan)])
    formula = pool['formula'].tolist() + [''] * (n_all - n_pool)
    score = pop * weights.pop + coco * weights.coconut + weights.lib * cos

    bonus, nb_n = np.zeros(n_all), 0
    nb_tani_max, nb_tani_top1, mcos_max, mcos_mean = np.zeros(n_all), np.zeros(n_all), 0.0, 0.0
    if analogs is not None:
        try:   # a broken analog index must degrade to the non-analog ranking, not to the nearest-mass fallback
            neigh = analog_neighbours(group, analogs, lib, exclude_lib_ik)
            if len(neigh):
                neigh_fps = morgan_packed(neigh['smiles'].tolist())
                mcos = neigh['mcos'].to_numpy(float)
                t = tanimoto_matrix(neigh_fps, fps)   # (n_neigh, n_cand): blocks run over the candidates
                bonus = analog_score_from_matrix(t, mcos)
                nb_tani_max, nb_tani_top1 = (t.max(0).astype(float) if n_all else np.zeros(0)), \
                    t[int(np.argmax(mcos))].astype(float)
                nb_n, mcos_max, mcos_mean = len(neigh), float(mcos.max()), float(mcos.mean())
        except (ValueError, MemoryError) as exc:
            bonus, nb_n, mcos_max, mcos_mean = np.zeros(n_all), 0, 0.0, 0.0
            nb_tani_max, nb_tani_top1 = np.zeros(n_all), np.zeros(n_all)
            log.warning('analog bonus skipped for %s: %s', group['molecule_id'].iat[0]
                        if 'molecule_id' in group and len(group) else '?', exc)
    if weights.analog != 0:
        score = score + weights.analog * bonus

    formula_counts = pd.Series(formula[:n_pool]).value_counts()
    n_same = np.array([formula_counts.get(f, 0) if i < n_pool else 0 for i, f in enumerate(formula)], float)
    adducts = list(ADDUCT_DELTA)
    top_adduct = group['adduct'].mode().iat[0] if len(group) and group['adduct'].notna().any() else None
    frame = pd.DataFrame({
        'smiles': smiles, 'ik14': pool_ik + [k for k, _ in only_lib], 'formula': formula,
        'lib_cos': cos, 'lib_matched': matched, 'in_pool': (np.arange(n_all) < n_pool).astype(float),
        'analog_score': bonus, 'nb_n': float(nb_n), 'nb_mcos_max': mcos_max, 'nb_mcos_mean': mcos_mean,
        'nb_tani_max': nb_tani_max, 'nb_tani_top1': nb_tani_top1, 'pop': pop, 'log_nsid': log_sid,
        'log_npmid': log_pm, 'in_coconut': coco, 'mass_err_ppm': mass_err, 'n_pool': float(n_pool),
        'n_same_formula': n_same, 'frac_same_formula': n_same / max(n_pool, 1),
        'is_pos': float((group['ionization_mode'] == 'positive').mean() >= 0.5) if len(group) else 0.0,
        'n_spectra': float(len(group)),
        'adduct_code': float(adducts.index(top_adduct) if top_adduct in ADDUCT_DELTA else len(adducts)),
        'rule_score': score})
    order = frame['rule_score'].sort_values(ascending=False, kind='stable').index.to_numpy()
    frame = frame.loc[order].reset_index(drop=True)
    frame['rule_rank'] = np.arange(len(frame), dtype=float)
    frame['fp_row'] = np.arange(len(frame))
    sidefeat.add(frame)                       # no-op unless the model in use carries a side table
    frame.attrs['fps'] = fps[order]
    return first, frame


def assemble(first: list, ordered: list, exclude_ident=None) -> list:
    """Identity-deduplicated top MAX_OUT of the first SHORTLIST of first + ordered."""
    out, seen = [], set(exclude_ident or ())
    for smi in (first + ordered)[:SHORTLIST]:
        key = identity(smi)
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(smi)
        if len(out) == MAX_OUT:
            break
    return out


def ltr_order(first, frame, ltr, exclude_ident=None, enc_probs=None):
    """Learned order: the first `ltr.k` rule-ranked rows are rescored (relative features computed within that
    window, as in training), the rest keep the rule order after them. Any failure falls back to the rule order.

    Encoder features (ENC_FEATURES) are computed only when the model asks for them. With `enc_probs` None (molecule
    without a usable spectrum) they are 0, the same value the training rows of such molecules got."""
    if getattr(ltr, '_disabled_pid', None) == os.getpid():   # latched: one warning and one attempt per process
        return assemble(first, frame['smiles'].tolist(), exclude_ident)
    if len(frame) == 0:   # nothing to rescore: rule order, not a model failure (no latch)
        return assemble(first, frame['smiles'].tolist(), exclude_ident)
    try:
        from casmi.ltr import ENC_FEATURES, add_relative, encoder_features, rerank   # lazy: lightgbm only with a model
        head = frame.iloc[:ltr.k].assign(_grp=0)
        if any(f in ENC_FEATURES for f in getattr(ltr, 'features', ())):
            if enc_probs is None:
                enc = {'enc_cos': np.zeros(len(head)), 'enc_tani': np.zeros(len(head))}
            else:
                enc = encoder_features(frame.attrs['fps'][head['fp_row'].to_numpy()], enc_probs)
            head = head.assign(**enc)
        scores = np.asarray(ltr.predict(add_relative(head, ['_grp'])), float)
        if scores.shape != (len(head),) or not np.isfinite(scores).all():
            raise ValueError(f'bad LTR scores shape {scores.shape} for {len(head)} rows')
        full = np.concatenate([scores, np.full(len(frame) - len(head), -np.inf)])   # tail: rule order via rule_rank
        return rerank(first, frame, full, exclude_ident)
    except Exception as exc:   # noqa: BLE001 - a broken model must never cost a molecule
        log.warning('LTR rerank failed, using rule order for the rest of this process: %s: %s', type(exc).__name__, exc)
        try:
            ltr._disabled_pid = os.getpid()
        except Exception:   # noqa: BLE001 - an unsettable attribute only costs the latch
            pass
        return assemble(first, frame['smiles'].tolist(), exclude_ident)


def rank_molecule(group: pd.DataFrame, lib, idx, tau: float = 0.80, exclude_rows=None,
                  exclude_ik14=None, exclude_ident=None,
                  weights: RankWeights = RankWeights(), analogs=None, exclude_lib_ik=None,
                  ltr=None, enc_probs=None) -> list:
    """Rule ranking, or the learned reranker when `ltr` (an LTRModel) is given. `enc_probs` (2048,) are the encoder's mean
    bit probabilities for this molecule; they are used only if the model lists ENC_FEATURES (None -> zeros)."""
    first, frame = candidate_frame(group, lib, idx, tau, exclude_rows, exclude_ik14, weights, analogs, exclude_lib_ik)
    if ltr is None:
        return assemble(first, frame['smiles'].tolist(), exclude_ident)
    return ltr_order(first, frame, ltr, exclude_ident, enc_probs)
