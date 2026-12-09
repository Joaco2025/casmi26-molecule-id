"""Identity-twin evidence merge (reports/lessons/identity_audit_2026-11-29.md).

Rows of one molecule's scored list that share the metric identity (casmi.metric.identity: tautomer-canonical,
stereo-free InChIKey14) but have different standard InChIKeys carry separate evidence (library cosine, popularity,
COCONUT / pool membership). The merge gives every row of an identity group the group max of INFO_COLS before the
ranker scores the list. It is switched on per model by <model dir>/twins.json, e.g. {"merge": "M2"}:

  M1  merge only among non-generated rows (pool + library-only)
  M2  merge among all rows, generated candidates included

Without twins.json nothing changes. `merge_twins` is the exact definition the audit used to build the merged
training exports (scripts/identity_audit.py), so training-time and inference-time features agree: the *_rel columns
of the merged sources are shifted by the same delta (the molecule max cannot rise: merged values come from rows of
the same molecule), rule_score by pop + 2 * lib_cos (production weights), and a row whose old value is NaN takes the
new value with its derived columns unchanged.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

INFO_COLS = ['lib_cos', 'lib_matched', 'in_pool', 'pop', 'log_nsid', 'log_npmid', 'in_coconut']
REL_OF = {'pop': 'pop_rel', 'lib_cos': 'lib_cos_rel'}
RULE_W = {'pop': 1.0, 'lib_cos': 2.0}
MODES = ('M1', 'M2')


def read_twins_config(directory):
    """twins.json of a model dir ({"merge": "M1"|"M2"}), or None when absent, unreadable or of an unknown mode (no
    merge: unchanged behaviour)."""
    try:
        cfg = json.loads((Path(directory) / 'twins.json').read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict) or cfg.get('merge') not in MODES:
        return None
    return cfg


def merge_twins(df: pd.DataFrame, mask=None, cols=INFO_COLS, keys=('seed', 'molecule_id', 'ident'),
                ident='ident') -> pd.DataFrame:
    """Copy of `df` where every row of an identity group (`keys`; rows with a null `ident` column never merge)
    restricted to `mask` takes the group max of `cols` (NaN ignored), *_rel and rule_score shifted by the same delta."""
    out = df.copy()
    sel = out[ident].notna().to_numpy(copy=True)
    if mask is not None:
        sel = sel & np.asarray(mask, bool)
    sub = out.loc[sel]
    by = [sub[k] for k in keys]
    for c in [c for c in cols if c in out.columns]:
        old = out.loc[sel, c].to_numpy(float)
        new = sub.groupby(by, sort=False)[c].transform('max').to_numpy(float)
        new = np.where(np.isnan(new), old, new)
        delta = np.where(np.isnan(old), 0.0, new - np.nan_to_num(old))
        out.loc[sel, c] = new
        rel = REL_OF.get(c)
        if rel in out.columns:
            out.loc[sel, rel] = out.loc[sel, rel].to_numpy(float) + delta
        if 'rule_score' in out.columns and c in RULE_W:
            out.loc[sel, 'rule_score'] = out.loc[sel, 'rule_score'].to_numpy(float) + RULE_W[c] * delta
    return out


def identities(smiles) -> list:
    """Metric identity of each SMILES (casmi.metric.identity, LRU-cached per process; None when unparsable)."""
    from casmi.metric import identity
    return [identity(s) for s in smiles]


def skeleton_key(smiles):
    """Canonical SMILES of the heavy-atom graph with every bond single, no aromaticity, charge, isotope, hydrogens or
    stereo; None when unparsable. Tautomer canonicalization only moves hydrogens and bond orders (and stereo is
    stripped by the metric), so two SMILES with the same metric identity have the same key: a row whose key is unique
    in the list cannot have a twin, and its (expensive) identity is not needed. Cheap: one parse, no tautomer search."""
    from rdkit import Chem
    if not isinstance(smiles, str):
        return None
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        rw = Chem.RWMol(Chem.RemoveAllHs(m, sanitize=False))   # also the explicit / isotopic H atoms
        for a in rw.GetAtoms():
            a.SetFormalCharge(0)
            a.SetIsotope(0)
            a.SetIsAromatic(False)
            a.SetNumExplicitHs(0)
            a.SetNoImplicit(True)
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        for b in rw.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
            b.SetStereo(Chem.BondStereo.STEREONONE)
        rw.UpdatePropertyCache(strict=False)
        return Chem.MolToSmiles(rw, canonical=True, isomericSmiles=False)
    except (ValueError, RuntimeError, TypeError):
        return None


def twin_identities(smiles) -> list:
    """Metric identity of the rows that can have a twin (skeleton_key shared with another row), None for the others.
    merge_twins on these gives the same result as on the identities of every row."""
    smiles = list(smiles)
    keys = [skeleton_key(s) for s in smiles]
    counts = pd.Series([k for k in keys if k is not None], dtype=object).value_counts()
    need = [k is not None and counts.get(k, 0) > 1 for k in keys]
    from casmi.metric import identity
    return [identity(s) if n else None for s, n in zip(smiles, need)]


def merge_molecule(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """The scored rows of ONE molecule after the twin merge of `cfg` (twins.json); `df` itself when cfg is empty.
    Same columns and row order as `df` (the identity column is only used internally). Identities are computed only
    for rows that can have a twin (twin_identities) unless cfg["prefilter"] is false (every row)."""
    if not cfg:
        return df
    mode = cfg.get('merge')
    if mode not in MODES:
        raise ValueError(f'unknown twins merge {mode!r}')
    if len(df) == 0:
        return df
    smiles = df['smiles'].tolist()
    ids = twin_identities(smiles) if cfg.get('prefilter', True) else identities(smiles)
    work = df.assign(_twin_ident=ids, _twin_grp=0)
    mask = None
    if mode == 'M1' and 'is_generated' in work:
        mask = np.nan_to_num(work['is_generated'].to_numpy(float)) == 0
    out = merge_twins(work, mask, keys=('_twin_grp', '_twin_ident'), ident='_twin_ident')
    out = out.drop(columns=['_twin_ident', '_twin_grp'])
    out.attrs = dict(df.attrs)
    return out
