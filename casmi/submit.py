"""Build and validate submission files."""
import logging
import multiprocessing as mp
from typing import Callable

import pandas as pd

from casmi.metric import identity

log = logging.getLogger(__name__)
MAX_GUESSES = 25

_STATE = {}


def _dedupe(smiles: list) -> list:
    """Keep the first SMILES of each metric identity; drop unparseable or empty entries."""
    out, seen = [], set()
    for s in smiles:
        key = identity(s) if s else None
        if key is not None and key not in seen:
            seen.add(key)
            out.append(s)
    return out[:MAX_GUESSES]


def _call(name: str, mid: str, group) -> list:
    try:
        return _dedupe(list(_STATE[name](group)))
    except Exception as exc:  # one molecule must never sink the whole submission
        log.warning('%s failed for %s: %r', name, mid, exc)
        return []


def _safe_rank(mid: str) -> str:
    group = _STATE['groups'].get(mid)
    if group is None:
        group = _STATE['empty']
    out = _call('rank_fn', mid, group) if len(group) else []
    if not out:
        out = _call('fallback', mid, group) or ['C']
    return ';'.join(out)


def make_submission(test: pd.DataFrame, sample: pd.DataFrame, rank_fn: Callable, workers: int = 4,
                    fallback: Callable = lambda g: ['C']) -> pd.DataFrame:
    _STATE.update(groups={m: g for m, g in test.groupby('molecule_id', sort=False)}, empty=test.iloc[:0],
                  rank_fn=rank_fn, fallback=fallback)
    ids = sample['molecule_id'].tolist()
    if workers > 1:
        with mp.get_context('fork').Pool(workers) as pool:
            smiles = pool.map(_safe_rank, ids, chunksize=1)
    else:
        smiles = [_safe_rank(m) for m in ids]
    _STATE.clear()
    return pd.DataFrame({'molecule_id': ids, 'smiles': smiles})


def validate_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    if list(sub.columns) != ['molecule_id', 'smiles']:
        raise ValueError(f'columns must be molecule_id,smiles, got {list(sub.columns)}')
    if sub['molecule_id'].duplicated().any():
        raise ValueError('repeated molecule_id')
    if sub['molecule_id'].tolist() != sample['molecule_id'].tolist():
        raise ValueError('molecule_id set or order differs from sample_submission')
    if sub['smiles'].isna().any():
        raise ValueError('null smiles')
    for mid, field in zip(sub['molecule_id'], sub['smiles']):
        guesses = field.split(';')
        if not 1 <= len(guesses) <= MAX_GUESSES:
            raise ValueError(f'{mid}: {len(guesses)} guesses')
        if any(not g.strip() for g in guesses):
            raise ValueError(f'{mid}: empty guess')
        keys = [identity(g) for g in guesses]
        valid = [k for k in keys if k is not None]
        if len(valid) != len(set(valid)):
            raise ValueError(f'{mid}: duplicate structures by metric identity')
