"""ICEBERG isomer-judge stage of inference (docs/gcons_apuesta_gpu.md): leader-safe re-ordering of the ranker's top.

Pass 1 (the normal ranking) dumps, per molecule, the gated library prefix and the first SHORTLIST scored rows in
ranker order with their scores (casmi.gen_rank._dump_head, enabled by setting gen_rank.DUMP_DIR). ICEBERG then scores
the first `top` of those rows out of process (scripts/iceberg_score.py, GPU, separate Python), and here the head
gets z(ranker) + lam * z(ICEBERG entropy similarity) with the ranker's first row locked (the formula of
scripts/fuse_eval.py with --lock-first); rows beyond the head keep their order below it, and the list is rebuilt with
ranker.assemble exactly as casmi.ltr.rerank builds it. A molecule whose dump does not reproduce its submitted list
(backup path, placeholder, de novo stage) is left untouched. Nothing here imports torch; nothing here knows truth."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPECTRA_COLS = ['seed', 'molecule_id', 'adduct', 'precursor_mz', 'collision_energy_ev', 'ms2_mzs',
                'ms2_normalized_intensities']


def _z(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros(len(x))
    sd = x[ok].std()
    return np.where(ok, (x - x[ok].mean()) / sd, 0.0) if sd > 0 else np.zeros(len(x))


def _zd(d: dict) -> dict:
    """z-scores of the finite values of {smiles: score}; empty when fewer than 2 or no spread."""
    ok = {s: float(v) for s, v in d.items() if v is not None and np.isfinite(v)}
    if len(ok) < 2:
        return {}
    x = np.array(list(ok.values()))
    sd = x.std()
    return {s: (v - x.mean()) / sd for s, v in ok.items()} if sd > 0 else {}


def combine_signals(ice: dict, gla: dict, mode: str, w: float = 1.0) -> dict:
    """One isomer signal from ICEBERG and GLACIER scores ({smiles: entropy similarity}) of one molecule.
    blend: z(ice) + w * z(gla), each term only where that model scored (NaN where neither did);
    gla_first: z(gla) where GLACIER scored, else z(ice) (the public E006 order: GLACIER, then ICEBERG)."""
    zi, zg = _zd(ice), _zd(gla)
    out = {}
    for s in {**ice, **gla}:
        if mode == 'blend':
            parts = ([zi[s]] if s in zi else []) + ([float(w) * zg[s]] if s in zg else [])
            out[s] = float(sum(parts)) if parts else np.nan
        elif mode == 'gla_first':
            out[s] = zg[s] if s in zg else zi.get(s, np.nan)
        else:
            raise ValueError(f'unknown mode {mode}')
    return out


def fused_order(rec: dict, ice: dict, top: int, lam: float, lock_first: bool = True) -> list:
    """Scored rows of `rec` (ranker order) re-ordered: the first `top` by z(score) + lam * z(ice) (missing = mean),
    the ranker's first row kept first when lock_first; the rest below in ranker order."""
    smiles = list(rec['smiles'])
    n = len(smiles)
    h = min(int(top), n)
    if h < 2:
        return smiles
    base = np.asarray(rec['score'], float)[:h]
    sig = np.array([ice.get(s, np.nan) for s in smiles[:h]], float)
    f = _z(base) + float(lam) * _z(sig)
    if lock_first:
        f[0] = f.max() + 1.0
    order = np.lexsort((np.arange(h), -f))   # ties keep ranker order
    return [smiles[i] for i in order] + smiles[h:]


def final_list(rec: dict, ice: dict, top: int, lam: float, lock_first: bool = True) -> list:
    from casmi.ranker import assemble
    return assemble(list(rec.get('first') or []), fused_order(rec, ice, top, lam, lock_first))


def head_frame(records, top: int) -> pd.DataFrame:
    """cands.parquet of scripts/iceberg_score.py for the heads (seed 0, base_rank = position in ranker order)."""
    rows = [{'seed': 0, 'molecule_id': r['molecule_id'], 'smiles': s, 'base_rank': i, 'base_score': float(sc)}
            for r in records for i, (s, sc) in enumerate(zip(r['smiles'][:int(top)], r['score'][:int(top)]))]
    return pd.DataFrame(rows, columns=['seed', 'molecule_id', 'smiles', 'base_rank', 'base_score'])


def spectra_frame(test: pd.DataFrame) -> pd.DataFrame:
    sp = test.copy()
    sp['seed'] = 0
    return sp[[c for c in SPECTRA_COLS if c in sp.columns]].reset_index(drop=True)


def read_dumps(directory) -> list:
    """Records of every dump_*.jsonl under `directory` (one per molecule; a later line replaces an earlier one)."""
    out = {}
    for f in sorted(Path(directory).glob('dump_*.jsonl')):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r['molecule_id']] = r
    return list(out.values())


def read_config(directory):
    """iceberg.json of a model / assets dir ({"top", "lam", "lock_first", "batch", "workers", "budget_s"}), or None."""
    try:
        cfg = json.loads((Path(directory) / 'iceberg.json').read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    return {'top': 50, 'lam': 1.0, 'lock_first': True, **cfg}


def apply_stage(sub: pd.DataFrame, records, ice_scores: pd.DataFrame, cfg: dict, column: str = 'ice_ent'):
    """(new submission, stats). Only molecules with a record that reproduces their submitted list are rewritten."""
    from casmi.ranker import assemble
    top, lam, lock = int(cfg.get('top', 50)), float(cfg.get('lam', 1.0)), bool(cfg.get('lock_first', True))
    ice = {}
    if len(ice_scores):
        for mid, g in ice_scores.groupby('molecule_id', sort=False):
            ice[mid] = dict(zip(g['smiles'], g[column].astype(float)))
    pos = {m: i for i, m in enumerate(sub['molecule_id'])}
    new = sub.copy()
    stats = {'molecules': 0, 'changed': 0, 'changed_top1': 0, 'mismatch': 0, 'no_scores': 0}
    for r in records:
        i = pos.get(r['molecule_id'])
        if i is None:
            continue
        current = str(sub['smiles'].iat[i]).split(';')
        if assemble(list(r.get('first') or []), list(r['smiles'])) != current:
            stats['mismatch'] += 1
            continue
        sc = ice.get(r['molecule_id'], {})
        if not any(np.isfinite(v) for v in sc.values()):
            stats['no_scores'] += 1
            continue
        stats['molecules'] += 1
        out = final_list(r, sc, top, lam, lock)
        if out != current:
            stats['changed'] += 1
            stats['changed_top1'] += int(out[0] != current[0])
            new.iat[i, new.columns.get_loc('smiles')] = ';'.join(out)
    return new, stats
