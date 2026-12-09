"""Rank-1 overlay from an external spectral library (GNPS MULTIPLEX-SYNTHESIS), applied to a finished submission.

Rule (the public lineage's, measured on the harness in reports/lessons/gnps_e180x_diag_2026-11-28.md): for each
molecule, the best external hit within the mass window goes to rank 1 when its cosine >= tau with >= min_matched peaks
and no own-library structure matches with cosine >= own_max; a hit in [band_lo, tau) goes to rank 2. The inserted
structure replaces any entry of the same metric identity already in the list; the list stays <= 25.

This file is also shipped standalone inside the overlay Kaggle dataset (the kernel loads it by path), so it imports
only from casmi modules that the 0.353 assets already carry."""
import time

import numpy as np

from casmi.metric import identity

DEFAULT_CFG = {'tau': 0.80, 'band_lo': 0.72, 'min_matched': 4, 'own_max': 0.90, 'max_guesses': 25}


def choose_slot(cos, matched, own_cos, cfg) -> int | None:
    c = {**DEFAULT_CFG, **(cfg or {})}
    if cos is None or not np.isfinite(cos) or matched < c['min_matched'] or own_cos >= c['own_max']:
        return None
    if cos >= c['tau']:
        return 1
    return 2 if cos >= c['band_lo'] else None


def insert_at(guesses: list, smiles: str, slot: int, max_n: int = 25) -> list:
    key = identity(smiles)
    if key is None:
        return list(guesses)
    rest = [g for g in guesses if identity(g) != key]
    pos = min(max(slot - 1, 0), len(rest))
    return (rest[:pos] + [smiles] + rest[pos:])[:max_n]


def apply_overlay(sub, test, ext_lib, own_lib, cfg=None):
    """(new submission, stats). Molecules without spectra or without an external hit are left as they are."""
    from casmi.ranker import library_hits, molecule_mass
    c = {**DEFAULT_CFG, **(cfg or {})}
    t0 = time.time()
    groups = {m: g for m, g in test.groupby('molecule_id', sort=False)}
    new = sub.copy()
    col = new.columns.get_loc('smiles')
    stats = {'molecules': 0, 'with_ext_hit': 0, 'rank1': 0, 'rank2': 0, 'changed': 0, 'changed_top1': 0}
    for i, mid in enumerate(sub['molecule_id']):
        g = groups.get(mid)
        if g is None or not len(g):
            continue
        mass = molecule_mass(g)
        if mass is None:
            continue
        stats['molecules'] += 1
        ext = library_hits(g, ext_lib, mass)
        if not len(ext):
            continue
        stats['with_ext_hit'] += 1
        own = library_hits(g, own_lib, mass)
        own_cos = float(own['lib_cos'].max()) if len(own) else 0.0
        slot = choose_slot(float(ext['lib_cos'].iat[0]), float(ext['lib_matched'].iat[0]), own_cos, c)
        if slot is None:
            continue
        stats[f'rank{slot}'] += 1
        current = str(sub['smiles'].iat[i]).split(';')
        out = insert_at(current, ext['smiles'].iat[0], slot, int(c['max_guesses']))
        if out != current:
            stats['changed'] += 1
            stats['changed_top1'] += int(out[0] != current[0])
            new.iat[i, col] = ';'.join(out)
    stats['seconds'] = round(time.time() - t0, 1)
    return new, stats
