"""Recall of two virtual tiers on the same harness truths (scripts/virtual_tier.py recall per-molecule parquets):
per variant and class, any / strict recall of each tier and the gain, the share in the tier but not in today's list,
the c2' molecules far from the library (nearest-library Tanimoto bin 0 of holdout_v3_meta/c2p_bins.parquet), the np2
panel (variant v31np), and the edits of the truths only the second tier reaches (new edits counted separately).

  virtual_tier_compare.py --a v1=reports/lessons/virtual_tier_J1.parquet --b v2=reports/lessons/virtual_tier_J2.parquet \
      --out reports/lessons/virtual_tier_v2_J2.json"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

KEYS = ['variant', 'seed', 'molecule_id']


def rates(df: pd.DataFrame) -> dict:
    out = {'n': int(len(df))}
    for c in ('any', 'strict'):
        out[c] = float(df[c].mean()) if len(df) else None
    if 'in_list' in df and df['in_list'].notna().any():
        gl = df[df['in_list'].notna()]
        out['strict_not_in_list'] = float((gl['strict'] & (gl['in_list'] == 0)).mean())
        out['union_list_strict'] = float(((gl['in_list'] == 1) | gl['strict']).mean())
    out['win_median'] = float(df['win_all'].median()) if len(df) else None
    out['win_p95'] = float(df['win_all'].quantile(0.95)) if len(df) else None
    return out


def new_edit_hits(a: pd.DataFrame, b: pd.DataFrame, new_edits: set) -> dict:
    """Edits on the routes of the truths strict in b but not in a (one count per molecule and edit)."""
    m = a[KEYS + ['strict']].merge(b[KEYS + ['strict', 'edits']], on=KEYS, suffixes=('_a', '_b'))
    gained = m[m['strict_b'] & ~m['strict_a']]
    ex = gained['edits'].fillna('').str.split(';').explode()
    ex = ex[ex != '']
    counts = ex.value_counts().to_dict()
    return {'n_gained': int(len(gained)), 'n_lost': int((m['strict_a'] & ~m['strict_b']).sum()),
            'edits_all': {k: int(v) for k, v in counts.items()},
            'edits_new': {k: int(v) for k, v in counts.items() if k in new_edits},
            'gained_with_a_new_edit': int(gained['edits'].fillna('').map(
                lambda s: any(e in new_edits for e in s.split(';'))).sum())}


def main():
    from casmi.generate import TIER_EDITS
    from casmi.metric import std_ik14
    from casmi.validation import pop_bin
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='name=recall parquet (reference tier)')
    ap.add_argument('--b', required=True, help='name=recall parquet (new tier)')
    ap.add_argument('--c2p-bins', default='data/artifacts/holdout_v3_meta/c2p_bins.parquet')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; refusing to overwrite')
    na, pa = args.a.split('=', 1)
    nb, pb = args.b.split('=', 1)
    a, b = pd.read_parquet(pa), pd.read_parquet(pb)
    bins = pd.read_parquet(args.c2p_bins)
    far = {str(ik)[:14] for ik, p, t in zip(bins['ik'], bins['pop_pct'], bins['near_tani']) if pop_bin(p, t)[1] == 0}
    for df in (a, b):
        df['far'] = df['truth_smiles'].map(lambda s: std_ik14(s) in far)
    rep = {'a': args.a, 'b': args.b, 'groups': {}}
    groups = [(f'{v}_c{c}', (lambda d, v=v, c=c: d[(d['variant'] == v) & (d['cls'] == c)]))
              for v, c in sorted(set(zip(b['variant'], b['cls']))) if v != 'v31np']
    groups += [('v31_c5_far', lambda d: d[(d['variant'] == 'v31') & (d['cls'] == 5) & d['far']]),
               ('v31np_all', lambda d: d[d['variant'] == 'v31np'])]
    print(f'| group | n | {na} any | {nb} any | {na} strict | {nb} strict | Δ strict | {nb} strict & not in list | '
          f'{nb} window median |')
    for name, sel in groups:
        ra, rb = rates(sel(a)), rates(sel(b))
        rep['groups'][name] = {na: ra, nb: rb, 'delta_strict': (rb['strict'] or 0) - (ra['strict'] or 0),
                               'new_edit_hits': new_edit_hits(sel(a), sel(b), set(TIER_EDITS))}
        print(f"| {name} | {rb['n']} | {ra['any']:.3f} | {rb['any']:.3f} | {ra['strict']:.3f} | {rb['strict']:.3f} | "
              f"{rep['groups'][name]['delta_strict']:+.3f} | {rb.get('strict_not_in_list', np.nan):.3f} | "
              f"{rb['win_median']:.0f} |")
    for name in rep['groups']:
        h = rep['groups'][name]['new_edit_hits']
        print(f"{name}: gained {h['n_gained']}, lost {h['n_lost']}, gained with a new edit {h['gained_with_a_new_edit']}; "
              f"new edits {h['edits_new']}")
    Path(args.out).write_text(json.dumps(rep, indent=1, default=float))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
