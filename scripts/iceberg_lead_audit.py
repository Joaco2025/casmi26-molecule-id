"""Should the ICEBERG stage free the ranker's first row? Paired audit of free against locked (same top, same lam).

On the production ranker's out-of-fold scores and the ICEBERG scores of scripts/iceberg_fuse_oof.py, per class:
the paired Δ (free - locked) with cluster-bootstrap CI, and the leader transitions behind it: `lost` = the locked list
had the truth first and the free one does not (ICEBERG demoted a right leader), `gained` = the free list puts the truth
first where the locked one did not; `*_pts` are the reciprocal-rank points moved by each, `other_pts` the net change of
the remaining molecules (truth moving below the first place).

  iceberg_lead_audit.py --scores runs/2250563/oof.parquet --ice v31=a.parquet,b.parquet v2h=c.parquet,d.parquet \
      --tops 50 100 --lams 0.25 0.5 1 --out reports/lessons/iceberg_lead_audit.json"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402

_SPEC = importlib.util.spec_from_file_location('iceberg_fuse_oof', Path(__file__).resolve().parent / 'iceberg_fuse_oof.py')
fo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fo)


def lead_transitions(locked: dict, free: dict, cls_of: dict) -> dict:
    """Per class: molecules, leaders lost / gained by freeing the first row and the points each moves."""
    out = {}
    for k in sorted(set(locked) & set(free)):
        c = out.setdefault(cls_of[k], {'n': 0, 'lost': 0, 'gained': 0, 'lost_pts': 0.0, 'gained_pts': 0.0,
                                        'other_pts': 0.0})
        a, b = locked[k], free[k]
        c['n'] += 1
        if a == 1.0 and b < 1.0:
            c['lost'] += 1
            c['lost_pts'] += a - b
        elif b == 1.0 and a < 1.0:
            c['gained'] += 1
            c['gained_pts'] += b - a
        else:
            c['other_pts'] += b - a
    return out


def leader_changed(g: pd.DataFrame, ice: dict, top: int, lam: float) -> bool:
    """Does freeing the first row change which candidate the list puts first (truth or not)?"""
    rec = {'smiles': g['smiles'].tolist(), 'score': g['cv'].to_numpy(float)}
    return fo.fused_order(rec, ice, top, lam, False)[0] != rec['smiles'][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--ice', nargs='+', required=True, help='variant=scores.parquet[,more.parquet]')
    ap.add_argument('--tops', nargs='+', type=int, default=[50])
    ap.add_argument('--lams', nargs='+', type=float, default=[0.25, 0.5, 1.0])
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; refusing to overwrite')
    ice_paths = dict(s.split('=', 1) for s in args.ice)
    df = pd.read_parquet(args.scores, columns=['variant', 'seed', 'molecule_id', 'cname', 'ident', 'smiles', 'truth', 'cv'])
    df = df[df['variant'].isin(ice_paths)]
    df = df.sort_values(['variant', 'seed', 'molecule_id', 'cv'], ascending=[True, True, True, False], kind='stable')
    df = df[df.groupby(['variant', 'seed', 'molecule_id'], sort=False).cumcount() < fo.head_rows(args.tops)]
    ice = fo.load_ice(ice_paths)
    configs = {}
    for top in args.tops:
        for lam in args.lams:
            configs[f'lock_top{top}_lam{lam:g}'] = (top, lam, True)
            configs[f'free_top{top}_lam{lam:g}'] = (top, lam, False)
    rr = {c: {} for c in ['base', *configs]}
    moved = {f'top{t}_lam{lam:g}': {} for t in args.tops for lam in args.lams}
    cls_of, cluster = {}, {}
    for (v, seed, mid), g in df.groupby(['variant', 'seed', 'molecule_id'], sort=False):
        key = f'{v}:{seed}:{mid}'
        cls_of[key] = g['cname'].iat[0]
        cluster[key] = g['truth'].iat[0] if isinstance(g['truth'].iat[0], str) else key
        for c, x in fo.molecule_rr(g, ice.get((v, seed, mid), {}), configs).items():
            rr[c][key] = x
        for t in args.tops:
            for lam in args.lams:
                moved[f'top{t}_lam{lam:g}'][key] = leader_changed(g, ice.get((v, seed, mid), {}), t, lam)
    classes = sorted(set(cls_of.values()))
    rep = {'args': vars(args), 'n': len(cls_of), 'weights_v32': fo.W_V32,
           'base_v32': weighted_score(rr['base'], cls_of, fo.W_V32), 'pairs': {}}
    print(f'{len(cls_of)} molecules; base v3.2 {rep["base_v32"]:.4f}', flush=True)
    for top in args.tops:
        for lam in args.lams:
            lk, fr = f'lock_top{top}_lam{lam:g}', f'free_top{top}_lam{lam:g}'
            b = class_weighted_bootstrap(rr[lk], rr[fr], cls_of, fo.W_V32, n=args.n_boot, clusters=cluster)
            per = {k: class_weighted_bootstrap(rr[lk], rr[fr], cls_of, {k: 1.0}, n=args.n_boot, clusters=cluster)
                   for k in classes}
            tr = lead_transitions(rr[lk], rr[fr], cls_of)
            rep['pairs'][f'top{top}_lam{lam:g}'] = {'v32_delta': b, 'class_delta': per, 'transitions': tr,
                                                      'leader_changed': {k: float(np.mean([x for m, x in moved[f'top{top}_lam{lam:g}'].items() if cls_of[m] == k])) for k in classes}}
            print(f'\n## top {top}, lam {lam:g}: free - locked, v3.2 {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}]')
            print('leader changed: ' + ', '.join(f'{k} {v:.3f}' for k, v in rep['pairs'][f'top{top}_lam{lam:g}']['leader_changed'].items()))
            print('| class | n | Δ [IC95] | leaders lost | leaders gained | pts lost | pts gained | other pts |')
            print('|---|---|---|---|---|---|---|---|')
            for k in classes:
                t, d = tr[k], per[k]
                print(f'| {k} | {t["n"]} | {d["diff"]:+.4f} [{d["lo"]:+.4f}, {d["hi"]:+.4f}] | {t["lost"]} | '
                      f'{t["gained"]} | {t["lost_pts"]:.1f} | {t["gained_pts"]:.1f} | {t["other_pts"]:+.1f} |', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
