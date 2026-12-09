"""Harness value of the ICEBERG stage (casmi.iceberg_stage) on the production ranker's out-of-fold scores.

For every molecule of an ltr_union_cv.py --dump-scores parquet (column `cv`, no library prefix as cv_none, the
production prefix policy "none"), the rows are ordered by `cv`, the first `top` are re-ordered with the very
function of the kernel (iceberg_stage.fused_order: z(cv) + lam * z(ice_ent), rank 1 locked unless --free), and the
list is cut as ranker.assemble cuts it (first SHORTLIST rows, identity-deduplicated, 25 guesses), using the export's
identities. ICEBERG scores come from scripts/iceberg_score.py on the same exports (rows it did not score count as the
mean). Reports per-class MRR, the v3.2 estimate and paired cluster-bootstrap deltas against the ranker alone.

  iceberg_fuse_oof.py --scores runs/2250563/oof.parquet --ice v31=runs/A/iceberg/scores.parquet \
      v2h=runs/B/iceberg/scores.parquet --tops 25 50 --lams 0.25 0.5 1 2 --out reports/lessons/iceberg_fuse.json"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.iceberg_stage import combine_signals, fused_order  # noqa: E402
from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402
from iceberg_oof_cands import merge_scores  # noqa: E402

SHORTLIST, MAX_OUT = 60, 25
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}


def list_rr(smiles_order, ident_of, truth) -> float:
    """1/position of the truth in the identity-deduplicated first SHORTLIST rows (0 beyond MAX_OUT or absent)."""
    seen, pos = set(), 0
    for s in smiles_order[:SHORTLIST]:
        k = ident_of.get(s)
        if k is None or k in seen:
            continue
        seen.add(k)
        pos += 1
        if k == truth:
            return 1.0 / pos
        if pos == MAX_OUT:
            break
    return 0.0


def head_rows(tops) -> int:
    """OOF rows kept per molecule: the SHORTLIST the list is cut from, or more when a config re-orders deeper (the
    fused order of the first `top` rows is cut to SHORTLIST afterwards, as the kernel stage does)."""
    return max(SHORTLIST, max(tops))


def load_ice(paths: dict, col: str = 'ice_ent') -> dict:
    """{(variant, seed, molecule_id): {smiles: score}} from variant -> 'a.parquet[,b.parquet...]' (merged, the
    first finite score wins); `col` is ice_ent for ICEBERG, gla_ent for GLACIER."""
    ice = {}
    for v, spec in paths.items():
        s = merge_scores([pd.read_parquet(p, columns=['seed', 'molecule_id', 'smiles', col]).rename(columns={col: 'ice_ent'})
                          for p in spec.split(',')])
        for (seed, mid), g in s.groupby(['seed', 'molecule_id'], sort=False):
            ice[(v, seed, mid)] = dict(zip(g['smiles'], g['ice_ent'].astype(float)))
    return ice


def parse_mode(s: str):
    """'blend:0.5' -> ('blend', 0.5); 'gla_first' -> ('gla_first', 1.0)."""
    name, _, w = s.partition(':')
    return name, float(w) if w else 1.0


def molecule_rr(g: pd.DataFrame, ice: dict, configs: dict, sigs: dict | None = None) -> dict:
    """rr of one molecule (rows already sorted by cv, descending) under the base order and each config
    (top, lam, lock[, signal key]); a config with a signal key re-orders by sigs[key] instead of `ice`."""
    smi = g['smiles'].tolist()
    ident_of = dict(zip(smi, g['ident']))
    truth = g['truth'].iat[0]
    rec = {'smiles': smi, 'score': g['cv'].to_numpy(float)}
    out = {'base': list_rr(smi, ident_of, truth)}
    for name, cfg in configs.items():
        top, lam, lock = cfg[:3]
        sig = sigs[cfg[3]] if len(cfg) > 3 else ice
        out[name] = list_rr(fused_order(rec, sig, top, lam, lock), ident_of, truth)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--ice', nargs='+', required=True, help='variant=scores.parquet[,more.parquet] (merged)')
    ap.add_argument('--ref-ice', nargs='*', default=[], help='the same for a reference ICEBERG (e.g. MSG when --ice is a '
                    'fine-tuned one): every config is also compared, paired, against itself with the reference scores')
    ap.add_argument('--tops', nargs='+', type=int, default=[25, 50])
    ap.add_argument('--lams', nargs='+', type=float, default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument('--free', action='store_true', help='also the configs without the rank-1 lock')
    ap.add_argument('--gla', nargs='*', default=[], help='variant=glacier scores.parquet[,more] (column gla_ent)')
    ap.add_argument('--modes', nargs='*', default=['blend:0.5', 'blend:1', 'gla_first'],
                    help='how GLACIER joins ICEBERG (casmi.iceberg_stage.combine_signals); each mode is compared, '
                    'paired, against the ICEBERG-only config with the same top, lam and lock')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; refusing to overwrite')
    ice_paths = dict(s.split('=', 1) for s in args.ice)
    cols = ['variant', 'seed', 'molecule_id', 'cname', 'ident', 'smiles', 'truth', 'cv']
    df = pd.read_parquet(args.scores, columns=cols)
    df = df[df['variant'].isin(ice_paths)]
    df = df.sort_values(['variant', 'seed', 'molecule_id', 'cv'], ascending=[True, True, True, False], kind='stable')
    df = df[df.groupby(['variant', 'seed', 'molecule_id'], sort=False).cumcount() < head_rows(args.tops)]
    ice = load_ice(ice_paths)
    ref = load_ice(dict(s.split('=', 1) for s in args.ref_ice)) if args.ref_ice else None
    gla = load_ice(dict(s.split('=', 1) for s in args.gla), col='gla_ent') if args.gla else None
    modes = [parse_mode(m) for m in args.modes] if gla is not None else []
    configs, ice_twin = {}, {}
    for top in args.tops:
        for lam in args.lams:
            for lock, tag in ((True, 'lock'), (False, 'free')):
                if not lock and not args.free:
                    continue
                name = f'{tag}_top{top}_lam{lam:g}'
                configs[name] = (top, lam, lock)
                for m, w in modes:
                    key = f'{m}{w:g}' if m == 'blend' else m
                    configs[f'{name}_{key}'] = (top, lam, lock, (m, w))
                    ice_twin[f'{name}_{key}'] = name
    rr = {c: {} for c in ['base', *configs]}
    rr_ref = {c: {} for c in configs}
    cls_of, cluster, cov = {}, {}, []
    for (v, seed, mid), g in df.groupby(['variant', 'seed', 'molecule_id'], sort=False):
        key = f'{v}:{seed}:{mid}'
        cls_of[key] = g['cname'].iat[0]
        cluster[key] = g['truth'].iat[0] if isinstance(g['truth'].iat[0], str) else key
        m_ice = ice.get((v, seed, mid), {})
        head = g['smiles'].iloc[:max(args.tops)]
        cov.append(np.mean([np.isfinite(m_ice.get(s, np.nan)) for s in head]))
        sigs = None
        if gla is not None:
            m_gla = gla.get((v, seed, mid), {})
            sigs = {mw: combine_signals(m_ice, m_gla, *mw) for mw in modes}
        for c, x in molecule_rr(g, m_ice, configs, sigs).items():
            rr[c][key] = x
        if ref is not None:
            r_ice = ref.get((v, seed, mid), {})
            r_sigs = {mw: combine_signals(r_ice, m_gla, *mw) for mw in modes} if gla is not None else None
            for c, x in molecule_rr(g, r_ice, configs, r_sigs).items():
                if c != 'base':
                    rr_ref[c][key] = x
    classes = sorted(set(cls_of.values()))

    def by_class(r):
        return {c: float(np.mean([x for k, x in r.items() if cls_of[k] == c])) for c in classes}

    rep = {'args': vars(args), 'n': len(cls_of), 'head_coverage': float(np.mean(cov)), 'weights_v32': W_V32,
           'base': {'by_class': by_class(rr['base']), 'v32': weighted_score(rr['base'], cls_of, W_V32)}, 'configs': {}}
    print(f'{len(cls_of)} molecules; ICEBERG coverage of the head rows {rep["head_coverage"]:.3f}', flush=True)
    print('| config | ' + ' | '.join(classes) + ' | v3.2 Δ [IC95] | c1 Δ | c2pop Δ |')
    print('|---' * (len(classes) + 4) + '|')
    print('| base | ' + ' | '.join(f'{rep["base"]["by_class"][c]:.4f}' for c in classes) + f' | {rep["base"]["v32"]:.4f} | | |')
    for c in configs:
        b = class_weighted_bootstrap(rr['base'], rr[c], cls_of, W_V32, n=args.n_boot, clusters=cluster)
        per = {k: class_weighted_bootstrap(rr['base'], rr[c], cls_of, {k: 1.0}, n=args.n_boot, clusters=cluster)
               for k in classes}
        rep['configs'][c] = {'by_class': by_class(rr[c]), 'v32_delta': b, 'class_delta': per}
        print(f'| {c} | ' + ' | '.join(f'{rep["configs"][c]["by_class"][k]:.4f}' for k in classes)
              + f' | {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}]'
              + f' | {per.get("v31:c1", {}).get("diff", 0):+.4f} [{per.get("v31:c1", {}).get("lo", 0):+.4f}, {per.get("v31:c1", {}).get("hi", 0):+.4f}]'
              + f' | {per.get("v2h:c2", {}).get("diff", 0):+.4f} [{per.get("v2h:c2", {}).get("lo", 0):+.4f}, {per.get("v2h:c2", {}).get("hi", 0):+.4f}] |',
              flush=True)
    if ice_twin:   # the decision for GLACIER: same rows, same top/lam/lock, ICEBERG alone -> ICEBERG + GLACIER
        print('\n| config | v3.2 Δ vs ICEBERG only [IC95] | c1 Δ | c2pop Δ |')
        print('|---|---|---|---|')
        for c, twin in ice_twin.items():
            b = class_weighted_bootstrap(rr[twin], rr[c], cls_of, W_V32, n=args.n_boot, clusters=cluster)
            per = {k: class_weighted_bootstrap(rr[twin], rr[c], cls_of, {k: 1.0}, n=args.n_boot, clusters=cluster)
                   for k in classes}
            rep['configs'][c]['vs_ice'] = {'twin': twin, 'v32_delta': b, 'class_delta': per}
            cell = [f'{d["diff"]:+.4f} [{d["lo"]:+.4f}, {d["hi"]:+.4f}]'
                    for d in (b, per.get('v31:c1', b), per.get('v2h:c2', b))]
            print(f'| {c} | ' + ' | '.join(cell) + ' |', flush=True)
    if ref is not None:   # the decision for a new ICEBERG: same config, same rows, reference scores -> new scores
        print('\n| config | v3.2 Δ vs ref [IC95] | c1 Δ vs ref | c2pop Δ vs ref |')
        print('|---|---|---|---|')
        for c in configs:
            b = class_weighted_bootstrap(rr_ref[c], rr[c], cls_of, W_V32, n=args.n_boot, clusters=cluster)
            per = {k: class_weighted_bootstrap(rr_ref[c], rr[c], cls_of, {k: 1.0}, n=args.n_boot, clusters=cluster)
                   for k in ('v31:c1', 'v2h:c2') if k in classes}
            rep['configs'][c]['vs_ref'] = {'v32_delta': b, 'class_delta': per, 'ref_by_class': by_class(rr_ref[c])}
            cell = [f'{d["diff"]:+.4f} [{d["lo"]:+.4f}, {d["hi"]:+.4f}]' for d in (b, *per.values())]
            print(f'| {c} | ' + ' | '.join(cell) + ' |', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
