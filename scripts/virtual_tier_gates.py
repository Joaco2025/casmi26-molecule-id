"""Gates for the virtual tier: where does the harm to c1 / c2 concentrate, and does a simple inference-time gate keep
the c3 gain without it?

Inputs: the per-molecule rr parquet of scripts/virtual_tier_rank.py (run, key, base, <policy>...) and its _gates
parquet (key, variant, seed, cname, truth, lib_max, z12, coco_top5, n_spectra, any_neg: all computable at inference,
no truth, no class, never in_train). A gated policy applies the tier only to molecules in the gate (base rr elsewhere).

1. Bins: lib_max (none / <0.6 / 0.6-0.8 / >=0.8), leader z-margin z12, COCONUT in the top 5, number of spectra,
   any negative-mode spectrum, and the public lineage stratum (lib_max >= 0.8 or a negative spectrum) vs its
   complement. Per bin: molecules, c3 molecules gained, c1 / v2h c2 molecules pushed down, v3.2 delta of the policy
   applied only in that bin (95 % cluster bootstrap).
2. Gate search (one or two thresholds) for the rank-1-locked + margin policies (and the margin policies), chosen on
   seeds 0-2 (max v3.2 delta with the point deltas of c1 and v2h c2 >= 0), confirmed on seeds 3-4 and reported on all.
   The sending rule: some class with CI > 0 and neither c1 nor v2h c2 with CI entirely below 0.

  virtual_tier_gates.py --rr reports/lessons/virtual_tier_rank_J.parquet --out reports/lessons/virtual_tier_gates_J.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap  # noqa: E402

W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
GUARD = ('v31:c1', 'v2h:c2')
C3 = ('v31:c3', 'v2h:c3')
GATE_POLICIES = ('lock1_m0.0', 'lock1_m0.5', 'lock1_m1.0', 'margin_1.0_1.0', 'margin_2.0_1.0', 'lock1', 'free')
LIB_T = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 2.0)        # apply when lib_max < t (2.0 = always)
Z_T = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf)       # apply when z12 < t


# ---------------------------------------------------------------- pure functions (tests/test_virtual_tier_gates.py)

def bins(g: pd.DataFrame) -> dict:
    """Named boolean masks over molecules (rows of g)."""
    lib, z = g['lib_max'].to_numpy(float), g['z12'].to_numpy(float)
    neg = g['any_neg'].fillna(False).astype(bool).to_numpy()
    ns = g['n_spectra'].to_numpy(float)
    lineage = (lib >= 0.8) | neg
    return {'lib_none': lib <= 0, 'lib_lt0.6': (lib > 0) & (lib < 0.6), 'lib_0.6_0.8': (lib >= 0.6) & (lib < 0.8),
            'lib_ge0.8': lib >= 0.8, 'z_lt0.5': z < 0.5, 'z_0.5_1': (z >= 0.5) & (z < 1), 'z_1_2': (z >= 1) & (z < 2),
            'z_ge2': z >= 2, 'coco_top5': g['coco_top5'].astype(bool).to_numpy(),
            'no_coco_top5': ~g['coco_top5'].astype(bool).to_numpy(), 'spectra_1': ns <= 1, 'spectra_2': ns == 2,
            'spectra_ge3': ns >= 3, 'any_neg': neg, 'no_neg': ~neg, 'lineage': lineage, 'not_lineage': ~lineage}


def gated(base: np.ndarray, pol: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, pol, base)


def gate_mask(g: pd.DataFrame, lib_t: float, z_t: float, no_coco: bool = False) -> np.ndarray:
    """Apply the tier when lib_max < lib_t and z12 < z_t (and, with no_coco, no COCONUT member in the top 5)."""
    m = (g["lib_max"].to_numpy(float) < lib_t) & (g["z12"].to_numpy(float) < z_t)
    return m & ~g["coco_top5"].astype(bool).to_numpy() if no_coco else m


def parse_fixed(spec: str) -> list:
    """'policy@lib_lt@z_lt@no_coco;...' -> [(policy, lib_lt, z_lt, bool)] (z_lt may be 'inf')."""
    out = []
    for part in (p for p in spec.split(';') if p):
        pol, lt, zt, nc = part.split('@')
        out.append((pol, float(lt), float(zt), bool(int(nc))))
    return out


def meets_rule(per: dict) -> bool:
    """Some class with CI > 0 and neither guard class with its CI entirely below 0."""
    up = any(v['lo'] > 0 for v in per.values())
    return bool(up and all(per[c]['hi'] >= 0 for c in GUARD if c in per))


# ---------------------------------------------------------------- report

def deltas(keys, base, new, cls_of, cluster, n_boot):
    a, b = dict(zip(keys, base)), dict(zip(keys, new))
    per = {c: class_weighted_bootstrap(a, b, cls_of, {c: 1.0}, n=n_boot, clusters=cluster)
           for c in sorted(set(cls_of[k] for k in keys))}
    return class_weighted_bootstrap(a, b, cls_of, W_V32, n=n_boot, clusters=cluster), per


def fmt(x):
    return f'{x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rr', required=True)
    ap.add_argument('--gates', default=None, help='default: <rr stem>_gates.parquet')
    ap.add_argument('--runs', default='main,retrain_cap300')
    ap.add_argument('--bin-policies', default='free,lock1,margin_1.0_1.0,lock1_m0.5')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--gate-policies', default='', help='policies the gate search may pick (default GATE_POLICIES)')
    ap.add_argument('--skip-bins', action='store_true')
    ap.add_argument('--skip-search', action='store_true')
    ap.add_argument('--fixed', default='', help='fixed gates policy@lib_lt@z_lt@no_coco;... evaluated without search')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; refusing to overwrite')
    rr = pd.read_parquet(args.rr)
    gp = args.gates or str(Path(args.rr).with_name(Path(args.rr).stem + '_gates.parquet'))
    gates = pd.read_parquet(gp)
    cls_of = dict(zip(gates['key'], gates['cname']))
    cluster = {k: (t if isinstance(t, str) else k) for k, t in zip(gates['key'], gates['truth'])}
    rep = {'args': vars(args), 'runs': {}}
    for run in args.runs.split(','):
        g = gates.merge(rr[rr['run'] == run], on='key', how='inner').reset_index(drop=True)
        if not len(g):
            print(f'no rows for run {run}')
            continue
        keys = g['key'].tolist()
        base = g['base'].to_numpy(float)
        cl = g['cname'].to_numpy()
        out = {'bins': {}, 'gate_search': {}}
        print(f'\n==== run {run}: {len(g)} molecules')
        masks = bins(g)
        for pol in ([] if args.skip_bins else args.bin_policies.split(',')):
            if pol not in g:
                continue
            pv = g[pol].to_numpy(float)
            print(f'\n-- {pol}: bin | n | c3 gained | c1 down | v2h c2 down | c2p down | v3.2 Δ if only this bin')
            for name, m in masks.items():
                v32, per = deltas(keys, base, gated(base, pv, m), cls_of, cluster, args.n_boot)
                rec = {'n': int(m.sum()),
                       'c3_gained': int(((pv > base) & m & np.isin(cl, C3)).sum()),
                       'c1_down': int(((pv < base) & m & (cl == 'v31:c1')).sum()),
                       'c2_down': int(((pv < base) & m & (cl == 'v2h:c2')).sum()),
                       'c2p_down': int(((pv < base) & m & (cl == 'v31:c2p')).sum()),
                       'v32': v32, 'per_class': per}
                out['bins'].setdefault(pol, {})[name] = rec
                print(f'{name} | {rec["n"]} | {rec["c3_gained"]} | {rec["c1_down"]} | {rec["c2_down"]} | '
                      f'{rec["c2p_down"]} | {fmt(v32)}')
        # fixed gates (no search): all seeds and seeds 3-4
        for pol, lt, zt, nc in parse_fixed(args.fixed):
            if pol not in g:
                continue
            m = gate_mask(g, lt, zt, nc)
            rec = {'coverage': float(m.mean())}
            for tag, s in (('all', [0, 1, 2, 3, 4]), ('seeds_3_4', [3, 4])):
                mk = g['seed'].isin(s).to_numpy()
                v32, per = deltas([k for k, x in zip(keys, mk) if x], base[mk],
                                  gated(base, g[pol].to_numpy(float), m)[mk], cls_of, cluster, args.n_boot)
                rec[tag] = {'v32': v32, 'per_class': per, 'meets_rule': meets_rule(per)}
            name = f'{pol}@{lt}@{zt}@{int(nc)}'
            out.setdefault('fixed', {})[name] = rec
            x = rec['all']
            print(f'fixed {name} (coverage {m.mean():.3f}) all: v3.2 {fmt(x["v32"])} | ' +
                  ' | '.join(f'{c} {fmt(v)}' for c, v in x['per_class'].items()) + f' | rule {x["meets_rule"]}', flush=True)
        if args.skip_search:
            rep['runs'][run] = out
            continue
        # gate search on seeds 0-2, confirmation on 3-4
        sel = g['seed'].isin([0, 1, 2]).to_numpy()
        best = None
        for pol in (args.gate_policies.split(',') if args.gate_policies else GATE_POLICIES):
            if pol not in g:
                continue
            pv = g[pol].to_numpy(float)
            for lt, zt, nc in itertools.product(LIB_T, Z_T, (False, True)):
                m = gate_mask(g, lt, zt, nc)
                new = gated(base, pv, m)
                ks = [k for k, s in zip(keys, sel) if s]
                v32, per = deltas(ks, base[sel], new[sel], cls_of, cluster, 200)
                ok = all(per[c]['diff'] >= 0 for c in GUARD if c in per)
                cand = (ok, v32["diff"], pol, lt, zt, nc)
                if best is None or cand[:2] > best[:2]:
                    best = cand
        ok, d, pol, lt, zt, nc = best
        pv = g[pol].to_numpy(float)
        m = gate_mask(g, lt, zt, nc)
        res = {"policy": pol, "no_coco_top5": nc, "lib_lt": lt, 'z12_lt': None if np.isinf(zt) else zt, 'guards_ok_on_0_2': ok,
               'coverage': float(m.mean())}
        for tag, s in (('seeds_0_2', [0, 1, 2]), ('seeds_3_4', [3, 4]), ('all', [0, 1, 2, 3, 4])):
            mk = g['seed'].isin(s).to_numpy()
            v32, per = deltas([k for k, x in zip(keys, mk) if x], base[mk], gated(base, pv, m)[mk], cls_of, cluster,
                              args.n_boot)
            res[tag] = {'v32': v32, 'per_class': per, 'meets_rule': meets_rule(per)}
        out['gate_search'] = res
        print(f'\nbest gate (chosen on seeds 0-2): {pol} where lib_max < {lt} and z12 < {zt} and no_coco_top5={nc}; coverage {m.mean():.3f}')
        for tag in ('seeds_0_2', 'seeds_3_4', 'all'):
            x = res[tag]
            print(f'  {tag}: v3.2 {fmt(x["v32"])} | ' + ' | '.join(f'{c} {fmt(v)}' for c, v in x['per_class'].items())
                  + f' | rule {x["meets_rule"]}')
        # the ungated policies against the sending rule (all seeds)
        out['rule_ungated'] = {}
        for pol in [c for c in g.columns if c not in gates.columns and c not in ('run', 'base', 'base_self')]:
            v32, per = deltas(keys, base, g[pol].to_numpy(float), cls_of, cluster, args.n_boot)
            out['rule_ungated'][pol] = {'v32': v32, 'meets_rule': meets_rule(per),
                                        'guards': {c: per[c] for c in GUARD if c in per}}
        print('ungated policies meeting the rule:', [p for p, x in out['rule_ungated'].items() if x['meets_rule']])
        rep['runs'][run] = out
    Path(args.out).write_text(json.dumps(rep, indent=1, default=float))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
