"""Summary of a phase-3 LTR sweep: every run vs a base run (M2), per variant, with nested selection.

Usage: ltr_sweep_summary.py --data DIR --base reports/ltr_oof_<base>.json --runs reports/ltr_oof_<x>.json ...
       [--holdout-fold 4] [--out reports/x.json]
All runs must use --fold-unit molecules (same fold per molecule in every run, whatever K). Selection looks only at
the folds != --holdout-fold (honest mrr_lb_est, with c1 >= base c1 - 0.005 on those folds); the chosen config is then
compared with the base on the held-out fold, which the selection never looked at. Note: the held-out fold's rows were
still training data for the models that scored the selection folds (labels, not scores), a weak indirect leak.
CIs: paired cluster bootstrap (cluster = truth identity), 2000 replicates; mrr_lb_est is bootstrapped jointly."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.validation import CLASS_KEYS, LB_WEIGHTS, paired_bootstrap  # noqa: E402

VARIANTS = ('std', 'honest')
C1_TOL = 0.005


def class_means(rr: dict, cls: dict, keys=None) -> dict:
    """{'c1': mean, ..., 'lb': mrr_lb_est} over `keys` (default: all keys of rr)."""
    keys = list(rr) if keys is None else [k for k in keys if k in rr]
    out = {}
    for c in sorted(set(cls[k] for k in keys)):
        vals = [rr[k] for k in keys if cls[k] == c]
        out[c] = float(np.mean(vals))
    out['lb'] = float(sum(w * out.get(c, 0.0) for c, w in LB_WEIGHTS.items()))
    return out


def lb_bootstrap(ra: dict, rb: dict, cls: dict, clusters: dict, keys=None, n: int = 2000, seed: int = 0) -> dict:
    """mrr_lb_est(b) - mrr_lb_est(a) over common keys, with a 95% cluster-bootstrap CI: each replicate resamples whole
    clusters and recomputes the per-class mean differences, then their LB_WEIGHTS combination."""
    common = sorted((set(ra) & set(rb)) if keys is None else (set(ra) & set(rb) & set(keys)))
    classes = list(LB_WEIGHTS)
    w = np.array([LB_WEIGHTS[c] for c in classes])
    d = np.array([rb[k] - ra[k] for k in common])
    ci = np.array([classes.index(cls[k]) if cls[k] in classes else -1 for k in common])
    _, inv = np.unique([str(clusters.get(k, k)) for k in common], return_inverse=True)
    n_clu = inv.max() + 1 if len(inv) else 0
    S = np.zeros((len(classes), n_clu))
    C = np.zeros((len(classes), n_clu))
    ok = ci >= 0
    np.add.at(S, (ci[ok], inv[ok]), d[ok])
    np.add.at(C, (ci[ok], inv[ok]), 1.0)

    def lb(s, c):
        m = np.divide(s, c, out=np.zeros_like(s), where=c > 0)
        return m @ w

    point = float(lb(S.sum(1), C.sum(1)))
    if n_clu == 0:
        return {'diff': 0.0, 'lo': 0.0, 'hi': 0.0}
    counts = np.random.default_rng(seed).multinomial(n_clu, np.full(n_clu, 1.0 / n_clu), size=n).astype(float)
    reps = lb(counts @ S.T, counts @ C.T)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {'diff': point, 'lo': float(lo), 'hi': float(hi)}


# c2 reweighting to real class-2 structures (reports/diagnose_test_vs_harness.md, section 4; same bins as
# scripts/diagnose_test_vs_harness.reweight): post-stratification of the harness c2 molecules by truth pop-percentile in
# its 10 ppm window x nearest-library Tanimoto onto the "COCONUT without spectra" stratum.
PCT_EDGES = [0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0001]
TANI_EDGES = [0.0, 0.5, 0.7, 0.85, 1.01]
RW_TARGET = 'coconut_without_spectra'
LB_V3 = {'c1': 0.14, 'c2_rw': 0.27, 'c3': 0.59}   # proposed mrr_lb_est_v3 of the diagnosis (c3 = 0 in this harness)


def reweight_weights(h_pct, h_tani, t_pct, t_tani) -> np.ndarray:
    """Per-harness-molecule weights (sum 1) whose weighted mean of any value equals the diagnosis' post-stratified
    mean: each target bin's mass is shared equally by the harness molecules of that bin (fallback: of its
    pop-percentile bin, then all)."""
    hp = np.digitize(np.asarray(h_pct, float), PCT_EDGES) - 1
    tp = np.digitize(np.asarray(t_pct, float), PCT_EDGES) - 1
    ht = np.digitize(np.asarray(h_tani, float), TANI_EDGES) - 1
    tt = np.digitize(np.asarray(t_tani, float), TANI_EDGES) - 1
    w = np.zeros(len(hp))
    for bp in np.unique(tp):
        for bt in np.unique(tt):
            mass = np.mean((tp == bp) & (tt == bt))
            if mass == 0:
                continue
            sel = (hp == bp) & (ht == bt)
            if not sel.any():
                sel = hp == bp
            if not sel.any():
                sel = np.ones(len(hp), bool)
            w[sel] += mass / sel.sum()
    return w


def weighted_mean(rr: dict, w: dict) -> float:
    keys = [k for k in w if k in rr]
    tot = sum(w[k] for k in keys)
    return float(sum(w[k] * rr[k] for k in keys) / tot) if tot > 0 else 0.0


def weighted_bootstrap(ra: dict, rb: dict, w: dict, clusters: dict, n: int = 2000, seed: int = 0) -> dict:
    """Weighted mean of rb - ra (weights w) with a 95% cluster-bootstrap CI."""
    keys = sorted(k for k in w if k in ra and k in rb)
    if not keys:
        return {'diff': 0.0, 'lo': 0.0, 'hi': 0.0}
    d = np.array([rb[k] - ra[k] for k in keys])
    wt = np.array([w[k] for k in keys])
    _, inv = np.unique([str(clusters.get(k, k)) for k in keys], return_inverse=True)
    sd, sw_ = np.bincount(inv, weights=wt * d), np.bincount(inv, weights=wt)
    m = len(sd)
    counts = np.random.default_rng(seed).multinomial(m, np.full(m, 1.0 / m), size=n).astype(float)
    num, den = counts @ sd, counts @ sw_
    reps = np.divide(num, den, out=np.zeros(n), where=den > 0)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {'diff': float(wt @ d / wt.sum()), 'lo': float(lo), 'hi': float(hi)}


def c2_weights(mol_path, prior_path, target: str = RW_TARGET) -> dict:
    """{'<seed>:<mid>': weight} for the harness c2 molecules with truth in the pool (diagnosis per-molecule parquet
    report_molecules_*.parquet: seed path, molecule_id, group, truth_pop_pct, truth_near_tani; prior samples
    prior_samples_*.parquet: stratum, pop_pct, near_tani)."""
    import re
    f = pd.read_parquet(mol_path)
    g = f[(f['group'] == 'c2') & f['truth_pop_pct'].notna()]
    ps = pd.read_parquet(prior_path)
    t = ps[ps['stratum'] == target]
    w = reweight_weights(g['truth_pop_pct'], g['truth_near_tani'], t['pop_pct'], t['near_tani'])
    keys = [f'{re.search(r"_s(\d+)/?$", str(s)).group(1)}:{m}' for s, m in zip(g['seed'], g['molecule_id'])]
    return dict(zip(keys, w))


def select(rows: list, base: dict, c1_tol: float = C1_TOL):
    """rows: [{'tag', 'sel_lb', 'sel_c1'}]; base: {'sel_c1'}. Best sel_lb among rows with sel_c1 >= base - tol."""
    ok = [r for r in rows if r['sel_c1'] >= base['sel_c1'] - c1_tol]
    return max(ok, key=lambda r: r['sel_lb']) if ok else None


def load_run(path):
    rep = json.loads(Path(path).read_text())
    rr = json.loads(Path(str(path).replace('.json', '_rr.json')).read_text())['ltr']
    return rep, rr


def molecule_info(data):
    cls, clu = {}, {}
    for v in VARIANTS:
        m = pd.read_parquet(Path(data) / f'molecules_{v}.parquet')
        key = [f'{s}:{i}' for s, i in zip(m['seed'], m['molecule_id'])]
        cls[v] = {k: CLASS_KEYS[int(c)] for k, c in zip(key, m['cls'])}
        clu[v] = {k: (t if isinstance(t, str) else f'{v}:{k}') for k, t in zip(key, m['truth_ident'])}
    return cls, clu


def summarize(base_path, run_paths, data, holdout_fold=4, c2w=None):
    cls, clu = molecule_info(data)
    brep, brr = load_run(base_path)
    if brep.get('fold_unit') != 'molecules':
        raise ValueError('base run must use --fold-unit molecules')
    fold_of = brep['fold_of']
    out = {'base': brep['tag'], 'holdout_fold': holdout_fold, 'runs': []}
    for path in [base_path] + list(run_paths):
        rep, rr = load_run(path)
        if rep.get('fold_unit') != 'molecules':
            raise ValueError(f'{path}: not a --fold-unit molecules run')
        row = {'tag': rep['tag'], 'k': rep['k'], 'params': rep.get('params', {}), 'features': len(rep['features']),
               'net': rep.get('net'), 'best_iteration': rep['best_iteration']}
        for v in VARIANTS:
            fo = {k.split(':', 1)[1]: f for k, f in fold_of.items() if k.startswith(v + ':')}
            fo_run = {k.split(':', 1)[1]: f for k, f in rep['fold_of'].items() if k.startswith(v + ':')}
            if fo != fo_run:
                raise ValueError(f'{path}: folds differ from the base run ({v})')
            sel = [k for k in rr[v] if fo.get(k, -1) != holdout_fold]
            ho = [k for k in rr[v] if fo.get(k, -1) == holdout_fold]
            a, b = brr[v], rr[v]
            allm, selm, hom = class_means(b, cls[v]), class_means(b, cls[v], sel), class_means(b, cls[v], ho)
            res = {'all': allm, 'sel': selm, 'ho': hom,
                   'd_lb': lb_bootstrap(a, b, cls[v], clu[v]),
                   'd_lb_ho': lb_bootstrap(a, b, cls[v], clu[v], keys=ho)}
            for c in ('c1', 'c2', 'c2b'):
                ka = {k: x for k, x in a.items() if cls[v][k] == c}
                kb = {k: x for k, x in b.items() if cls[v][k] == c}
                res[f'd_{c}'] = paired_bootstrap(ka, kb, clusters=clu[v])
            kb_ho = {k: b[k] for k in ho if cls[v][k] == 'c2b'}
            res['d_c2b_ho'] = paired_bootstrap({k: a[k] for k in kb_ho}, kb_ho, clusters=clu[v])
            hoset = set(ho)
            if c2w:
                ws = {k: x for k, x in c2w.items() if k in b and k not in hoset}
                wh = {k: x for k, x in c2w.items() if k in b and k in hoset}
                res['c2_rw'] = {'all': weighted_mean(b, c2w), 'sel': weighted_mean(b, ws), 'ho': weighted_mean(b, wh)}
                res['d_c2_rw'] = weighted_bootstrap(a, b, c2w, clu[v])
                for part in ('all', 'sel', 'ho'):
                    res[part]['lb_v3'] = LB_V3['c1'] * res[part].get('c1', 0.0) + LB_V3['c2_rw'] * res['c2_rw'][part]
            row[v] = res
        row['sel_lb'], row['sel_c1'] = row['honest']['sel']['lb'], row['honest']['sel'].get('c1', 0.0)
        row['sel_lb_v3'] = row['honest']['sel'].get('lb_v3')
        out['runs'].append(row)
    base_row = out['runs'][0]
    chosen = select(out['runs'][1:], base_row)
    out['selected'] = chosen['tag'] if chosen else None
    if c2w:   # favour configs that hold up on the reweighted c2 (lb_v3 = 0.14 c1 + 0.27 c2_rw)
        ch3 = select([dict(r, sel_lb=r['sel_lb_v3']) for r in out['runs'][1:]], base_row)
        out['selected_v3'] = ch3['tag'] if ch3 else None
    return out


def fmt_ci(r):
    return f'{r["diff"]:+.4f} [{r["lo"]:+.4f}, {r["hi"]:+.4f}]'


def markdown(summary) -> str:
    rw = 'selected_v3' in summary
    head = ['tag', 'K', 'params', 'variant', 'c1', 'c2', 'c2b', 'lb (todos)', 'lb sel (f!=ho)', 'lb ho',
            'Δc2b vs base [IC]', 'Δlb vs base [IC]', 'Δlb ho [IC]']
    if rw:
        head += ['c2_rw', 'Δc2_rw vs base [IC]', 'lb_v3', 'lb_v3 sel']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    runs = sorted(summary['runs'], key=lambda r: -(r['sel_lb_v3'] if rw else r['sel_lb']))
    for r in runs:
        p = ','.join(f'{k}={v}' for k, v in r['params'].items()) or 'M2'
        if r.get('net'):
            p += ' +net'
        for v in ('honest', 'std'):
            x = r[v]
            cells = [r['tag'], str(r['k']), p, v] + [f'{x["all"].get(c, 0):.4f}' for c in ('c1', 'c2', 'c2b')] + \
                [f'{x[part]["lb"]:.4f}' for part in ('all', 'sel', 'ho')] + \
                [fmt_ci(x['d_c2b']), fmt_ci(x['d_lb']), fmt_ci(x['d_lb_ho'])]
            if rw:
                cells += [f'{x["c2_rw"]["all"]:.4f}', fmt_ci(x['d_c2_rw']), f'{x["all"]["lb_v3"]:.4f}',
                          f'{x["sel"]["lb_v3"]:.4f}']
            lines.append('| ' + ' | '.join(cells) + ' |')
    lines.append(f'\nselected (honest lb on folds != {summary["holdout_fold"]}, c1 within {C1_TOL}): {summary["selected"]}')
    if rw:
        lines.append(f'selected by lb_v3 (0.14 c1 + 0.27 c2_rw, same folds and c1 rule): {summary["selected_v3"]}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--holdout-fold', type=int, default=4)
    ap.add_argument('--out', default=None)
    ap.add_argument('--rw-molecules', default=None, help='report_molecules_*.parquet of diagnose_test_vs_harness.py')
    ap.add_argument('--rw-prior', default=None, help='prior_samples_*.parquet of diagnose_test_vs_harness.py')
    args = ap.parse_args()
    c2w = c2_weights(args.rw_molecules, args.rw_prior) if args.rw_molecules and args.rw_prior else None
    s = summarize(args.base, [p for p in args.runs if p != args.base], args.data, args.holdout_fold, c2w)
    print(markdown(s))
    if args.out:
        Path(args.out).write_text(json.dumps(s, indent=2))


if __name__ == '__main__':
    main()
