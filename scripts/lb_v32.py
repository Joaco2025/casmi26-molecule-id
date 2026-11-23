"""Harness v3.2 analysis after the fase2b (M2, LB 0.293) and fase3a (G-nopop, LB 0.275) submissions.

1. Public-LB noise of a paired difference between two submissions (~125 molecules): bootstrap of per-molecule
   reciprocal-rank differences drawn per class with the class mix of the estimator.
2. Refit of the class weights on the 5 LB points (bounded: w >= 0, sum <= 1; optional ridge to a prior), with
   leave-one-out MAE; also a variant with a "popular c2" class (v2 c2, whose truths have public spectra).
3. Scenario table: expected LB of M2, G and G-nopop under plausible class mixes and c3 transfer factors.

Usage (in a job): lb_v32.py --out reports/lb_v32.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLS = {1: 'c1', 3: 'c3', 5: 'c2p', 6: 'c2q'}
ROWS = 'reports/ltr_gen_v3_v31_three_rows.parquet'
RULE_REPORT = 'reports/validation_2026-11-22_v3-rule-full_v31_job2247486.json'
# Per-class MRR of each submitted config. v3.1 classes: reduced/full rule from jobs 2247486/7; M2 and G-nopop from
# reports/fase3_ltr_gen.md (job 2247525). c2pop = v2 class 2 (truths with public spectra): rule configs std
# (reports/validation_*_job2246790 / 2247012), M2 std OOF 0.579 (job 2247113), G-nopop = M2 - 0.085 (honest OOF gap,
# job 2247481), G = M2 - 0.020 (fase3_ltr_gen.md).
POINTS = [
    # label,          c1,     c2pop,  c2p,    c2q,    c3,     LB
    ('fase1',          0.9283, 0.1497, 0.1308, 0.0,    0.0,    0.166),
    ('fase1.5',        0.9221, 0.3958, 0.3067, 0.0,    0.0,    0.227),
    ('rule-full',      0.9218, 0.4579, 0.2404, 0.2434, 0.0,    0.250),
    ('fase2b-M2',      0.9497, 0.5790, 0.3636, 0.3610, 0.0,    0.293),
    ('fase3a-G-nopop', 0.9365, 0.4940, 0.3699, 0.3372, 0.0799, 0.275),
]
COLS = ['c1', 'c2pop', 'c2p', 'c2q', 'c3']
G_CLASSES = {'G': (0.9488, 0.5590, 0.3434, 0.3418, 0.0829)}   # not submitted; scenario table only


def lb_noise(diffs: dict, mix: dict, n: int = 125, n_boot: int = 20000, seed: int = 0) -> dict:
    """Distribution of the mean per-molecule difference over a public set of n molecules whose class counts follow
    `mix` (multinomial), each molecule's difference resampled from `diffs[class]`."""
    rng = np.random.default_rng(seed)
    keys = [k for k in mix if mix[k] > 0 and k in diffs and len(diffs[k])]
    p = np.array([mix[k] for k in keys], float)
    p /= p.sum()
    counts = rng.multinomial(n, p, size=n_boot)
    tot = np.zeros(n_boot)
    for j, k in enumerate(keys):
        d = np.asarray(diffs[k], float)
        for b in range(n_boot):
            c = counts[b, j]
            if c:
                tot[b] += d[rng.integers(0, len(d), c)].sum()
    vals = tot / n
    return {'mean': float(vals.mean()), 'sd': float(vals.std()), 'q025': float(np.quantile(vals, 0.025)),
            'q975': float(np.quantile(vals, 0.975)), 'vals': vals}


def fit_weights(M, y, prior=None, lam: float = 0.0, step=None):
    """argmin ||M w - y||^2 + lam ||w - prior||^2 with w >= 0 and sum(w) <= 1 (SLSQP, several starts).
    Returns (w, rmse)."""
    from scipy.optimize import minimize
    M, y = np.asarray(M, float), np.asarray(y, float)
    k = M.shape[1]
    pr = np.zeros(k) if prior is None else np.asarray(prior, float)

    def f(w):
        r = M @ w - y
        return float(r @ r + lam * ((w - pr) @ (w - pr)))

    def g(w):
        return 2 * M.T @ (M @ w - y) + 2 * lam * (w - pr)

    best = None
    for x0 in [np.full(k, 1.0 / (k + 1)), pr if prior is not None else np.full(k, 0.1), np.zeros(k)]:
        r = minimize(f, x0, jac=g, method='SLSQP', bounds=[(0, 1)] * k,
                     constraints=[{'type': 'ineq', 'fun': lambda w: 1 - w.sum(), 'jac': lambda w: -np.ones(k)}],
                     options={'ftol': 1e-14, 'maxiter': 1000})
        if best is None or r.fun < best.fun:
            best = r
    w = np.clip(best.x, 0, 1)
    return w, float(np.sqrt(np.mean((M @ w - y) ** 2)))


def loo(M, y, prior, lam):
    errs, preds = [], []
    for i in range(len(y)):
        keep = [j for j in range(len(y)) if j != i]
        w, _ = fit_weights(M[keep], y[keep], prior, lam)
        preds.append(float(M[i] @ w))
        errs.append(abs(preds[-1] - y[i]))
    return float(np.mean(errs)), preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='reports/lb_v32.json')
    ap.add_argument('--n-boot', type=int, default=20000)
    args = ap.parse_args()
    out = {}
    rows = pd.read_parquet(ROWS)
    rows['cname'] = rows['cls'].map(CLS)
    # rule rr (same holdouts) keyed by seed
    rep = json.loads(Path(RULE_REPORT).read_text())
    rr = json.loads(Path(RULE_REPORT.replace('.json', '_rr.json')).read_text())['pop=1,coconut=0,lib=2,analog=100']
    import re
    seed_of = {str(i): int(re.search(r'_s(\d+)$', p).group(1)) for i, p in enumerate(rep['holdouts'])}
    rule = {(seed_of[h], m): v for h, d in rr.items() for m, v in d.items()}
    rows['rr:rule'] = [rule.get((int(s), m), np.nan) for s, m in zip(rows['seed'], rows['molecule_id'])]

    # 1) noise of the paired public difference
    mixes = {'v31': {'c1': 0.13, 'c2p': 0.35, 'c2q': 0.19, 'c3': 0.33},
             'diag': {'c1': 0.14, 'c2p': 0.27, 'c2q': 0.0, 'c3': 0.59},
             'c1_heavy': {'c1': 0.25, 'c2p': 0.30, 'c2q': 0.20, 'c3': 0.25}}
    out['noise'] = {}
    for pair in (('G-nopop', 'M2'), ('M2', 'rule'), ('G-nopop', 'G')):
        a, b = pair
        diffs = {c: (g[f'rr:{a}'] - g[f'rr:{b}']).dropna().to_numpy() for c, g in rows.groupby('cname')}
        out['noise'][f'{a}-{b}'] = {}
        for name, mix in mixes.items():
            r = lb_noise(diffs, mix, 125, args.n_boot, 0)
            vals = r.pop('vals')
            r['p_le_obs'] = float((vals <= -0.018).mean()) if pair == ('G-nopop', 'M2') else None
            r['sd_if_true_zero'] = r['sd']
            out['noise'][f'{a}-{b}'][name] = r
    # single-score sd (M2)
    single = {c: g['rr:M2'].dropna().to_numpy() for c, g in rows.groupby('cname')}
    s = lb_noise(single, mixes['v31'], 125, args.n_boot, 1)
    s.pop('vals')
    out['noise']['single_M2_v31mix'] = s

    # per-class diagnosis G-nopop vs M2 / G
    diag = {}
    for c, g in rows.groupby('cname'):
        d = g['rr:G-nopop'] - g['rr:M2']
        dg = g['rr:G-nopop'] - g['rr:G'] if 'rr:G' in g else None
        diag[c] = {'n': int(len(g)), 'mean_M2': float(g['rr:M2'].mean()), 'mean_Gnopop': float(g['rr:G-nopop'].mean()),
                   'mean_G': float(g['rr:G'].mean()) if 'rr:G' in g else None,
                   'diff_vs_M2': float(d.mean()), 'frac_worse_vs_M2': float((d < 0).mean()),
                   'frac_better_vs_M2': float((d > 0).mean()),
                   'frac_lost_top1_vs_M2': float(((g['rr:M2'] == 1) & (g['rr:G-nopop'] < 1)).mean()),
                   'diff_vs_G': float(dg.mean()) if dg is not None else None,
                   'gen_has_truth': float(g['gen_has_truth'].mean()) if 'gen_has_truth' in g else None}
        # losses where the truth was in the M2 list: split by whether M2 had it at rank 1
        lost = g[(g['rr:M2'] > 0) & (g['rr:G-nopop'] < g['rr:M2'])]
        diag[c]['loss_mass'] = float((lost['rr:M2'] - lost['rr:G-nopop']).sum() / max(len(g), 1))
    out['per_class'] = diag

    # 2) refit on the 5 LB points
    P = pd.DataFrame(POINTS, columns=['label'] + COLS + ['lb']).set_index('label')
    y = P['lb'].to_numpy()
    fits = {}
    specs = {'A_4class': (['c1', 'c2p', 'c2q', 'c3'], np.array([0.13, 0.35, 0.19, 0.33])),
             'B_5class_popular': (COLS, np.array([0.13, 0.10, 0.30, 0.17, 0.30]))}
    for name, (cols, prior) in specs.items():
        M = P[cols].to_numpy()
        for lam in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1):
            w, rmse = fit_weights(M, y, prior if lam > 0 else None, lam)
            mae_loo, preds = loo(M, y, prior if lam > 0 else None, lam)
            pred = M @ w
            fits[f'{name}_lam{lam}'] = {'weights': dict(zip(cols, map(float, w))), 'rest': float(1 - w.sum()),
                                        'rmse_in': rmse, 'mae_in': float(np.mean(np.abs(pred - y))),
                                        'pred_in': dict(zip(P.index, map(float, pred))),
                                        'mae_loo': mae_loo, 'pred_loo': dict(zip(P.index, preds)),
                                        'order_ok': bool(np.array_equal(np.argsort(pred), np.argsort(y))),
                                        'M2_minus_Gnopop_pred': float(pred[3] - pred[4])}
    out['fits'] = fits

    # 3) scenarios: expected LB difference vs M2 for G and G-nopop
    models = {'M2': P.loc['fase2b-M2', COLS].to_numpy(float), 'G-nopop': P.loc['fase3a-G-nopop', COLS].to_numpy(float),
              'G': np.array(G_CLASSES['G'])}
    sc = []
    for c1 in (0.10, 0.15, 0.20):
        for c2pop in (0.0, 0.10, 0.20, 0.30):
            for c2p in (0.15, 0.25, 0.35):
                for c2q in (0.10, 0.20):
                    c3 = 1 - c1 - c2pop - c2p - c2q
                    if c3 < 0:
                        continue
                    for f3 in (0.0, 0.5, 1.0):   # share of the harness c3 gain that transfers to the real test
                        w = np.array([c1, c2pop, c2p, c2q, c3])
                        v = {k: float(w[:4] @ m[:4] + w[4] * m[4] * f3) for k, m in models.items()}
                        sc.append({'c1': c1, 'c2pop': c2pop, 'c2p': c2p, 'c2q': c2q, 'c3': round(c3, 2), 'f3': f3,
                                   **{f'lb_{k}': x for k, x in v.items()},
                                   'Gnopop_minus_M2': v['G-nopop'] - v['M2'], 'G_minus_M2': v['G'] - v['M2'],
                                   'G_minus_Gnopop': v['G'] - v['G-nopop']})
    sc = pd.DataFrame(sc)
    out['scenarios'] = {
        'n': int(len(sc)),
        'Gnopop_minus_M2': {'min': float(sc['Gnopop_minus_M2'].min()), 'max': float(sc['Gnopop_minus_M2'].max()),
                            'frac_neg': float((sc['Gnopop_minus_M2'] < 0).mean())},
        'G_minus_M2': {'min': float(sc['G_minus_M2'].min()), 'max': float(sc['G_minus_M2'].max()),
                       'frac_neg': float((sc['G_minus_M2'] < 0).mean())},
        'G_minus_Gnopop': {'min': float(sc['G_minus_Gnopop'].min()), 'max': float(sc['G_minus_Gnopop'].max()),
                           'frac_neg': float((sc['G_minus_Gnopop'] < 0).mean())},
        'worst_case_regret': {k: float((sc[[f'lb_{m}' for m in models]].max(axis=1) - sc[f'lb_{k}']).max())
                              for k in models},
        'by_c2pop_f3': sc.groupby(['c2pop', 'f3'])[['Gnopop_minus_M2', 'G_minus_M2', 'G_minus_Gnopop']].mean()
                         .round(4).reset_index().to_dict(orient='records')}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('noise', 'per_class', 'scenarios')}, indent=1)[:6000])
    for k, v in fits.items():
        print(k, json.dumps({x: v[x] for x in ('weights', 'mae_in', 'mae_loo', 'order_ok', 'M2_minus_Gnopop_pred')}))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
