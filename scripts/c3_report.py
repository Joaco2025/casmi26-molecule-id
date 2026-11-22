"""Aggregate scripts/c3_eval.py parquets (one per holdout): reachability, generation recall, merge strategies, runtime.

Merge strategies only move candidates around the baseline list, so the merged rank of the truth follows from the
stored ranks: rank_ltr (truth in the baseline top-25), gen_rank25_<v> (truth in the novel generated top-25),
n_base and n_novel_<v>. Prints markdown tables and writes a JSON summary.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = {1: 'c1', 2: 'c2', 3: 'c3', 4: 'c2b'}
LB = {'c1': 0.16, 'c2b': 0.45, 'c3': 0.39}
LB3 = {'c1': 0.14, 'c2': 0.27, 'c3': 0.59}   # mrr_lb_est_v3 (diagnose_test_vs_harness; c2 not reweighted here)
MAXO = 25


def pos_tail(L, ngen, rb, rg, n):
    """Truth position in base[:h] + gen[:m] + base[h:] + gen[m:] (h = min(L, 25 - n), m = min(ngen, n)); 0 = out."""
    h, m = min(L, MAXO - n), min(ngen, n)
    if rb > 0:
        p = rb if rb <= h else rb + m
    elif rg > 0:
        p = h + rg if rg <= m else L + rg
    else:
        return 0
    return p if p <= MAXO else 0


def pos_insert(L, rb, rg, p, fire):
    """Generated top-1 inserted at position p when `fire`; else the baseline is unchanged."""
    if not fire:
        return rb
    if rb > 0:
        q = rb if rb < p else rb + 1
        return q if q <= MAXO else 0
    return min(p, L + 1) if rg == 1 else 0


def rr(pos):
    return np.where(pos > 0, 1.0 / np.maximum(pos, 1), 0.0)


def class_mrr(df, pos):
    out = {}
    r = rr(np.asarray(pos))
    for c, k in KEYS.items():
        m = (df['cls'] == c).to_numpy()
        out[k] = float(r[m].mean()) if m.any() else 0.0
    out['lb'] = sum(w * out[k] for k, w in LB.items())
    out['lb3'] = sum(w * out[k] for k, w in LB3.items())
    return out


def by_seed(df, posfn):
    vals = [class_mrr(g, posfn(g)) for _, g in df.groupby('seed')]
    keys = vals[0].keys()
    return {k: (float(np.mean([v[k] for v in vals])), float(np.std([v[k] for v in vals], ddof=1)) if len(vals) > 1
                else 0.0) for k in keys}


GATE_FEATURES = ['lib_cos_max', 'nb_mcos_max', 'n_neigh', 'n_base', 'base_top1_enc', 'base_max_enc', 'gen_top1_enc',
                 'gen_top1_mix', 'gen_top1_ana', 'n_gen', 'gate_margin']


def loso_gate(df, p, metric, variant='mix'):
    """Leave-one-seed-out gate: a LightGBM classifier predicts 'the generated top-1 is the truth' (class 3 only can be
    positive); its threshold is chosen on the training seeds to maximise `metric` of inserting the top-1 at p, then
    applied to the held-out seed. No truth-derived column is a feature. Returns a bool array aligned with df."""
    import lightgbm as lgb
    X = df.assign(gate_margin=df['gen_top1_enc'] - df['base_top1_enc'])[GATE_FEATURES].to_numpy(float)
    y = ((df['cls'] == 3) & (df[f'gen_rank25_{variant}'] == 1)).to_numpy(int)
    fire = np.zeros(len(df), bool)
    params = dict(objective='binary', num_leaves=15, min_data_in_leaf=40, learning_rate=0.05, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0, num_threads=2, deterministic=True)
    for s in sorted(df['seed'].unique()):
        tr, te = (df['seed'] != s).to_numpy(), (df['seed'] == s).to_numpy()
        model = lgb.train(params, lgb.Dataset(X[tr], y[tr]), 200)
        ptr, pte = model.predict(X[tr]), model.predict(X[te])
        dtr = df[tr]
        best_t, best_v = 2.0, -1.0
        for t in np.unique(np.quantile(ptr, np.linspace(0.5, 0.999, 80))):
            pos = np.array([pos_insert(L, rb, rg, p, f) for L, rb, rg, f in
                            zip(dtr['n_base'], dtr['rank_ltr'], dtr[f'gen_rank25_{variant}'], ptr > t)])
            v = np.mean([class_mrr(g, pos[(dtr['seed'] == ss).to_numpy()])[metric] for ss, g in dtr.groupby('seed')])
            if v > best_v:
                best_t, best_v = t, v
        fire[te] = pte > best_t
    return fire


def fmt(d):
    return ' | '.join(f'{d[k][0]:.4f}' for k in ('c1', 'c2', 'c2b', 'c3', 'lb', 'lb3'))


def merge_section(df, summary):
    """Merge strategies over the baseline list (needs every class)."""
    print('\n## Merge strategies (mean over holdouts; baseline = LTR M2 in-sample)')
    print('| strategy | c1 | c2 | c2b | c3 | lb_est | lb_v3 |')
    print('|---|---|---|---|---|---|---|')
    strat = {}
    strat['baseline'] = by_seed(df, lambda g: g['rank_ltr'].to_numpy())
    for v in ('enc', 'mix', 'ana'):
        for n in (1, 2, 3, 5, 10, 25):
            strat[f'tail{n}-{v}'] = by_seed(df, lambda g, n=n, v=v: np.array([
                pos_tail(L, ng, rb, rg, n) for L, ng, rb, rg in
                zip(g['n_base'], g[f'n_novel_{v}'], g['rank_ltr'], g[f'gen_rank25_{v}'])]))
    for d in (-0.1, -0.05, 0.0, 0.05, 0.1):
        for p in (1, 3, 5, 10):
            strat[f'insert-enc-d{d:+.2f}-p{p}'] = by_seed(df, lambda g, d=d, p=p: np.array([
                pos_insert(L, rb, rg, p, (t - b) > d) for L, rb, rg, t, b in
                zip(g['n_base'], g['rank_ltr'], g['gen_rank25_enc'], g['gen_top1_enc'].fillna(-9), g['base_top1_enc'])]))
    for p in (1, 2, 3, 5):   # upper bound: a perfect class-3 detector inserting the mix top-1 at p
        strat[f'oracle-c3-mix-p{p}'] = by_seed(df, lambda g, p=p: np.array([
            pos_insert(L, rb, rg, p, c == 3) for L, rb, rg, c in
            zip(g['n_base'], g['rank_ltr'], g['gen_rank25_mix'], g['cls'])]))
    for metric in ('lb3', 'lb'):
        for p in (1, 2, 3, 5):
            df[f'_fire_{metric}_{p}'] = loso_gate(df, p, metric)
            strat[f'gate-{metric}-mix-p{p}'] = by_seed(df, lambda g, p=p, metric=metric: np.array([
                pos_insert(L, rb, rg, p, f) for L, rb, rg, f in
                zip(g['n_base'], g['rank_ltr'], g['gen_rank25_mix'], g[f'_fire_{metric}_{p}'])]))
            fire = df[f'_fire_{metric}_{p}']
            print(f'gate-{metric}-mix-p{p}: fires on ' + ', '.join(
                f'{KEYS[c]} {fire[df["cls"] == c].mean():.3f}' for c in (1, 2, 4, 3)))
    for k, v in strat.items():
        if k.startswith(('oracle', 'gate')) or k == 'baseline' or k.startswith('tail') or v['lb'][0] >= strat['baseline']['lb'][0] - 0.002:
            print(f'| {k} | {fmt(v)} |')
    summary['strategies'] = strat
    best = max(strat, key=lambda k: strat[k]['lb'][0] if not k.startswith('oracle') else -1)
    print(f'best by lb_est: {best} {fmt(strat[best])}')
    best3 = max(strat, key=lambda k: strat[k]['lb3'][0] if not k.startswith('oracle') else -1)
    print(f'best by lb_v3 (no oracle): {best3} {fmt(strat[best3])}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('parquets', nargs='+')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    df = pd.concat([pd.read_parquet(p) for p in args.parquets], ignore_index=True)
    if 'error' in df:
        print(f'errors: {df["error"].notna().sum()}')
        df = df[df['error'].isna()].reset_index(drop=True)
    for c in ('rank_ltr', 'n_base') + tuple(f'{a}_{v}' for a in ('gen_rank25', 'n_novel') for v in ('enc', 'mix', 'ana')):
        df[c] = df[c].fillna(0).astype(int)
    summary = {'n': {KEYS[c]: int(n) for c, n in df['cls'].value_counts().items()}}
    print('n per class:', summary['n'])

    # ---------------- reachability
    reach_cols = ['tani_analog_top1', 'tani_analog_max', 'tani_samef_top10', 'tani_samef_top50', 'tani_samef_all',
                  'tani_lib_top5', 'tani_base_top25', 'tani_parent_max']
    print('\n## Reachability (fraction of molecules with max Tanimoto >= t; mean)')
    print('| class | asset | mean | >=0.5 | >=0.7 | >=0.85 | =1 |')
    print('|---|---|---|---|---|---|---|')
    summary['reach'] = {}
    for c in (3, 4, 2):
        g = df[df['cls'] == c]
        for col in reach_cols:
            v = g[col].to_numpy(float)
            row = {'mean': float(v.mean()), 'ge05': float((v >= 0.5).mean()), 'ge07': float((v >= 0.7).mean()),
                   'ge085': float((v >= 0.85).mean()), 'eq1': float((v >= 0.999).mean())}
            summary['reach'][f'{KEYS[c]}:{col}'] = row
            print(f'| {KEYS[c]} | {col} | {row["mean"]:.3f} | {row["ge05"]:.3f} | {row["ge07"]:.3f} | '
                  f'{row["ge085"]:.3f} | {row["eq1"]:.3f} |')
    for c in (3, 4, 2):
        g = df[df['cls'] == c]
        print(f'{KEYS[c]}: truth formula in pool {g["truth_formula_in_pool"].mean():.3f}, in targets '
              f'{g["truth_formula_in_targets"].mean():.3f}, pool isomers of the truth formula median '
              f'{g["n_pool_truth_formula"].median():.0f}')

    # ---------------- generation recall (c3)
    g3 = df[df['cls'] == 3]
    print('\n## Generation recall on c3 (row rank of the truth among generated, all parents / strict)')
    print('| variant | any | @1 | @5 | @10 | @25 | @100 | @1000 |')
    print('|---|---|---|---|---|---|---|---|')
    summary['recall_c3'] = {}
    for name, col in [(f'{v}', f'gen_rowrank_{v}') for v in ('enc', 'mix', 'ana')] + \
                     [(f'strict-{v}', f'strict_rowrank_{v}') for v in ('enc', 'mix')]:
        r = g3[col].fillna(0).to_numpy(int)
        row = {'any': float((r > 0).mean())} | {f'@{k}': float(((r > 0) & (r <= k)).mean()) for k in (1, 5, 10, 25, 100, 1000)}
        summary['recall_c3'][name] = row
        print(f'| {name} | ' + ' | '.join(f'{row[k]:.3f}' for k in row) + ' |')
    print(f'c3 generated per molecule: median {g3["n_gen"].median():.0f}, p90 {g3["n_gen"].quantile(0.9):.0f}')
    if 'hit_path' in g3:
        hits = g3[g3['gen_hit'] == True]   # noqa: E712
        print('hit paths:', hits['hit_path'].value_counts().head(12).to_dict())
        print('hit parent source:', hits['hit_parent_src'].value_counts().to_dict(),
              f'parent tani median {hits["hit_parent_tani"].median():.3f}')
        summary['hit_paths'] = hits['hit_path'].value_counts().head(20).to_dict()
        summary['hit_parent_src'] = hits['hit_parent_src'].value_counts().to_dict()

    # ---------------- merge strategies
    if df["cls"].nunique() == 1:
        print("single-class input: merge strategies skipped")
    else:
        merge_section(df, summary)

    # ---------------- runtime
    print('\n## Runtime per molecule (s, one core)')
    rt = {}
    for col in ('t_base', 't_gen'):
        v = df[col].to_numpy(float)
        rt[col] = {'mean': float(v.mean()), 'median': float(np.median(v)), 'p95': float(np.quantile(v, 0.95)),
                   'max': float(v.max())}
        print(f'{col}: ' + ' '.join(f'{k}={x:.2f}' for k, x in rt[col].items()))
    summary['runtime'] = rt
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1, default=float))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
