"""Out-of-fold G-nopop vs G-nopop + in-silico fragmentation features (casmi.fragscore), on the LTR-gen rows.

Same data, folds and protocol as scripts/train_ltr_gen.py (imported, not modified): pool top-K rows of DATA +
generated edit rows (gen_source 0) of GEN, exclude_ident drops the pool class-3 truth rows, identity-grouped folds
over molecules (seed 0), trained on honest and predicted out-of-fold on std and honest. FRAG dirs hold
frag_<variant>.parquet (scripts/frag_features.py), joined on (variant, seed, molecule_id, smiles); the *_rel / *_rk
columns are computed within each molecule's scored list (pool + generated), as at inference.

Bases (--bases): nopop = G-nopop features (no pop, log_nsid, log_npmid, pop_rel, rule_score, rule_rank), pop = G
features; with --denovo the de novo rows (gen_source 1) stay and DN_FEATURES are added (names GD-*). Per base X:
X (retrained here), with --frag-all X-frag (+ FRAG_FEATURES) and X-fragbase (+ FRAG_BASE), and with --topn N
X-frag-topN: fragment features only for the N best rows of X's OOF score (NaN elsewhere, relatives within those N),
the cheap inference variant (X is its first stage, saved in <model>/topn_ranker).
Reports per class MRR@25 (c1, c2, c2b, c3), lb_est, lb_v3 with cluster-bootstrap CIs vs the first base, each top-N
config vs its own base, and --pairs A:B.
--save-dir saves every config trained on all honest molecules (rounds = median OOF best iteration).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from casmi.fragscore import FRAG_BASE, FRAG_FEATURES, FRAG_REL_SOURCES, add_frag_relative  # noqa: E402
from casmi.lbstats import LB_EST, LB_V3, class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.ltr import ENC_FEATURES, GROUP_COLS, LTR_PARAMS, REL_FEATURES, LTRModel, add_relative, group_kfold, predict_scores, rerank, train_lambdarank  # noqa: E402
from casmi.ranker import BASE_FEATURES  # noqa: E402
from casmi.validation import CLASS_KEYS, paired_bootstrap_by_class  # noqa: E402
from train_ltr_gen import DN_FEATURES, GEN_FEATURES, HOLDOUT_DIRS, POP_FEATURES, keys_of, mol_key, rr_of  # noqa: E402

KEY = ['variant', 'seed', 'molecule_id', 'smiles']


def mask_topn(df, scores, n):
    """FRAG_BASE set to NaN outside the n best rows (by `scores`) of each molecule; relatives recomputed."""
    rank = pd.Series(-scores).groupby([df[c].to_numpy() for c in GROUP_COLS], sort=False).rank(method='first')
    out = df.copy()
    out.loc[rank.to_numpy() > n, FRAG_BASE] = np.nan
    return add_frag_relative(out.drop(columns=[c for c in FRAG_FEATURES if c not in FRAG_BASE and c in out.columns]),
                             GROUP_COLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/artifacts/ltr_data_enc_2247113')
    ap.add_argument('--gen', nargs='+', required=True)
    ap.add_argument('--frag', nargs='+', required=True, help='dirs with frag_<variant>.parquet')
    ap.add_argument('--k', type=int, default=500)
    ap.add_argument('--holdouts-root', default='data/artifacts')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--topn', type=int, nargs='*', default=[])
    ap.add_argument('--only', default=None, help='comma list of configs (the bases always run)')
    ap.add_argument('--bases', default='nopop', help='comma list of base feature sets: nopop (G-nopop), pop (G)')
    ap.add_argument('--denovo', action='store_true',
                    help='keep the de novo generated rows (gen_source 1) and DN_FEATURES: GD models')
    ap.add_argument('--frag-all', action='store_true', help='also <base>-frag and <base>-fragbase (all rows)')
    ap.add_argument('--pairs', nargs='*', default=[], help='extra A:B comparisons (diff = B - A)')
    ap.add_argument('--seeds', default=None, help='comma list to restrict seeds (smoke runs)')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--save-dir', default=None)
    ap.add_argument('--frag-params', default='{}', help='JSON FragScorer params recorded in frag.json')
    args = ap.parse_args()
    t0 = time.time()

    pool = pd.concat([pd.read_parquet(Path(args.data) / f'rows_{v}.parquet') for v in ('std', 'honest')],
                     ignore_index=True)
    pool = pool[pool.groupby(GROUP_COLS, sort=False).cumcount() < args.k].reset_index(drop=True)
    gen = pd.concat([pd.read_parquet(p) for d in args.gen for p in sorted(Path(d).glob('gen_rows_*.parquet'))],
                    ignore_index=True)
    if 'gen_source' not in gen:
        gen['gen_source'], gen['dn_lp'] = 0.0, np.nan
    if not args.denovo:
        gen = gen[gen['gen_source'] == 0]
    mols = pd.concat([pd.read_parquet(Path(args.data) / f'molecules_{v}.parquet') for v in ('std', 'honest')],
                     ignore_index=True)
    if args.seeds:
        keep = [int(s) for s in args.seeds.split(',')]
        pool, gen, mols = (d[d['seed'].isin(keep)].reset_index(drop=True) for d in (pool, gen, mols))
    excl = {}
    for v in ('std', 'honest'):
        for s in sorted(mols.loc[mols['variant'] == v, 'seed'].unique()):
            p = Path(args.holdouts_root) / HOLDOUT_DIRS[v].format(seed=s) / 'exclusions.json'
            for m, idents in json.loads(p.read_text()).get('ident', {}).items():
                excl[mol_key(v, s, m)] = set(idents)
    pk = keys_of(pool)
    drop = np.array([l == 1 and t in excl.get(k, ()) for k, t, l in zip(pk, pool['truth_ident'], pool['label'])])
    pool = pool[~drop].reset_index(drop=True)
    pool['is_generated'] = 0
    for c in GEN_FEATURES[1:] + DN_FEATURES:
        pool[c] = np.nan
    gen = gen[[c for c in pool.columns if c in gen.columns]]
    both = add_relative(pd.concat([pool, gen], ignore_index=True), GROUP_COLS)
    del pool, gen
    frag = pd.concat([pd.read_parquet(p) for d in args.frag for p in sorted(Path(d).glob('frag_*.parquet'))
                      if not p.name.startswith('frag_molecules')], ignore_index=True)
    frag = frag.drop_duplicates(KEY)
    frag['seed'] = frag['seed'].astype(both['seed'].dtype)
    n0 = len(both)
    both = both.merge(frag, on=KEY, how='left')
    assert len(both) == n0
    print(f'rows {len(both)}, molecules {len(mols)}, frag coverage {both["fs_nfrag"].notna().mean():.4f}, '
          f'fs_int non-NaN {both["fs_int"].notna().mean():.4f} ({time.time() - t0:.0f}s)', flush=True)
    both = add_frag_relative(both, GROUP_COLS)

    cls_of = {mol_key(v, s, m): CLASS_KEYS[int(c)] for v, s, m, c in
              zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['cls'])}
    cluster = {mol_key(v, s, m): (t if isinstance(t, str) else mol_key(v, s, m)) for v, s, m, t in
               zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['truth_ident'])}
    uniq = np.array(sorted(cls_of), dtype=object)
    fold_of = dict(zip(uniq, group_kfold(np.array([str(cluster[k]) for k in uniq], dtype=object), args.folds, 0)))
    first_of = {mol_key(v, s, m): [x for x in (f if isinstance(f, str) else '').split(';') if x] for v, s, m, f in
                zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['first'])}
    truth_of = {mol_key(v, s, m): t for v, s, m, t in
                zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['truth_ident'])}

    full = BASE_FEATURES + REL_FEATURES + ENC_FEATURES + GEN_FEATURES + (DN_FEATURES if args.denovo else [])
    prefix = 'GD' if args.denovo else 'G'
    base_sets = {f'{prefix}-nopop': [f for f in full if f not in POP_FEATURES], prefix: list(full)}
    bases = {f'{prefix}-nopop' if b == 'nopop' else prefix: None for b in args.bases.split(',')}
    configs = {}
    for b in bases:
        configs[b] = (both, base_sets[b])
        if args.frag_all:
            configs[f'{b}-frag'] = (both, base_sets[b] + FRAG_FEATURES)
            configs[f'{b}-fragbase'] = (both, base_sets[b] + FRAG_BASE)
    if args.only:
        want = set(bases) | set(args.only.split(','))
        configs = {k: v for k, v in configs.items() if k in want}
    ref = next(iter(bases))
    topn_of = {}

    keys_all = keys_of(both)
    folds_all = np.array([fold_of[k] for k in keys_all])
    ident_all = np.array([str(cluster[k]) for k in keys_all], dtype=object)
    is_tr = (both['variant'] == 'honest').to_numpy()

    def oof(df, feats):
        scores, best, gains = np.zeros(len(df)), [], []
        for f in range(args.folds):
            tr = is_tr & (folds_all != f)
            b = train_lambdarank(df[tr], feats, params=LTR_PARAMS, num_threads=args.threads, es_key=ident_all[tr])
            te = folds_all == f
            scores[te] = predict_scores(b, df[te], feats, num_threads=args.threads or 8)
            best.append(b.best_iteration)
            gains.append(b.feature_importance('gain'))
        return scores, best, dict(sorted(zip(feats, map(float, np.mean(gains, 0))), key=lambda t: -t[1]))

    idx = pd.Series(np.arange(len(both))).groupby(keys_all, sort=False).apply(np.asarray).to_dict()

    def ranked_lists(df, scores):
        out = {}
        for k in cls_of:
            i = idx.get(k, np.zeros(0, int))
            out[k] = rerank(first_of[k], df.iloc[i], scores[i]) if len(i) else list(first_of[k])
        return out

    rr, info = {}, {}
    todo = list(configs.items())
    while todo:
        name, (df, feats) = todo.pop(0)
        t1 = time.time()
        sc, best, gain = oof(df, feats)
        rr[name] = {k: rr_of(v, truth_of[k]) for k, v in ranked_lists(df, sc).items()}
        info[name] = {'features': feats, 'best_iteration': best, 'importance_gain': gain}
        print(f'{name}: oof in {time.time() - t1:.0f}s best_it={best}; top gains: '
              + ', '.join(f'{f} {g:.0f}' for f, g in list(gain.items())[:12]), flush=True)
        if name in bases:   # top-N variants ranked by this base's OOF score (the first stage at inference)
            for n in args.topn:
                cname = f'{name}-frag-top{n}'
                configs[cname] = (mask_topn(both, sc, n), base_sets[name] + FRAG_FEATURES)
                topn_of[cname] = (n, name)
                todo.append((cname, configs[cname]))
    pairs = [(ref, c) for c in rr if c != ref] + [(topn_of[c][1], c) for c in topn_of if topn_of[c][1] != ref]
    pairs += [tuple(p.split(':')) for p in args.pairs if all(x in rr for x in p.split(':'))]

    report = {'tag': args.tag, 'k': args.k, 'configs': info, 'results': {}}
    for v in ('std', 'honest'):
        res = {}
        for name, d in rr.items():
            dv = {k: x for k, x in d.items() if k.startswith(v + ':')}
            r = {f'mrr_{c}': float(np.mean([x for k, x in dv.items() if cls_of[k] == c])) for c in
                 ('c1', 'c2', 'c2b', 'c3')}
            r['lb_est'] = weighted_score(dv, cls_of, LB_EST)
            r['lb_v3'] = weighted_score(dv, cls_of, LB_V3)
            res[name] = {'metrics': r}
        for a_name, b_name in pairs:
            a = {k: x for k, x in rr[a_name].items() if k.startswith(v + ':')}
            dv = {k: x for k, x in rr[b_name].items() if k.startswith(v + ':')}
            res[b_name][f'vs_{a_name}'] = {
                'lb_v3': class_weighted_bootstrap(a, dv, cls_of, LB_V3, n=args.n_boot, clusters=cluster),
                'lb_est': class_weighted_bootstrap(a, dv, cls_of, LB_EST, n=args.n_boot, clusters=cluster),
                'by_class': paired_bootstrap_by_class(a, dv, {k: cls_of[k] for k in a}, n=args.n_boot,
                                                      clusters=cluster)}
        report['results'][v] = res
        print(f'\n### {v}\n| config | c1 | c2 | c2b | c3 | lb_est | lb_v3 |\n|---|---|---|---|---|---|---|')
        for name, e in res.items():
            m = e['metrics']
            print(f'| {name} | {m["mrr_c1"]:.4f} | {m["mrr_c2"]:.4f} | {m["mrr_c2b"]:.4f} | {m["mrr_c3"]:.4f} | '
                  f'{m["lb_est"]:.4f} | {m["lb_v3"]:.4f} |', flush=True)
        for a_name, b_name in pairs:
            b = res[b_name][f'vs_{a_name}']
            print(f'{b_name} - {a_name}: ' + ', '.join(
                f'{mt} {b[mt]["diff"]:+.4f} [{b[mt]["lo"]:+.4f}, {b[mt]["hi"]:+.4f}]' for mt in ('lb_v3', 'lb_est'))
                + ' | ' + ', '.join(f'{c} {x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}]'
                                    for c, x in sorted(b['by_class'].items())), flush=True)
    out = Path('reports')
    (out / f'ltr_frag_{args.tag}.json').write_text(json.dumps(report, indent=1, default=float))
    (out / f'ltr_frag_{args.tag}_rr.json').write_text(json.dumps(rr))
    print('wrote', out / f'ltr_frag_{args.tag}.json', flush=True)

    if args.save_dir:
        def save(name, path):
            df, feats = configs[name]
            its = [i for i in info[name]['best_iteration'] if i]
            rounds = max(int(np.median(its)), 1) if its else None
            b = train_lambdarank(df[is_tr], feats, params=LTR_PARAMS, num_threads=args.threads, num_rounds=rounds)
            LTRModel(b, feats, args.k).save(path, train_variant='honest', weights='pop=1,coconut=0,lib=2,analog=100',
                                            tau=0.8, analogs='analogs_val')
            (path / 'gen.json').write_text(json.dumps(
                {'config': name, 'gen_dirs': args.gen, 'top_n': 200, 'time_budget': 5.0, 'denovo': args.denovo,
                 'parents': '10 rule + 5 enc + 10 analogs', 'n_formulas': 3, 'max_depth': 2, 'rounds': rounds},
                indent=1))
            print(f'saved {name} -> {path} rounds={rounds}', flush=True)
        for name, (df, feats) in configs.items():
            path = Path(args.save_dir) / name.lower().replace('-', '_')
            save(name, path)
            if any(f in FRAG_BASE for f in feats):
                topn, ranker = topn_of.get(name, (None, None))
                (path / 'frag.json').write_text(json.dumps(
                    {'frag_dirs': args.frag, 'scorer': json.loads(args.frag_params), 'topn': topn,
                     'topn_ranker': f'{ranker} (trained here, saved in topn_ranker/)' if topn else None,
                     'rel_sources': FRAG_REL_SOURCES}, indent=1))
                if topn:
                    save(ranker, path / 'topn_ranker')


if __name__ == '__main__':
    main()
