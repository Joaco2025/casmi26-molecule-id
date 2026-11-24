"""Out-of-fold LambdaRank with generated candidates (build_ltr_dataset_gen.py rows) vs the pool-only M2.

Configs (all trained on the honest variant, predicted out-of-fold on both; identity-grouped folds over molecules,
identical for every config, as train_ltr.py --fold-unit molecules):
  M2           pool rows (top-K), BASE + REL + ENC features                      (phase-2 model, retrained here)
  M2+tail10    M2 order, then the generated candidates (gen_rank order) in positions 16-25 (casmi.generate.merge_tail)
  G            pool + generated rows, M2 features + GEN_FEATURES
  *-nopop      the same without pop, log_nsid, log_npmid, pop_rel, rule_score, rule_rank
The harness's exclude_ident (class-3 truth) drops the POOL truth rows; a generated truth stays a positive.
Reports per class MRR@25, mrr_lb_est, lb_v3 = 0.14 c1 + 0.27 c2 + 0.59 c3 with cluster-bootstrap CIs (cluster =
truth identity). With --final DIR the best G config is saved only if its honest lb_v3 gain over M2 has CI lo > 0.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.generate import merge_tail  # noqa: E402
from casmi.lbstats import LB_EST, LB_V3, class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.ltr import ENC_FEATURES, GROUP_COLS, LTR_PARAMS, REL_FEATURES, LTRModel, add_relative, group_kfold, predict_scores, rerank, train_lambdarank  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import BASE_FEATURES  # noqa: E402
from casmi.validation import CLASS_KEYS, paired_bootstrap_by_class  # noqa: E402

GEN_FEATURES = ['is_generated', 'gen_depth', 'gen_parent_tani', 'gen_parent_rank', 'gen_parent_kind', 'gen_score',
                'gen_rank']
DN_FEATURES = ['gen_source', 'dn_lp']
POP_FEATURES = ['pop', 'log_nsid', 'log_npmid', 'pop_rel', 'rule_score', 'rule_rank']
HOLDOUT_DIRS = {'std': 'holdout_v2_s{seed}', 'honest': 'holdout_v2h_s{seed}'}
TOP = 25


def mol_key(v, s, m):
    return f'{v}:{int(s)}:{m}'


def keys_of(df):
    return np.array([mol_key(v, s, m) for v, s, m in zip(df['variant'], df['seed'], df['molecule_id'])], dtype=object)


def rr_of(ranked, truth):
    if not isinstance(truth, str):
        return 0.0
    for i, s in enumerate(ranked[:TOP]):
        if identity(s) == truth:
            return 1.0 / (i + 1)
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/artifacts/ltr_data_enc_2247113')
    ap.add_argument('--gen', nargs='+', required=True, help='dirs with gen_rows_<variant>.parquet')
    ap.add_argument('--k', type=int, default=500)
    ap.add_argument('--holdouts-root', default='data/artifacts')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--final', default=None)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--seeds', default=None, help='comma list to restrict seeds (smoke runs)')
    ap.add_argument('--only', default=None, help='comma list of configs (M2 always runs as the baseline)')
    ap.add_argument('--save-prefix', default=None, help='save every G config to <prefix><config> (no gate)')
    args = ap.parse_args()
    t0 = time.time()

    pool = pd.concat([pd.read_parquet(Path(args.data) / f'rows_{v}.parquet') for v in ('std', 'honest')],
                     ignore_index=True)
    pool = pool[pool.groupby(GROUP_COLS, sort=False).cumcount() < args.k].reset_index(drop=True)
    gen = pd.concat([pd.read_parquet(p) for d in args.gen for p in sorted(Path(d).glob('gen_rows_*.parquet'))],
                    ignore_index=True)
    mols = pd.concat([pd.read_parquet(Path(args.data) / f'molecules_{v}.parquet') for v in ('std', 'honest')],
                     ignore_index=True)
    if args.seeds:
        keep = [int(s) for s in args.seeds.split(',')]
        pool, gen, mols = (d[d['seed'].isin(keep)].reset_index(drop=True) for d in (pool, gen, mols))
    print(f'pool rows {len(pool)}, generated rows {len(gen)}, molecules {len(mols)} ({time.time() - t0:.0f}s)',
          flush=True)

    excl = {}
    for v in ('std', 'honest'):
        for s in sorted(mols.loc[mols['variant'] == v, 'seed'].unique()):
            p = Path(args.holdouts_root) / HOLDOUT_DIRS[v].format(seed=s) / 'exclusions.json'
            for m, idents in json.loads(p.read_text()).get('ident', {}).items():
                excl[mol_key(v, s, m)] = set(idents)
    pk = keys_of(pool)
    drop = np.array([l == 1 and t in excl.get(k, ()) for k, t, l in zip(pk, pool['truth_ident'], pool['label'])])
    pool = pool[~drop].reset_index(drop=True)
    print(f'exclude_ident: dropped {int(drop.sum())} pool truth rows', flush=True)
    pool['is_generated'] = 0
    for c in GEN_FEATURES[1:] + DN_FEATURES:
        pool[c] = np.nan
    if 'gen_source' not in gen:   # datasets built before the de novo source
        gen['gen_source'], gen['dn_lp'] = 0.0, np.nan
    gen = gen[[c for c in pool.columns if c in gen.columns]]
    pool_rel = add_relative(pool, GROUP_COLS)
    both = add_relative(pd.concat([pool, gen[gen['gen_source'] == 0]], ignore_index=True), GROUP_COLS)
    both_dn = add_relative(pd.concat([pool, gen], ignore_index=True), GROUP_COLS) if (gen['gen_source'] == 1).any() \
        else None

    cls_of = {mol_key(v, s, m): CLASS_KEYS[int(c)] for v, s, m, c in
              zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['cls'])}
    cluster = {mol_key(v, s, m): (t if isinstance(t, str) else mol_key(v, s, m)) for v, s, m, t in
               zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['truth_ident'])}
    uniq = np.array(sorted(cls_of), dtype=object)
    fold_of = dict(zip(uniq, group_kfold(np.array([str(cluster[k]) for k in uniq], dtype=object), args.folds, 0)))

    m2 = BASE_FEATURES + REL_FEATURES + ENC_FEATURES
    sw08 = dict(LTR_PARAMS, lambdarank_truncation_level=60)   # best c2-reweighted config of the LTR sweep
    configs = {'M2': (pool_rel, m2, LTR_PARAMS),
               'M2-nopop': (pool_rel, [f for f in m2 if f not in POP_FEATURES], LTR_PARAMS),
               'G': (both, m2 + GEN_FEATURES, LTR_PARAMS),
               'G-nopop': (both, [f for f in m2 + GEN_FEATURES if f not in POP_FEATURES], LTR_PARAMS),
               'G-sw08': (both, m2 + GEN_FEATURES, sw08)}
    if both_dn is not None:   # + de novo rows (gen_source 1)
        configs.update({'GD': (both_dn, m2 + GEN_FEATURES + DN_FEATURES, LTR_PARAMS),
                        'GD-sw08': (both_dn, m2 + GEN_FEATURES + DN_FEATURES, sw08),
                        'GD-nopop': (both_dn, [f for f in m2 + GEN_FEATURES + DN_FEATURES if f not in POP_FEATURES],
                                     LTR_PARAMS)})
    if args.only:
        want = {'M2'} | set(args.only.split(','))
        configs = {k: v for k, v in configs.items() if k in want}

    def oof(df, feats, params):
        keys = keys_of(df)
        folds = np.array([fold_of[k] for k in keys])
        ident = np.array([str(cluster[k]) for k in keys], dtype=object)
        is_tr = (df['variant'] == 'honest').to_numpy()
        scores, best, gains = np.zeros(len(df)), [], []
        for f in range(args.folds):
            tr = is_tr & (folds != f)
            b = train_lambdarank(df[tr], feats, params=params, num_threads=args.threads, es_key=ident[tr])
            te = folds == f
            scores[te] = predict_scores(b, df[te], feats, num_threads=args.threads or 8)
            best.append(b.best_iteration)
            gains.append(b.feature_importance('gain'))
        return scores, best, dict(sorted(zip(feats, map(float, np.mean(gains, 0))), key=lambda t: -t[1]))

    first_of = {mol_key(v, s, m): [x for x in (f if isinstance(f, str) else '').split(';') if x] for v, s, m, f in
                zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['first'])}
    truth_of = {mol_key(v, s, m): t for v, s, m, t in
                zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['truth_ident'])}
    gen_sorted = gen[gen['gen_source'] == 0].sort_values('gen_rank', kind='stable')
    gen_list = \
        {k: g['smiles'].tolist() for k, g in gen_sorted.assign(_k=keys_of(gen_sorted)).groupby('_k', sort=False)}

    def ranked_lists(df, scores):
        keys = keys_of(df)
        idx = pd.Series(np.arange(len(df))).groupby(keys, sort=False).apply(np.asarray).to_dict()
        out = {}
        for k in cls_of:
            i = idx.get(k, np.zeros(0, int))
            out[k] = rerank(first_of[k], df.iloc[i], scores[i]) if len(i) else list(first_of[k])
        return out

    report = {'tag': args.tag, 'k': args.k, 'configs': {}, 'results': {}}
    rr, info = {}, {}
    for name, (df, feats, params) in configs.items():
        t1 = time.time()
        sc, best, gain = oof(df, feats, params)
        lists = ranked_lists(df, sc)
        rr[name] = {k: rr_of(lists[k], truth_of[k]) for k in cls_of}
        info[name] = {'features': feats, 'best_iteration': best, 'importance_gain': gain}
        if name in ('M2', 'M2-nopop'):
            tail = f'{name}+tail10'
            rr[tail] = {k: rr_of(merge_tail(lists[k], gen_list.get(k, []), 10), truth_of[k]) for k in cls_of}
        print(f'{name}: oof in {time.time() - t1:.0f}s best_it={best}', flush=True)
    report['configs'] = info

    for v in ('std', 'honest'):
        res = {}
        for name, d in rr.items():
            dv = {k: x for k, x in d.items() if k.startswith(v + ':')}
            r = {f'mrr_{c}': float(np.mean([x for k, x in dv.items() if cls_of[k] == c])) for c in
                 ('c1', 'c2', 'c2b', 'c3')}
            r['lb_est'] = weighted_score(dv, cls_of, LB_EST)
            r['lb_v3'] = weighted_score(dv, cls_of, LB_V3)
            res[name] = {'metrics': r}
        for name in rr:
            for base in [b for b in ('M2', 'M2+tail10') if b in rr]:
                if name == base:
                    continue
                a = {k: x for k, x in rr[base].items() if k.startswith(v + ':')}
                b = {k: x for k, x in rr[name].items() if k.startswith(v + ':')}
                res[name][f'vs_{base}'] = {
                    'lb_v3': class_weighted_bootstrap(a, b, cls_of, LB_V3, n=args.n_boot, clusters=cluster),
                    'lb_est': class_weighted_bootstrap(a, b, cls_of, LB_EST, n=args.n_boot, clusters=cluster),
                    'by_class': paired_bootstrap_by_class(a, b, {k: cls_of[k] for k in a}, n=args.n_boot,
                                                          clusters=cluster)}
        report['results'][v] = res
        print(f'\n### {v}\n| config | c1 | c2 | c2b | c3 | lb_est | lb_v3 | lb_v3 vs M2 [CI] | lb_v3 vs M2+tail10 [CI] |')
        print('|---|---|---|---|---|---|---|---|---|')
        for name, e in res.items():
            m = e['metrics']
            cmp = []
            for base in [b for b in ('M2', 'M2+tail10') if b in rr]:
                b = e.get(f'vs_{base}')
                cmp.append(f'{b["lb_v3"]["diff"]:+.4f} [{b["lb_v3"]["lo"]:+.4f}, {b["lb_v3"]["hi"]:+.4f}]' if b else '-')
            print(f'| {name} | {m["mrr_c1"]:.4f} | {m["mrr_c2"]:.4f} | {m["mrr_c2b"]:.4f} | {m["mrr_c3"]:.4f} | '
                  f'{m["lb_est"]:.4f} | {m["lb_v3"]:.4f} | {cmp[0]} | {cmp[1]} |', flush=True)
        for name in [n for n in ('G', 'G-nopop', 'G-sw08', 'GD', 'GD-sw08', 'GD-nopop', 'M2+tail10') if n in res]:
            bc = res[name]['vs_M2']['by_class']
            print(f'{name} vs M2 by class: ' + ', '.join(
                f'{c} {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}]' for c, b in sorted(bc.items())), flush=True)

    out = Path('reports')
    (out / f'ltr_gen_{args.tag}.json').write_text(json.dumps(report, indent=1, default=float))
    (out / f'ltr_gen_{args.tag}_rr.json').write_text(json.dumps(rr))
    print('wrote', out / f'ltr_gen_{args.tag}.json', flush=True)

    def save(name, path):
        df, feats, params = configs[name]
        its = [i for i in info[name]['best_iteration'] if i]
        rounds = max(int(np.median(its)), 1) if its else None
        tr = df[df['variant'] == 'honest']
        b = train_lambdarank(tr, feats, params=params, num_threads=args.threads, num_rounds=rounds)
        overrides = {k: v for k, v in params.items() if LTR_PARAMS.get(k) != v} or None
        LTRModel(b, feats, args.k).save(path, train_variant='honest', weights='pop=1,coconut=0,lib=2,analog=100',
                                        tau=0.8, analogs='analogs_val', params=overrides)
        Path(path, 'gen.json').write_text(json.dumps(
            {'config': name, 'gen_dirs': args.gen, 'top_n': 200, 'time_budget': 5.0,
             'parents': '10 rule + 5 enc + 10 analogs', 'n_formulas': 3, 'max_depth': 2, 'rounds': rounds}, indent=1))
        print(f'final: {name} -> {path} rounds={rounds}', flush=True)

    gnames = [n for n in configs if n.startswith('G')]
    if args.save_prefix:   # every G config, no gate: candidates for an external decision (e.g. harness v3)
        for name in gnames:
            save(name, f'{args.save_prefix}{name.lower().replace("-", "_")}')
    if args.final:
        hon = report['results']['honest']
        cand = [n for n in gnames if hon[n]['vs_M2']['lb_v3']['lo'] > 0]
        if not cand:
            print('final: no G config improves honest lb_v3 over M2 with CI lo > 0; nothing saved', flush=True)
            return
        save(max(cand, key=lambda n: hon[n]['metrics']['lb_v3']), args.final)


if __name__ == '__main__':
    main()
