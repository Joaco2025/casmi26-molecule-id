"""Harness v3 comparison of the pool-only M2 against the pool + generated LTR models (casmi.gen_rank).

One pass per molecule of holdout_v3_s*: candidate_frame, M2 order (ranker.ltr_order), M2 + tail-10 of the generated
candidates, and every G model scoring the same pool + generated rows (pool_gen_frame computed once). Reports per
class MRR@25 (c1, c2p, c3), mrr_lb_est_v3 = 0.14 c1 + 0.27 c2p + 0.59 c3 with cluster-bootstrap CIs (cluster = truth
identity) against M2 and M2+tail10, and the overlap of the v3 truths with the v2/v2h training truths (the LTRs were
trained on v2h only: c2p/c3 are out of sample when the overlap is 0; c1 is the same 245 molecules = in sample).
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.gen_rank import edits_only, load_denovo, order_from_scores, pool_gen_frame  # noqa: E402
from casmi.generate import merge_tail  # noqa: E402
from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import RankWeights, analog_neighbours, candidate_frame, ltr_order  # noqa: E402
from casmi.validation import CLASS_KEYS_V31, LB_WEIGHTS_V3, LB_WEIGHTS_V31, Holdout, load_enc_pred, paired_bootstrap_by_class, seed_of  # noqa: E402

G = {}


def rr_of(ranked, truth_id):
    for i, s in enumerate(ranked[:25]):
        if truth_id is not None and identity(s) == truth_id:
            return 1.0 / (i + 1)
    return 0.0


def process(task):
    seed, mid = task
    h = G['holdouts'][seed]
    g = G['groups'][(seed, mid)]
    truth = identity(g['truth_smiles'].iat[0])
    probs = G['enc'].get((seed, mid))
    ex = h.exclude_ident.get(mid)
    t0 = time.time()
    first, frame = candidate_frame(g, G['lib'], G['idx'], G['tau'], h.exclude_rows.get(mid), h.exclude_ik14.get(mid),
                                   G['w'], G['analogs'], h.exclude_lib_ik.get(mid))
    lists = {'M2': ltr_order(first, frame, G['m2'], ex, probs)}
    t_base = time.time() - t0
    neigh = analog_neighbours(g, G['analogs'], G['lib'], h.exclude_lib_ik.get(mid))
    dn = G['denovo'].get((seed, mid)) if G['denovo'] else None
    both_dn = pool_gen_frame(frame, neigh, g, G['k'], probs, ex, G['budget'], G['top_n'], denovo=dn)
    both = edits_only(both_dn)
    t_gen = time.time() - t0 - t_base
    gen_order = both[both['is_generated'] == 1].sort_values('gen_rank', kind='stable')['smiles'].tolist()
    gen_all = both_dn.loc[both_dn['is_generated'] == 1, 'smiles'].tolist()
    lists['M2+tail10'] = merge_tail(lists['M2'], gen_order, 10)
    for name, model in G['models'].items():
        fr = both_dn if name.startswith('GD') else both
        lists[name] = order_from_scores(first, fr, model.predict(fr)) if len(fr) else list(first)
    rec = {'seed': seed, 'molecule_id': mid, 'cls': int(g['cls'].iat[0]), 'truth': truth, 'n_gen': both.attrs['n_gen'],
           't_base': t_base, 't_gen': t_gen, 't_total': time.time() - t0}
    rec.update({f'rr:{n}': rr_of(lst, truth) for n, lst in lists.items()})
    rec['gen_has_truth'] = bool(truth is not None and any(identity(s) == truth for s in gen_order))
    rec['gen_dn_has_truth'] = bool(truth is not None and any(identity(s) == truth for s in gen_all))
    rec['n_dn'] = int((both_dn['gen_source'] == 1).sum())
    pool_rows = both[both['is_generated'] == 0]
    rec.update(lib_cos_max=float(frame['lib_cos'].max()) if len(frame) else 0.0,
               nb_mcos_max=float(neigh['mcos'].max()) if len(neigh) else 0.0,
               pool_enc_max=float(pool_rows['enc_tani'].max()) if len(pool_rows) else 0.0)
    return rec


def _safe(task):
    try:
        return process(task)
    except Exception as exc:   # noqa: BLE001
        import traceback
        return {'seed': task[0], 'molecule_id': task[1], 'error': f'{exc!r}\n{traceback.format_exc()}'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--enc-pred', nargs='+', required=True)
    ap.add_argument('--m2', default='data/artifacts/ltr_enc')
    ap.add_argument('--models', nargs='+', required=True, help='name=dir of LTRModels trained with GEN features')
    ap.add_argument('--train-holdouts', nargs='*', default=[], help='holdouts whose truths trained the LTRs (overlap)')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--time-budget', type=float, default=5.0)
    ap.add_argument('--top-n', type=int, default=200)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--denovo', nargs='*', default=None,
                    help='cands.parquet of generate_candidates.py: models named GD* score pool + edits + de novo rows')
    args = ap.parse_args()

    from casmi.ltr import LTRModel   # booster loads lazily per worker process
    holdouts = {seed_of(p): Holdout.load(p) for p in args.holdouts}
    groups = {(s, m): d for s, h in holdouts.items() for m, d in h.queries.groupby('molecule_id', sort=False)}
    tasks = list(groups)
    if args.limit:
        tasks = [t for s in holdouts for c in (1, 3, 5, 6) for t in
                 [t for t in tasks if t[0] == s and int(groups[t]['cls'].iat[0]) == c][:args.limit]]
    models = {}
    for spec in args.models:
        name, _, d = spec.partition('=')
        models[name] = LTRModel.load(d)
    m2 = LTRModel.load(args.m2)
    ks = {m.k for m in models.values()}
    if len(ks) != 1:
        raise SystemExit(f'G models disagree on k: {ks}')
    G.update(holdouts=holdouts, groups=groups, enc=load_enc_pred(args.enc_pred), m2=m2, models=models, k=ks.pop(),
             lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
             analogs=AnalogIndex.load(args.analogs, mmap=True), w=RankWeights.parse(args.weights), tau=args.tau,
             budget=args.time_budget, top_n=args.top_n, denovo=load_denovo(args.denovo))
    print(f'{len(tasks)} molecules, models={list(models)}, workers={args.workers}', flush=True)
    t0, recs = time.time(), []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_safe, tasks, chunksize=2), 1):
            recs.append(r)
            if i % 300 == 0:
                print(f'  {i}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(recs)
    out = Path('reports')
    df.drop(columns=[c for c in ('error',) if c in df]).to_parquet(out / f'ltr_gen_v3_{args.tag}_rows.parquet',
                                                                   index=False)
    if 'error' in df and df['error'].notna().any():
        print(f'ERRORS {df["error"].notna().sum()}:', df.loc[df['error'].notna(), 'error'].head(3).tolist(), flush=True)
        df = df[df['error'].isna()]

    train_truth = set()
    for p in args.train_holdouts:
        train_truth |= {identity(s) for s in Holdout.load(p).queries['truth_smiles'].unique()}
    df['in_train_truths'] = df['truth'].isin(train_truth)
    key = [f'{s}:{m}' for s, m in zip(df['seed'], df['molecule_id'])]
    cls_of = dict(zip(key, [CLASS_KEYS_V31[int(c)] for c in df['cls']]))
    cluster = dict(zip(key, [t if isinstance(t, str) else k for t, k in zip(df['truth'], key)]))
    configs = [c[3:] for c in df.columns if c.startswith('rr:')]
    rr = {c: dict(zip(key, df[f'rr:{c}'].astype(float))) for c in configs}
    report = {'tag': args.tag, 'n': len(df), 'overlap_with_train_truths': {
        k: float(df.loc[df['cls'] == c, 'in_train_truths'].mean()) for c, k in CLASS_KEYS_V31.items()
        if (df['cls'] == c).any()}, 'results': {}}
    print('overlap of v3 truths with training truths:', report['overlap_with_train_truths'], flush=True)
    present = [k for k in ('c1', 'c2p', 'c2q', 'c3') if k in set(cls_of.values())]
    metrics = {'lb_v3': LB_WEIGHTS_V3, 'lb_v31': LB_WEIGHTS_V31} if 'c2q' in present else {'lb_v3': LB_WEIGHTS_V3}

    def fmt(b):
        return f'{b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}]' if b else '-'
    for c in configs:
        m = {k: float(np.mean([v for kk, v in rr[c].items() if cls_of[kk] == k])) for k in present}
        e = {'metrics': m}
        for name, wts in metrics.items():
            per_seed = [weighted_score({kk: v for kk, v in rr[c].items() if kk.startswith(f'{s}:')}, cls_of, wts)
                        for s in sorted(holdouts)]
            m[name] = weighted_score(rr[c], cls_of, wts)
            m[f'{name}_sd'] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0
        for base in ('M2', 'M2+tail10'):
            if c != base:
                e[f'vs_{base}'] = {name: class_weighted_bootstrap(rr[base], rr[c], cls_of, wts, n=args.n_boot,
                                                                  clusters=cluster) for name, wts in metrics.items()}
                e[f'vs_{base}']['by_class'] = paired_bootstrap_by_class(rr[base], rr[c], cls_of, n=args.n_boot,
                                                                        clusters=cluster)
        report['results'][c] = e
    for name in metrics:
        print(f'\n### {name}\n| config | ' + ' | '.join(present) + f' | {name} (sd seeds) | vs M2 [IC95] | '
              'vs M2+tail10 [IC95] |')
        print('|---' * (len(present) + 4) + '|')
        for c in configs:
            e, m = report['results'][c], report['results'][c]['metrics']
            print(f'| {c} | ' + ' | '.join(f'{m[k]:.4f}' for k in present) + f' | {m[name]:.4f} ({m[name + "_sd"]:.4f})'
                  f' | {fmt(e.get("vs_M2", {}).get(name))} | {fmt(e.get("vs_M2+tail10", {}).get(name))} |', flush=True)
    for c in configs:
        if c != 'M2':
            bc = report['results'][c]['vs_M2']['by_class']
            print(f'{c} vs M2 by class: ' + ', '.join(f'{k} {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}]'
                                                       for k, b in sorted(bc.items())), flush=True)
    print(f'c3 truth among generated: edits {df.loc[df["cls"] == 3, "gen_has_truth"].mean():.3f}, edits+de novo '
          f'{df.loc[df["cls"] == 3, "gen_dn_has_truth"].mean():.3f}; '
          f't_base {df["t_base"].mean():.2f}s t_gen {df["t_gen"].mean():.2f}s (p95 {df["t_gen"].quantile(0.95):.2f}) '
          f't_total {df["t_total"].mean():.2f}s per molecule', flush=True)
    report['runtime'] = {c: {'mean': float(df[c].mean()), 'p95': float(df[c].quantile(0.95))}
                         for c in ('t_base', 't_gen', 't_total')}
    (out / f'ltr_gen_v3_{args.tag}.json').write_text(json.dumps(report, indent=1, default=float))
    print('wrote', out / f'ltr_gen_v3_{args.tag}.json', flush=True)


if __name__ == '__main__':
    main()
