"""Harness v3.1: G-nopop vs G-nopop + in-silico fragmentation features (casmi.fragscore), paired per molecule.

One pass per molecule of holdout_v31_s*: candidate_frame -> spectral analogs -> casmi.gen_rank.pool_gen_frame (pool
top-K + generated edit rows, computed once) -> fragment features of every row (FragScorer) -> every model scores the
same rows. Models with FRAG_BASE features get the *_rel / *_rk columns within the scored list; a model whose frag.json
has `topn` N gets fragment features only on the N best rows of its own first stage (<dir>/topn_ranker, else
--topn-ranker), NaN elsewhere, as it was trained. With --denovo, models with DN_FEATURES (GD) score pool + edits +
de novo rows appended as infer stage C does (gen_rank.gd_payload + append_denovo); --gated NAME=GD:G is the
production gate: GD on pool + edits + the n_return best de novo rows where lib_cos_max < gate, else the G order.
Reports per class MRR@25 (c1, c2p, c2q, c3), mrr_lb_est_v31 and mrr_lb_est_v3 with cluster-bootstrap CIs
(cluster = truth identity) vs each --baselines model, and the fragment timing (one core): all rows and top-N rows.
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
from casmi.fragscore import FRAG_BASE, FRAG_FEATURES, FragScorer, add_frag_relative  # noqa: E402
from casmi.gen_rank import append_denovo, gd_payload, load_denovo, order_from_scores, pool_gen_frame  # noqa: E402
from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import RankWeights, analog_neighbours, candidate_frame  # noqa: E402
from casmi.validation import CLASS_KEYS_V31, LB_WEIGHTS_V3, LB_WEIGHTS_V31, Holdout, load_enc_pred, paired_bootstrap_by_class, seed_of  # noqa: E402

G = {}


def rr_of(ranked, truth_id):
    for i, s in enumerate(ranked[:25]):
        if truth_id is not None and identity(s) == truth_id:
            return 1.0 / (i + 1)
    return 0.0


def with_frag(both, fr, mask=None):
    df = both.drop(columns=[c for c in FRAG_FEATURES if c in both.columns]).copy()
    vals = fr.to_numpy(float).copy()
    if mask is not None:
        vals[~mask] = np.nan
    df[FRAG_BASE] = vals
    return add_frag_relative(df, ['_grp'])


def frag_frame(df, feats_of, mask=None):
    """df + FRAG_BASE from `feats_of` (smiles -> row of FRAG_BASE values), NaN outside `mask`, + rel/rk in the list."""
    vals = np.array([feats_of[s] for s in df['smiles']], float).reshape(len(df), len(FRAG_BASE))
    return with_frag(df, pd.DataFrame(vals, columns=FRAG_BASE), mask)


def is_gd(model):
    return 'gen_source' in model.features


def score_model(name, frame_df, feats_of, scores_cache, rec, g):
    """Scores of model `name` on `frame_df` (one of the molecule's candidate lists), with fragment features as it was
    trained: all rows, or the top-N rows of its own first-stage ranker (topn_ranker/)."""
    model = G['models'][name]
    if not any(f in FRAG_BASE for f in model.features):
        return frame_df, model.predict(frame_df)
    topn = G['topn'].get(name)
    if not topn:
        df = frag_frame(frame_df, feats_of)
        return df, model.predict(df)
    ranker = G['rankers'][name]
    key = (G['ranker_key'][name], id(frame_df))
    sc0 = scores_cache.get(key)
    if sc0 is None:
        sc0 = scores_cache[key] = ranker.predict(frame_df)   # first stage: no fragment features
    sel = np.zeros(len(frame_df), bool)
    sel[np.argsort(-sc0, kind='stable')[:topn]] = True
    tk = f't_frag_top{topn}' + ('_dn' if is_gd(model) else '')
    if tk not in rec:
        t2 = time.time()
        FragScorer(**G['scorer']).score(frame_df['smiles'].to_numpy()[sel].tolist(), g)
        rec[tk] = time.time() - t2
    df = frag_frame(frame_df, feats_of, sel)
    return df, model.predict(df)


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
    neigh = analog_neighbours(g, G['analogs'], G['lib'], h.exclude_lib_ik.get(mid))
    both = pool_gen_frame(frame, neigh, g, G['k'], probs, ex, G['budget'], G['top_n'])
    t_base = time.time() - t0
    lib_max = float(frame['lib_cos'].max()) if len(frame) else 0.0
    rec = {'seed': seed, 'molecule_id': mid, 'cls': int(g['cls'].iat[0]), 'truth': truth, 'n_rows': len(both),
           't_base': t_base, 'lib_cos_max': lib_max}
    frames = {'edits': both}
    dn_all = G['denovo'].get((seed, mid)) if G['denovo'] else None
    payload = None
    if dn_all is not None and len(both):   # de novo rows appended exactly as infer's stage C (gen_rank.append_denovo)
        skip = np.array([identity(s) in ex for s in frame['smiles'].iloc[:G['k']]], bool) if ex else None
        payload = gd_payload(frame, both, neigh, g, first, G['k'], probs, skip)
        if payload['targets']:
            frames['dn'] = append_denovo(payload, dn_all, probs, G['top_n'])
            frames['dn_ret'] = append_denovo(payload, dn_all.head(G['n_return']), probs, G['top_n'])
        else:
            payload = None
    for f in ('dn', 'dn_ret'):
        frames.setdefault(f, both)
    rec['n_dn'] = int((frames['dn']['is_generated'] == 1).sum() - (both['is_generated'] == 1).sum())
    rec['gate'] = bool(lib_max < G['gate'] and payload is not None)
    t1 = time.time()
    scorer = FragScorer(**G['scorer'])   # fresh scorer: cold-cache timing, as one Kaggle molecule
    fr = scorer.score(both['smiles'].tolist(), g)
    rec['t_frag'] = time.time() - t1
    feats_of = dict(zip(both['smiles'], fr.to_numpy(float)))
    extra = [s for s in frames['dn']['smiles'] if s not in feats_of]
    if extra:
        t1 = time.time()
        feats_of.update(zip(extra, scorer.score(extra, g).to_numpy(float)))
        rec['t_frag_dn_extra'] = time.time() - t1
    lists, cache = {}, {}
    for name, model in G['models'].items():
        if len(both) == 0:
            lists[name] = list(first)
            continue
        fdf = frames['dn'] if is_gd(model) else both
        df, sc = score_model(name, fdf, feats_of, cache, rec, g)
        lists[name] = order_from_scores(first, df, sc)
    for name, (gd_name, g_name) in G['gated'].items():   # production gate: GD on n_return de novo rows, else G
        if rec['gate'] and len(both):
            df, sc = score_model(gd_name, frames['dn_ret'], feats_of, cache, rec, g)
            lists[name] = order_from_scores(first, df, sc)
        else:
            lists[name] = lists[g_name]
    rec.update({f'rr:{n}': rr_of(lst, truth) for n, lst in lists.items()})
    if truth is not None:
        sm = frames['dn']['smiles'].tolist()
        hit = np.array([identity(s) == truth for s in sm])
        if hit.any():   # where does the truth stand on the fragment features within its list
            full = frag_frame(frames['dn'], feats_of)
            i = int(np.flatnonzero(hit)[0])
            rec.update({f'truth_{c}': float(full[c].iat[i]) for c in ('fs_sqrt_rk', 'fs_score_rk', 'fs_excess_rk')})
            rec['truth_generated'] = int(full['is_generated'].iat[i])
            rec['truth_denovo'] = int(full['gen_source'].iat[i] == 1)
    rec['t_total'] = time.time() - t0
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
    ap.add_argument('--models', nargs='+', required=True, help='name=dir')
    ap.add_argument('--baselines', nargs='+', default=['G-nopop-v1'])
    ap.add_argument('--topn-ranker', default='G-nopop')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--time-budget', type=float, default=5.0)
    ap.add_argument('--top-n', type=int, default=200)
    ap.add_argument('--max-cuts', type=int, default=3)
    ap.add_argument('--ppm', type=float, default=15.0)
    ap.add_argument('--abs-tol', type=float, default=0.002)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--denovo', nargs='*', default=None, help='cands.parquet of the de novo decoder (GD models)')
    ap.add_argument('--n-denovo', type=int, default=100, help='de novo structures per molecule (best lp) for GD')
    ap.add_argument('--n-return', type=int, default=25, help='de novo structures per molecule in gated configs')
    ap.add_argument('--gate-lib-cos', type=float, default=0.5)
    ap.add_argument('--gated', nargs='*', default=[],
                    help='NAME=GD:G: GD on pool + edits + n_return de novo rows where lib_cos_max < gate, else G')
    args = ap.parse_args()

    from casmi.ltr import LTRModel
    holdouts = {seed_of(p): Holdout.load(p) for p in args.holdouts}
    groups = {(s, m): d for s, h in holdouts.items() for m, d in h.queries.groupby('molecule_id', sort=False)}
    tasks = list(groups)
    if args.limit:
        tasks = [t for s in holdouts for c in (1, 3, 5, 6) for t in
                 [t for t in tasks if t[0] == s and int(groups[t]['cls'].iat[0]) == c][:args.limit]]
    models, topn, rankers, ranker_key = {}, {}, {}, {}
    for spec in args.models:
        name, _, d = spec.partition('=')
        models[name] = LTRModel.load(d)
        fj = Path(d) / 'frag.json'
        if fj.exists() and json.loads(fj.read_text()).get('topn'):
            topn[name] = int(json.loads(fj.read_text())['topn'])
            if (Path(d) / 'topn_ranker').exists():   # the model's own first stage
                rankers[name] = LTRModel.load(Path(d) / 'topn_ranker')
                ranker_key[name] = str(Path(d) / 'topn_ranker')
            else:
                if args.topn_ranker not in models:
                    raise SystemExit(f'{name}: no topn_ranker/ and --topn-ranker {args.topn_ranker} not loaded before')
                rankers[name], ranker_key[name] = models[args.topn_ranker], args.topn_ranker
    gated = {}
    for spec in args.gated:
        name, _, pair = spec.partition('=')
        gd_name, g_name = pair.split(':')
        if gd_name not in models or g_name not in models:
            raise SystemExit(f'gated {name}: {gd_name} and {g_name} must be models')
        gated[name] = (gd_name, g_name)
    ks = {m.k for m in models.values()}
    if len(ks) != 1:
        raise SystemExit(f'models disagree on k: {ks}')
    G.update(holdouts=holdouts, groups=groups, enc=load_enc_pred(args.enc_pred), models=models, topn=topn,
             rankers=rankers, ranker_key=ranker_key, gated=gated, gate=args.gate_lib_cos, n_return=args.n_return,
             denovo=load_denovo(args.denovo, n_max=args.n_denovo) if args.denovo else None,
             k=ks.pop(), lib=SpectralLibrary.load(args.library, mmap=True),
             idx=CandidateIndex(args.candidates), analogs=AnalogIndex.load(args.analogs, mmap=True),
             w=RankWeights.parse(args.weights), tau=args.tau, budget=args.time_budget, top_n=args.top_n,
             scorer=dict(max_cuts=args.max_cuts, ppm=args.ppm, abs_tol=args.abs_tol, cache_size=5000))
    print(f'{len(tasks)} molecules, models={list(models)} topn={topn} gated={gated}, workers={args.workers}',
          flush=True)
    t0, recs = time.time(), []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_safe, tasks, chunksize=2), 1):
            recs.append(r)
            if i % 300 == 0:
                print(f'  {i}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(recs)
    out = Path('reports')
    df.drop(columns=[c for c in ('error',) if c in df]).to_parquet(out / f'frag_v31_{args.tag}_rows.parquet',
                                                                   index=False)
    if 'error' in df and df['error'].notna().any():
        print(f'ERRORS {df["error"].notna().sum()}:', df.loc[df['error'].notna(), 'error'].head(3).tolist(), flush=True)
        df = df[df['error'].isna()]
    key = [f'{s}:{m}' for s, m in zip(df['seed'], df['molecule_id'])]
    cls_of = dict(zip(key, [CLASS_KEYS_V31[int(c)] for c in df['cls']]))
    cluster = dict(zip(key, [t if isinstance(t, str) else k for t, k in zip(df['truth'], key)]))
    configs = [c[3:] for c in df.columns if c.startswith('rr:')]
    rr = {c: dict(zip(key, df[f'rr:{c}'].astype(float))) for c in configs}
    present = [k for k in ('c1', 'c2p', 'c2q', 'c3') if k in set(cls_of.values())]
    metrics = {'lb_v31': LB_WEIGHTS_V31, 'lb_v3': LB_WEIGHTS_V3}
    report = {'tag': args.tag, 'n': len(df), 'topn': topn, 'results': {}}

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
        for base in args.baselines:
            if base in rr and c != base:
                e[f'vs_{base}'] = {name: class_weighted_bootstrap(rr[base], rr[c], cls_of, wts, n=args.n_boot,
                                                                  clusters=cluster) for name, wts in metrics.items()}
                e[f'vs_{base}']['by_class'] = paired_bootstrap_by_class(rr[base], rr[c], cls_of, n=args.n_boot,
                                                                        clusters=cluster)
        report['results'][c] = e
    for name in metrics:
        print(f'\n### {name}\n| config | ' + ' | '.join(present) + f' | {name} (sd seeds) | '
              + ' | '.join(f'vs {b} [IC95]' for b in args.baselines) + ' |')
        print('|---' * (len(present) + 2 + len(args.baselines)) + '|')
        for c in configs:
            e, m = report['results'][c], report['results'][c]['metrics']
            print(f'| {c} | ' + ' | '.join(f'{m[k]:.4f}' for k in present) + f' | {m[name]:.4f} ({m[name + "_sd"]:.4f})'
                  + ''.join(f' | {fmt(e.get(f"vs_{b}", {}).get(name))}' for b in args.baselines) + ' |', flush=True)
    for c in configs:
        for b in args.baselines:
            if f'vs_{b}' in report['results'][c]:
                bc = report['results'][c][f'vs_{b}']['by_class']
                print(f'{c} vs {b} by class: ' + ', '.join(f'{k} {v["diff"]:+.4f} [{v["lo"]:+.4f}, {v["hi"]:+.4f}]'
                                                         for k, v in sorted(bc.items())), flush=True)
    tcols = [c for c in df.columns if c.startswith('t_')]
    report['runtime'] = {c: {'mean': float(df[c].mean()), 'p95': float(df[c].quantile(0.95))} for c in tcols}
    report['rows_per_molecule'] = float(df['n_rows'].mean())
    print('runtime (s/molecule, one core): ' + ', '.join(
        f'{c} {v["mean"]:.2f} (p95 {v["p95"]:.2f})' for c, v in report['runtime'].items())
        + f'; rows/molecule {report["rows_per_molecule"]:.0f}', flush=True)
    if 'gate' in df:
        report['gate_share'] = {k: float(df.loc[df['cls'] == ci, 'gate'].mean()) for ci, k in CLASS_KEYS_V31.items()
                                if (df['cls'] == ci).any()}
        report['gate_share']['all'] = float(df['gate'].mean())
        print('gate share:', report['gate_share'], flush=True)
    tr = [c for c in df.columns if c.startswith('truth_fs')]
    if tr:
        report['truth_rank'] = {c: {k: float(df.loc[df['cls'] == ci, c].median()) for ci, k in CLASS_KEYS_V31.items()
                                    if (df['cls'] == ci).any()} for c in tr}
        print('median within-list rank of the truth (0 = best):', report['truth_rank'], flush=True)
    (out / f'frag_v31_{args.tag}.json').write_text(json.dumps(report, indent=1, default=float))
    print('wrote', out / f'frag_v31_{args.tag}.json', flush=True)


if __name__ == '__main__':
    main()
