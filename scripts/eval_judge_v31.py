"""Harness v3.1: does the isomer judge help when it re-scores the top-N of a first-stage ranker?

  eval_judge_v31.py --holdouts data/artifacts/holdout_v31_s{0..4} --enc-pred EP/s{0..4}.parquet \
      --models G=data/artifacts/ltr_gen_v1 --judge J1=runs/X/judge/best --top-n 100 --lams 0.5 1 2 --tag v1

Every molecule is processed as in eval_frag_v31.py (candidate_frame -> analogs -> pool + generated rows, fragment
features, each model's own scores). For each base model B and judge J, the top-N rows of B get the judge score
(mean over the molecule's spectra) and are re-ordered by z(B) + lam * z(J) (z within the top-N); rows below the
top-N keep B's order. Configs: `B`, `B+J@lam`, `B+J@only`. No LTR is retrained here: this is the cheap go/no-go
before the judge becomes an LTR feature. Report: reports/judge_v31_<tag>.json + _rows.parquet (new files only)."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_frag_v31 as E  # noqa: E402
from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.encoder_data import query_tokens  # noqa: E402
from casmi.fingerprints import morgan_packed  # noqa: E402
from casmi.fragscore import FragScorer  # noqa: E402
from casmi.gen_rank import order_from_scores, pool_gen_frame  # noqa: E402
from casmi.judge_data import peak_annotations  # noqa: E402
from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import RankWeights, analog_neighbours, candidate_frame  # noqa: E402
from casmi.validation import (CLASS_KEYS_V31, LB_WEIGHTS_V3, LB_WEIGHTS_V31, Holdout, load_enc_pred,  # noqa: E402
                              paired_bootstrap_by_class, seed_of)

G = E.G
J = {}


def zscore(x):
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def fuse(base_scores, top_idx, judge_scores, lam) -> np.ndarray:
    """Scores over all rows: the top rows get z(base) + lam * z(judge) (lam=None: judge only) lifted above every
    other row, which keep their base scores (and so their base order)."""
    base_scores = np.asarray(base_scores, float)
    out = base_scores.copy()
    zb, zj = zscore(base_scores[top_idx]), zscore(judge_scores)
    f = zj if lam is None else zb + lam * zj
    rest = np.delete(base_scores, top_idx)
    floor = rest.max() if rest.size else base_scores.min()
    out[top_idx] = floor + 1.0 + (f - f.min())
    return out


def judge_scores(name, smiles, g, scorer):
    """Mean judge score over the molecule's usable spectra for each SMILES (NaN-free; zeros when no spectrum)."""
    import torch
    from casmi.judge import load_judge, predict_scores
    if name not in J:
        torch.set_num_threads(1)
        J[name] = load_judge(G['judges'][name])
    model, cfg = J[name]
    tok, _ = query_tokens(g)
    if len(tok['prec']) == 0:
        return np.zeros(len(smiles))
    ann = peak_annotations(scorer, smiles, tok['mz'], tok['mask'],
                           [E_ADDUCT[i] for i in tok['adduct']], [E_MODE[i] for i in tok['mode']])
    fp = np.unpackbits(morgan_packed(smiles).view(np.uint8), axis=-1, bitorder='little')[:, :cfg.n_bits]
    s = predict_scores(model, tok, fp, ann.transpose(1, 0, 2), batch=8)
    return s.mean(0).astype(float)


def _vocab():
    from casmi.encoder_data import ADDUCT_VOCAB, MODE_VOCAB
    return ADDUCT_VOCAB + [None], MODE_VOCAB + [None]


E_ADDUCT, E_MODE = _vocab()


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
    rec = {'seed': seed, 'molecule_id': mid, 'cls': int(g['cls'].iat[0]), 'truth': truth, 'n_rows': len(both),
           'lib_cos_max': float(frame['lib_cos'].max()) if len(frame) else 0.0}
    lists = {}
    if len(both) == 0:
        for b in G['models']:
            lists[b] = list(first)
            for jn in G['judges']:
                for lam in G['lams'] + [None]:
                    lists[f'{b}+{jn}@only' if lam is None else f'{b}+{jn}@{lam:g}'] = list(first)
    else:
        scorer = FragScorer(**G['scorer'])
        fr = scorer.score(both['smiles'].tolist(), g)
        feats_of = dict(zip(both['smiles'], fr.to_numpy(float)))
        cache, jcache = {}, {}
        smiles = both['smiles'].to_numpy()
        hit = np.array([identity(s) == truth for s in smiles]) if truth is not None else np.zeros(len(both), bool)
        for b in G['models']:
            df, sc = E.score_model(b, both, feats_of, cache, rec, g)
            lists[b] = order_from_scores(first, df, sc)
            top = np.argsort(-np.asarray(sc, float), kind='stable')[:G['judge_top']]
            if hit.any():
                rec[f'rank:{b}'] = int(np.flatnonzero(np.argsort(-np.asarray(sc, float), kind='stable')
                                                      == np.flatnonzero(hit)[0])[0])
            for jn in G['judges']:
                t1 = time.time()
                key = (jn, tuple(sorted(top.tolist())))
                if key not in jcache:
                    order = np.array(sorted(top.tolist()))
                    jcache[key] = dict(zip(order.tolist(), judge_scores(jn, smiles[order].tolist(), g, scorer)))
                    rec[f't_judge:{jn}'] = time.time() - t1
                js = np.array([jcache[key][i] for i in top.tolist()])
                if hit.any() and hit[top].any():
                    rec[f'jrank:{b}+{jn}'] = int((js > js[np.flatnonzero(hit[top])[0]]).sum())
                for lam in G['lams'] + [None]:
                    name = f'{b}+{jn}@only' if lam is None else f'{b}+{jn}@{lam:g}'
                    lists[name] = order_from_scores(first, df, fuse(sc, top, js, lam))
    rec.update({f'rr:{n}': E.rr_of(lst, truth) for n, lst in lists.items()})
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
    ap.add_argument('--models', nargs='+', required=True, help='name=dir (LTRModel, as eval_frag_v31.py)')
    ap.add_argument('--judge', nargs='+', required=True, help='name=dir (casmi.judge)')
    ap.add_argument('--judge-top', type=int, default=100)
    ap.add_argument('--lams', nargs='+', type=float, default=[0.5, 1.0, 2.0])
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
    args = ap.parse_args()
    out = Path('reports')
    for f in (out / f'judge_v31_{args.tag}.json', out / f'judge_v31_{args.tag}_rows.parquet'):
        if f.exists():
            raise SystemExit(f'{f} exists; refusing to overwrite (pick another --tag)')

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
            rankers[name] = LTRModel.load(Path(d) / 'topn_ranker')
            ranker_key[name] = str(Path(d) / 'topn_ranker')
    ks = {m.k for m in models.values()}
    if len(ks) != 1:
        raise SystemExit(f'models disagree on k: {ks}')
    judges = dict(s.split('=', 1) for s in args.judge)
    G.update(holdouts=holdouts, groups=groups, enc=load_enc_pred(args.enc_pred), models=models, topn=topn,
             rankers=rankers, ranker_key=ranker_key, judges=judges, judge_top=args.judge_top, lams=list(args.lams),
             k=ks.pop(), lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
             analogs=AnalogIndex.load(args.analogs, mmap=True), w=RankWeights.parse(args.weights), tau=args.tau,
             budget=args.time_budget, top_n=args.top_n, scorer=dict(max_cuts=3, ppm=15.0, abs_tol=0.002,
                                                                     cache_size=5000))
    print(f'{len(tasks)} molecules, models={list(models)} judges={judges} top={args.judge_top} lams={args.lams}',
          flush=True)
    t0, recs = time.time(), []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_safe, tasks, chunksize=2), 1):
            recs.append(r)
            if i % 300 == 0:
                print(f'  {i}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(recs)
    df.drop(columns=[c for c in ('error',) if c in df]).to_parquet(out / f'judge_v31_{args.tag}_rows.parquet',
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
    report = {'tag': args.tag, 'n': len(df), 'args': vars(args), 'results': {}}
    print('\n| config | ' + ' | '.join(present) + ' | lb_v31 | lb_v3 | lb_v31 vs base [IC95] | by class vs base |')
    print('|---' * (len(present) + 5) + '|')
    for c in configs:
        base = c.split('+')[0]
        m = {k: float(np.mean([v for kk, v in rr[c].items() if cls_of[kk] == k])) for k in present}
        m['lb_v31'], m['lb_v3'] = weighted_score(rr[c], cls_of, LB_WEIGHTS_V31), weighted_score(rr[c], cls_of, LB_WEIGHTS_V3)
        e = {'metrics': m}
        txt = bc_txt = '-'
        if base != c:
            b = class_weighted_bootstrap(rr[base], rr[c], cls_of, LB_WEIGHTS_V31, n=args.n_boot, clusters=cluster)
            bc = paired_bootstrap_by_class(rr[base], rr[c], cls_of, n=args.n_boot, clusters=cluster)
            e['vs_base'] = {'lb_v31': b, 'by_class': bc}
            txt = f'{b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}]'
            bc_txt = ', '.join(f'{k} {v["diff"]:+.3f} [{v["lo"]:+.3f}, {v["hi"]:+.3f}]' for k, v in sorted(bc.items()))
        report['results'][c] = e
        print(f'| {c} | ' + ' | '.join(f'{m[k]:.4f}' for k in present)
              + f' | {m["lb_v31"]:.4f} | {m["lb_v3"]:.4f} | {txt} | {bc_txt} |', flush=True)
    for col in [c for c in df.columns if c.startswith(('rank:', 'jrank:', 't_judge:'))]:
        v = df[col].dropna()
        by = {CLASS_KEYS_V31[int(c)]: float(v[df.loc[v.index, 'cls'] == c].median()) for c in sorted(df['cls'].unique())
              if (df.loc[v.index, 'cls'] == c).any()}
        report.setdefault('ranks', {})[col] = {'median': float(v.median()), 'mean': float(v.mean()), 'by_class': by}
        print(f'{col}: median {v.median():.2f} mean {v.mean():.2f} by class {by}', flush=True)
    (out / f'judge_v31_{args.tag}.json').write_text(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    main()
