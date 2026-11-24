"""Measurement (b) of the formula-conditioned encoder: re-trained rankers on harness v3.1, paired on identical rows.

  eval_fenc_v31.py --holdouts data/artifacts/holdout_v31_s{0,1,2} --enc-pred PROD/s{0,1,2}.parquet \
      --variants base=MODEL@keep fair=MODEL2@plain:ENS4 fencR=MODEL3@fenc:FDIR fencA=MODEL4@plain:ENS4+fenc:FDIR \
      --ref base fair --out runs/$ID/eval

Every variant scores the SAME rows: the selection and the generated candidates of the 0.320 base (production encoder
predictions `--enc-pred`, casmi.select 500/800/COCONUT, casmi.gen_rank.pool_gen_frame), exactly as
scripts/export_topn_v31.py builds them. Only the encoder columns change, per variant spec after '@':
  keep                  the rows as the base sees them (production encoder)
  plain:DIR             enc_cos / enc_tani from DIR/s<seed>.parquet (a plain encoder)
  fenc:DIR              enc_cos / enc_tani = formula-conditioned similarities (models trained with --mode replace)
  plain:DIR+fenc:DIR2   enc_* from the plain encoder plus fenc_cos / fenc_tani / fenc_expl (--mode add)
  keep+fenc:DIR         production enc_* plus the fenc columns
Fragment features and the top-N first stage follow each model's frag.json (scripts/eval_frag_v31.score_model).
Reports rr per molecule (OUT/molecules.parquet) and, per class, the paired cluster bootstrap of every variant against
each --ref, with the v3.1 and v3.2-style weighted differences (OUT/summary.json)."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import eval_frag_v31 as E  # noqa: E402
from fenc_formulas import window_keys  # noqa: E402

G = E.G
W_V32 = {'c1': 0.14, 'c2p': 0.12, 'c2q': 0.06, 'c3': 0.11}   # as scripts/compare_topn.py (no c2pop in these holdouts)


def parse_spec(spec: str) -> dict:
    """'keep' | 'plain:DIR' | 'fenc:DIR' | '<keep|plain:DIR>+fenc:DIR' -> {'plain': DIR|None, 'fenc': DIR|None, 'mode'}."""
    out = {'plain': None, 'fenc': None, 'mode': 'replace'}
    parts = spec.split('+')
    for p in parts:
        kind, _, d = p.partition(':')
        if kind == 'keep' and not d:
            continue
        if kind not in ('plain', 'fenc') or not d:
            raise ValueError(f'bad variant spec {spec!r}')
        out[kind] = d
    if len(parts) > 1:
        if out['fenc'] is None or len(parts) != 2:
            raise ValueError(f'bad variant spec {spec!r}')
        out['mode'] = 'add'
    return out


def variant_frame(both: pd.DataFrame, fps, fkeys, spec: dict, plain_probs, fenc_pred) -> pd.DataFrame:
    """`both` with the encoder columns of one variant and every *_rel recomputed over the scored list."""
    from casmi.fencoder_score import candidate_features
    from casmi.ltr import add_relative
    if spec['plain'] is None and spec['fenc'] is None:
        return both
    f = candidate_features(fps, fkeys, plain=plain_probs, fenc=fenc_pred, mode=spec['mode'])
    if spec['plain'] is not None and 'enc_cos' not in f:
        f.update(enc_cos=np.zeros(len(both)), enc_tani=np.zeros(len(both)))
    df = both.assign(**f)
    return add_relative(df.assign(_grp=0), ['_grp'])


def process(task):
    from casmi.fingerprints import morgan_packed
    from casmi.fragscore import FragScorer
    from casmi.gen_rank import order_from_scores, pool_gen_frame
    from casmi.metric import identity
    from casmi.ranker import analog_neighbours, candidate_frame
    from casmi.select import select_rows
    seed, mid = task
    h, g = G['holdouts'][seed], G['groups'][(seed, mid)]
    truth = identity(g['truth_smiles'].iat[0])
    probs = G['enc'].get((seed, mid))
    ex = h.exclude_ident.get(mid) or set()
    first, frame = candidate_frame(g, G['lib'], G['idx'], G['tau'], h.exclude_rows.get(mid), h.exclude_ik14.get(mid),
                                   G['w'], G['analogs'], h.exclude_lib_ik.get(mid))
    neigh = analog_neighbours(g, G['analogs'], G['lib'], h.exclude_lib_ik.get(mid))
    frame, k = select_rows(frame, probs, *G['select'])
    both = pool_gen_frame(frame, neigh, g, k, probs, ex, G['budget'], G['top_n'])
    rec = {'seed': seed, 'molecule_id': mid, 'cls': int(g['cls'].iat[0]), 'truth': truth, 'n_rows': len(both),
           'lib_cos_max': float(frame['lib_cos'].max()) if len(frame) else 0.0}
    if len(both) == 0:
        rec.update({f'rr:{n}': E.rr_of(list(first)[:25], truth) for n in G['specs']})
        return rec
    fps = morgan_packed(both['smiles'].tolist())
    fkeys = window_keys(both)
    feats_of = dict(zip(both['smiles'], FragScorer(**G['scorer']).score(both['smiles'].tolist(), g).to_numpy(float)))
    cache, alive = {}, []
    for name, spec in G['specs'].items():
        plain = G['plain'][spec['plain']].get((seed, mid)) if spec['plain'] else None
        fenc = G['fenc'][spec['fenc']][seed].of(mid) if spec['fenc'] else None
        vf = variant_frame(both, fps, fkeys, spec, plain, fenc)
        alive.append(vf)   # score_model caches by id(frame): keep every frame alive
        df, sc = E.score_model(name, vf, feats_of, cache, rec, g)
        rec[f'rr:{name}'] = E.rr_of(order_from_scores(first, df, np.asarray(sc, float)), truth)
    return rec


def _safe(task):
    try:
        return process(task)
    except Exception as exc:   # noqa: BLE001
        import traceback
        return {'seed': task[0], 'molecule_id': task[1], 'error': f'{exc!r}\n{traceback.format_exc()}'}


def report(mols: pd.DataFrame, names, refs, n_boot: int = 2000) -> dict:
    """Per variant: mean rr per class; against each ref: paired cluster bootstrap per class and class-weighted."""
    from casmi.lbstats import class_weighted_bootstrap
    from casmi.validation import CLASS_KEYS_V31, LB_WEIGHTS_V31, paired_bootstrap_by_class
    key = [f'{s}:{m}' for s, m in zip(mols['seed'], mols['molecule_id'])]
    cls_of = dict(zip(key, [CLASS_KEYS_V31[int(c)] for c in mols['cls']]))
    cluster = dict(zip(key, [t if isinstance(t, str) else k for t, k in zip(mols['truth'], key)]))
    rr = {n: dict(zip(key, mols[f'rr:{n}'].astype(float))) for n in names}
    out = {}
    for n in names:
        r = {'mrr': {c: float(np.mean([rr[n][k] for k in key if cls_of[k] == c])) for c in sorted(set(cls_of.values()))}}
        for ref in refs:
            if ref == n or ref not in rr:
                continue
            r[f'vs_{ref}'] = {
                'by_class': paired_bootstrap_by_class(rr[ref], rr[n], cls_of, n=n_boot, clusters=cluster),
                'lb_v31': class_weighted_bootstrap(rr[ref], rr[n], cls_of, LB_WEIGHTS_V31, n=n_boot, clusters=cluster),
                'v32_no_c2pop': class_weighted_bootstrap(rr[ref], rr[n], cls_of, W_V32, n=n_boot, clusters=cluster)}
        out[n] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--enc-pred', nargs='+', required=True, help='production encoder predictions (selection, generation)')
    ap.add_argument('--variants', nargs='+', required=True, help='name=model_dir@spec')
    ap.add_argument('--ref', nargs='+', required=True)
    ap.add_argument('--select', default='500,800,1')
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
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True)   # FileExistsError: never overwrite
    from casmi.analogs import AnalogIndex
    from casmi.candidates import CandidateIndex
    from casmi.fencoder_score import FencPred, patch_ltr_features
    from casmi.library import SpectralLibrary
    from casmi.ltr import LTRModel
    from casmi.ranker import RankWeights
    from casmi.validation import Holdout, load_enc_pred, seed_of
    patch_ltr_features()   # so add_relative also builds fenc_*_rel; models without those features ignore them
    holdouts = {seed_of(p): Holdout.load(p) for p in args.holdouts}
    groups = {(s, m): g for s, h in holdouts.items() for m, g in h.queries.groupby('molecule_id', sort=False)}
    tasks = list(groups)
    if args.limit:
        tasks = [t for s in holdouts for c in (1, 3, 5, 6) for t in
                 [t for t in tasks if t[0] == s and int(groups[t]['cls'].iat[0]) == c][:args.limit]]
    specs, models, topn, rankers, ranker_key = {}, {}, {}, {}, {}
    for v in args.variants:
        name, _, rest = v.partition('=')
        d, _, spec = rest.rpartition('@')
        specs[name], models[name] = parse_spec(spec), LTRModel.load(d)
        fj = Path(d) / 'frag.json'
        if fj.exists() and json.loads(fj.read_text()).get('topn'):
            topn[name] = int(json.loads(fj.read_text())['topn'])
            rankers[name] = LTRModel.load(Path(d) / 'topn_ranker')
            ranker_key[name] = str(Path(d) / 'topn_ranker')
    plain = {d: load_enc_pred([f'{d}/s{s}.parquet' for s in holdouts]) for d in {s['plain'] for s in specs.values()} if d}
    fenc = {d: {s: FencPred(Path(d) / f's{s}') for s in holdouts} for d in {s['fenc'] for s in specs.values()} if d}
    a, b, c = args.select.split(',')
    G.update(holdouts=holdouts, groups=groups, enc=load_enc_pred(args.enc_pred), specs=specs, models=models, topn=topn,
             rankers=rankers, ranker_key=ranker_key, plain=plain, fenc=fenc, select=(int(a), int(b), bool(int(c))),
             lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
             analogs=AnalogIndex.load(args.analogs, mmap=True), w=RankWeights.parse(args.weights), tau=args.tau,
             budget=args.time_budget, top_n=args.top_n, scorer=dict(max_cuts=3, ppm=15.0, abs_tol=0.002, cache_size=5000))
    print(f'{len(tasks)} molecules; variants: ' + ', '.join(f'{n} ({models[n].k} rows, {len(models[n].features)} features, '
          f'{specs[n]})' for n in specs), flush=True)
    t0, recs = time.time(), []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_safe, tasks, chunksize=2), 1):
            recs.append(r)
            if i % 300 == 0:
                print(f'  {i}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    mols = pd.DataFrame(recs)
    if 'error' in mols and mols['error'].notna().any():
        print(f'ERRORS {int(mols["error"].notna().sum())}:', mols.loc[mols['error'].notna(), 'error'].head(2).tolist())
        mols = mols[mols['error'].isna()].drop(columns=['error']).reset_index(drop=True)
    mols.to_parquet(out / 'molecules.parquet', index=False)
    names = list(specs)
    rep = report(mols, names, args.ref, args.n_boot)
    (out / 'summary.json').write_text(json.dumps({'args': vars(args), 'report': rep, 'seconds': time.time() - t0}, indent=1))
    classes = sorted(next(iter(rep.values()))['mrr'])
    print(f'\n{len(mols)} molecules in {time.time() - t0:.0f}s\n\n| variant | ' + ' | '.join(classes) + ' |\n' + '|---' * (len(classes) + 1) + '|')
    for n in names:
        print(f'| {n} | ' + ' | '.join(f'{rep[n]["mrr"][c]:.4f}' for c in classes) + ' |')
    ci = lambda x: f'{x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}]'   # noqa: E731
    for ref in args.ref:
        print(f'\nvs {ref}\n| variant | ' + ' | '.join(classes) + ' | lb_v31 | v3.2 weights without c2pop |\n' + '|---' * (len(classes) + 3) + '|')
        for n in names:
            v = rep[n].get(f'vs_{ref}')
            if v:
                print(f'| {n} | ' + ' | '.join(ci(v['by_class'][c]) for c in classes) + f' | {ci(v["lb_v31"])} | {ci(v["v32_no_c2pop"])} |')
    print(flush=True)


if __name__ == '__main__':
    main()
