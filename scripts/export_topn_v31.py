"""Export, for every v3.1 holdout molecule, the top-N candidates of a base LTR with everything an external scorer
(ICEBERG / GLACIER, DreaMS, the judge) and an offline fusion need, so new signals are evaluated without re-running
candidate generation.

  export_topn_v31.py --holdouts data/artifacts/holdout_v31_s{0,1,2} --enc-pred EP/s{0,1,2}.parquet \
      --model Gpop-frag100=data/artifacts/ltr_gen_frag_v2_pop_top100 --n 100 --out runs/$ID/topn

Outputs (new dir):
  cands.parquet    one row per (seed, molecule_id, candidate): smiles, ident (metric identity), base_score, base_rank
                   (0 = best), is_truth, excluded (identity hidden by the holdout), is_generated
  molecules.parquet one row per molecule: cls, truth ident, first (identities of the library-hit prefix), n_first,
                   rr_base (rr of the real inference order), rr_offline (rr rebuilt by `offline_rr`; must match)
  spectra.parquet  the molecule's query spectra (m/z, intensity, precursor, adduct, mode, collision energy, instrument)
`offline_rr` is the single definition of how a re-scored top-N becomes a submission list (prefix + candidates by
score, duplicates and hidden identities dropped); scripts/fuse_eval.py imports it."""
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
from casmi.fragscore import FragScorer  # noqa: E402
from casmi.gen_rank import order_from_scores, pool_gen_frame  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import RankWeights, analog_neighbours, candidate_frame  # noqa: E402
from casmi.validation import Holdout, load_enc_pred, seed_of  # noqa: E402

G = E.G
SPEC_COLS = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode',
             'collision_energy_ev', 'instrument_type']


def offline_rr(first_idents, idents, scores, excluded, truth, k: int = 25, shortlist: int = 60) -> float:
    """rr@k of the submission list exactly as casmi.ranker.assemble builds it in inference: the first `shortlist`
    entries of [library prefix + candidates by descending score (stable)], identity-deduplicated, unparsable
    identities (None) dropped, cut at k. `excluded` is accepted for the callers' convenience but not applied: the
    inference path filters hidden identities before scoring, not here."""
    if truth is None:
        return 0.0
    order = np.argsort(-np.asarray(scores, float), kind='stable')
    seq = (list(first_idents) + [idents[i] for i in order])[:shortlist]
    out, seen = [], set()
    for ident in seq:
        if ident is None or ident in seen:
            continue
        seen.add(ident)
        out.append(ident)
        if len(out) == k:
            break
    for pos, ident in enumerate(out, 1):
        if ident == truth:
            return 1.0 / pos
    return 0.0


def process(task):
    seed, mid = task
    h = G['holdouts'][seed]
    g = G['groups'][(seed, mid)]
    truth = identity(g['truth_smiles'].iat[0])
    probs = G['enc'].get((seed, mid))
    ex = h.exclude_ident.get(mid) or set()
    first, frame = candidate_frame(g, G['lib'], G['idx'], G['tau'], h.exclude_rows.get(mid), h.exclude_ik14.get(mid),
                                   G['w'], G['analogs'], h.exclude_lib_ik.get(mid))
    neigh = analog_neighbours(g, G['analogs'], G['lib'], h.exclude_lib_ik.get(mid))
    k = G['k']
    if G.get('select'):   # wider candidate selection (casmi.select): the model then scores the selected rows
        from casmi.select import select_rows, total_for
        n_rule, n_total, coco = G['select']
        frame, k = select_rows(frame, probs, n_rule, total_for(g, n_total), coco)   # single-mode switch: env
    both = pool_gen_frame(frame, neigh, g, k, probs, ex, G['budget'], G['top_n'])
    mol = {'seed': seed, 'molecule_id': mid, 'cls': int(g['cls'].iat[0]), 'truth': truth,
           'lib_cos_max': float(frame['lib_cos'].max()) if len(frame) else 0.0}
    spec = g[[c for c in SPEC_COLS if c in g.columns]].copy()
    spec.insert(0, 'molecule_id', mid)
    spec.insert(0, 'seed', seed)
    first_id = [identity(s) for s in first]
    if len(both) == 0:
        final = list(first)[:25]
        mol.update(first=json.dumps(first_id), n_first=len(first), rr_base=E.rr_of(final, truth),
                   rr_offline=offline_rr(first_id, [], [], [], truth), n_cands=0)
        return mol, None, spec
    scorer = FragScorer(**G['scorer'])
    feats_of = dict(zip(both['smiles'], scorer.score(both['smiles'].tolist(), g).to_numpy(float)))
    df, sc = E.score_model(G['name'], both, feats_of, {}, {}, g)
    sc = np.asarray(sc, float)
    final = order_from_scores(first, df, sc)
    order = np.lexsort((df['rule_rank'].to_numpy(float), -sc))[:G['n']]   # the tie-break of casmi.ltr.rerank
    smiles = df['smiles'].to_numpy()[order]
    idents = [identity(s) for s in smiles]
    cands = pd.DataFrame({'seed': seed, 'molecule_id': mid, 'smiles': smiles, 'ident': idents,
                          'base_score': sc[order], 'base_rank': np.arange(len(order)),
                          'is_truth': [i == truth and truth is not None for i in idents],
                          'excluded': [i in ex for i in idents],
                          'is_generated': df['is_generated'].to_numpy()[order].astype(int),
                          'in_coconut': np.nan_to_num(df['in_coconut'].to_numpy(float)[order]),
                          'pop': np.nan_to_num(df['pop'].to_numpy(float)[order])})
    for c in G.get('dump', ()):   # optional raw feature columns (channel diagnostics)
        if c in df.columns:
            cands[c] = df[c].to_numpy()[order]
    mol.update(first=json.dumps(first_id), n_first=len(first), rr_base=E.rr_of(final, truth), n_cands=len(cands),
               rr_offline=offline_rr(first_id, idents, -np.arange(len(order), dtype=float),
                                     cands['excluded'].to_numpy(), truth))
    return mol, cands, spec


def _safe(task):
    try:
        t0 = time.time()
        mol, cands, spec = process(task)
        mol['t_proc'] = time.time() - t0   # wall seconds of this molecule in the worker (timing of variants)
        return mol, cands, spec
    except Exception as exc:   # noqa: BLE001
        import traceback
        return {'seed': task[0], 'molecule_id': task[1], 'error': f'{exc!r}\n{traceback.format_exc()}'}, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--enc-pred', nargs='+', required=True)
    ap.add_argument('--model', required=True, help='name=dir (LTRModel; frag top-N models carry topn_ranker/)')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--select', default=None, help='n_rule,n_total,coco (e.g. 500,800,1): casmi.select.select_rows')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--time-budget', type=float, default=5.0)
    ap.add_argument('--top-n', type=int, default=200)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only-single-mode', action='store_true', help='export only the molecules whose query spectra '
                    'are all of one ionization mode (casmi.select.is_single_mode); ltr_union_cv.py --replace splices '
                    'them over a full export')
    ap.add_argument('--dump-cols', default='', help='comma-separated feature columns of the scored rows to add to '
                    'cands.parquet (e.g. enc_cos,analog_score,fs_score,mass_err_ppm,formula) for channel diagnostics')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    from casmi.ltr import LTRModel
    name, _, d = args.model.partition('=')
    model = LTRModel.load(d)
    topn, rankers, ranker_key = {}, {}, {}
    fj = Path(d) / 'frag.json'
    if fj.exists() and json.loads(fj.read_text()).get('topn'):
        topn[name] = int(json.loads(fj.read_text())['topn'])
        rankers[name] = LTRModel.load(Path(d) / 'topn_ranker')
        ranker_key[name] = str(Path(d) / 'topn_ranker')
    holdouts = {seed_of(p): Holdout.load(p) for p in args.holdouts}
    groups = {(s, m): g for s, h in holdouts.items() for m, g in h.queries.groupby('molecule_id', sort=False)}
    tasks = list(groups)
    if args.only_single_mode:
        from casmi.select import is_single_mode
        tasks = [t for t in tasks if is_single_mode(groups[t])]
    if args.limit:
        tasks = [t for s in holdouts for c in (1, 3, 5, 6) for t in
                 [t for t in tasks if t[0] == s and int(groups[t]['cls'].iat[0]) == c][:args.limit]]
    G.update(holdouts=holdouts, groups=groups, enc=load_enc_pred(args.enc_pred), models={name: model}, name=name,
             topn=topn, rankers=rankers, ranker_key=ranker_key, n=args.n, k=model.k,
             lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
             analogs=AnalogIndex.load(args.analogs, mmap=True), w=RankWeights.parse(args.weights), tau=args.tau,
             budget=args.time_budget, top_n=args.top_n,
             select=(lambda s: (int(s[0]), int(s[1]), bool(int(s[2]))))(args.select.split(',')) if args.select else None,
             scorer=dict(max_cuts=3, ppm=15.0, abs_tol=0.002, cache_size=5000),
             dump=[c for c in args.dump_cols.split(',') if c])
    print(f'{len(tasks)} molecules, model={name} ({d}) n={args.n}', flush=True)
    t0, mols, cands, specs = time.time(), [], [], []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, (m, c, s) in enumerate(pool.imap_unordered(_safe, tasks, chunksize=2), 1):
            mols.append(m)
            if c is not None:
                cands.append(c)
            if s is not None:
                specs.append(s)
            if i % 300 == 0:
                print(f'  {i}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    mols = pd.DataFrame(mols)
    if 'error' in mols and mols['error'].notna().any():
        print(f'ERRORS {mols["error"].notna().sum()}:', mols.loc[mols['error'].notna(), 'error'].head(3).tolist())
        mols = mols[mols['error'].isna()].drop(columns=['error'])
    mols.to_parquet(out / 'molecules.parquet', index=False)
    pd.concat(cands, ignore_index=True).to_parquet(out / 'cands.parquet', index=False)
    spec = pd.concat(specs, ignore_index=True)
    for c in ('ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev'):
        if c in spec:
            spec[c] = spec[c].map(lambda a: np.asarray(a, float).ravel().tolist() if a is not None else [])
    spec.to_parquet(out / 'spectra.parquet', index=False)
    bad = int((np.abs(mols['rr_base'] - mols['rr_offline']) > 1e-9).sum())
    print(f'molecules {len(mols)} cands {sum(len(c) for c in cands)} spectra {len(spec)}; offline rr mismatches '
          f'{bad}; mean rr_base by cls {mols.groupby("cls")["rr_base"].mean().round(4).to_dict()}', flush=True)
    from casmi import select as _sel
    (out / 'meta.json').write_text(json.dumps({'args': vars(args), 'single_mode_total': _sel.SINGLE_MODE_TOTAL,
                                               'molecules': len(mols), 'rr_mismatch': bad,
                                               'seconds': time.time() - t0}, indent=1))


if __name__ == '__main__':
    main()
