"""Parity of the ltr_gen inference path with the training-dataset path, molecule by molecule (top-25 identities).

Dataset path: the molecule's pool rows of --data (first K, rule order, enc_* as stored), generated rows from
casmi.gen_rank.generated_rows on those rows (as build_ltr_dataset_gen.py), harness exclude_ident applied to the pool
rows (as train_ltr_gen.py), add_relative, the model's scores, rerank with the stored `first`.
Inference path: casmi.gen_rank.rank_molecule_gen (what kaggle/inference/infer.py calls for ranker 'ltr_gen'), from
the raw queries through candidate_frame. Generation runs WITHOUT time budget on both sides (the budget makes the
output depend on machine speed; parity is about the code path). Exits 1 when any molecule differs.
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
from casmi.gen_rank import (DN_FEATURES, GEN_FEATURES, generated_rows, load_denovo, order_from_scores,  # noqa: E402
                             load_gen_model, rank_molecule_gen, score_order, stage_a, stage_c)
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import RankWeights, analog_neighbours  # noqa: E402
from casmi.validation import Holdout, load_enc_pred, seed_of  # noqa: E402

G = {}


def ids(lst):
    return [identity(s) for s in lst[:25]]


def load_frag_ref(directory, variant, seed):
    """{molecule_id: DataFrame(smiles + FRAG_BASE)} of the training fragment features, or None."""
    if not directory:
        return None
    from casmi.fragscore import FRAG_BASE
    df = pd.read_parquet(Path(directory) / f'frag_{variant}.parquet')
    df = df[df['seed'] == seed]
    return {m: d[['smiles'] + FRAG_BASE].drop_duplicates('smiles').set_index('smiles') for m, d in
            df.groupby('molecule_id', sort=False)}


def frag_check(both, group, mid):
    """Max |difference| between the inference fragment features (all rows of `both`) and the training ones."""
    from casmi.fragscore import FRAG_BASE
    from casmi.gen_rank import frag_scorer
    ref = G['frag_ref'].get(mid)
    if ref is None:
        return None
    sm = [s for s in both['smiles'] if s in ref.index]
    if not sm:
        return None
    got = frag_scorer(G['model'].frag or {}).score(sm, group)[FRAG_BASE].to_numpy(float)
    exp = ref.loc[sm, FRAG_BASE].to_numpy(float)
    both_nan = np.isnan(got) & np.isnan(exp)
    d = np.where(both_nan, 0.0, np.abs(got - exp))
    return float(np.nanmax(np.where(np.isnan(d), np.inf, d)))


def process(mid):
    from casmi.ltr import add_relative
    h, g, r = G['h'], G['groups'][mid], G['rows'][mid]
    probs = G['enc'].get((G['seed'], mid))
    ex = h.exclude_ident.get(mid)
    # dataset path
    neigh = analog_neighbours(g, G['analogs'], G['lib'], h.exclude_lib_ik.get(mid))
    skip = (r['label'].to_numpy() == 1) & r['truth_ident'].isin(ex).to_numpy() if ex else None
    dn = G['denovo'].get((G['seed'], mid)) if G['gd'] is not None else None
    gen = generated_rows(g, r, neigh, probs, G['k'], skip, time_budget=None, top_n=G['top_n'], denovo=dn)
    pool = r[~skip] if skip is not None else r
    pool = pool.assign(is_generated=0, **{c: np.nan for c in GEN_FEATURES[1:] + DN_FEATURES})
    both = pd.concat([pool, gen[[c for c in gen.columns if c in pool.columns]]],
                     ignore_index=True)
    both = add_relative(both.assign(_grp=0), ['_grp'])
    scorer = G['gd'] if dn is not None else G['model']
    a = score_order(G['first'][mid], both, g, scorer)
    frag_diff = frag_check(both, g, mid) if G['frag_ref'] is not None else None
    # inference path
    kw = dict(tau=G['tau'], weights=G['w'], analogs=G['analogs'], exclude_rows=h.exclude_rows.get(mid),
              exclude_ik14=h.exclude_ik14.get(mid), exclude_ident=ex, exclude_lib_ik=h.exclude_lib_ik.get(mid),
              time_budget=None, top_n=G['top_n'])
    if dn is not None:   # infer.py GD stages A (gate always open here) + C
        _, payload = stage_a(g, G['lib'], G['idx'], G['model'], probs, gate_lib_cos=float('inf'), **kw)
        b = stage_c(payload, dn, G['gd'], probs, G['top_n']) if payload is not None else []
    else:
        b = rank_molecule_gen(g, G['lib'], G['idx'], G['model'], probs, **kw)
    ia, ib = ids(a), ids(b)
    return {'molecule_id': mid, 'cls': int(g['cls'].iat[0]), 'same': ia == ib, 'n_gen': len(gen), 'frag_diff': frag_diff,
            'first_diff': next((i for i, (x, y) in enumerate(zip(ia, ib)) if x != y), None if len(ia) == len(ib)
                               else min(len(ia), len(ib)))}


def _safe(mid):
    try:
        return process(mid)
    except Exception as exc:   # noqa: BLE001
        import traceback
        return {'molecule_id': mid, 'error': f'{exc!r} {traceback.format_exc()[-800:]}'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default='data/artifacts/ltr_data_enc_2247113')
    ap.add_argument('--holdout', default='data/artifacts/holdout_v2h_s0')
    ap.add_argument('--variant', default='honest')
    ap.add_argument('--enc-pred', nargs='+', required=True)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--top-n', type=int, default=200)
    ap.add_argument('--limit', type=int, default=0, help='first N molecules per class')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--gd', default=None, help='GD model dir: compare the de novo stages (needs --denovo)')
    ap.add_argument('--denovo', nargs='*', default=None, help='de novo cands parquet(s) of this holdout')
    ap.add_argument('--frag-ref', default=None, help='dir with frag_<variant>.parquet (training fragment features) to compare')
    args = ap.parse_args()

    from casmi.ltr import LTRModel
    model = load_gen_model(args.model)
    seed = seed_of(args.holdout)
    h = Holdout.load(args.holdout)
    rows = pd.read_parquet(Path(args.data) / f'rows_{args.variant}.parquet')
    rows = rows[rows['seed'] == seed]
    rows = rows[rows.groupby('molecule_id', sort=False).cumcount() < model.k]
    mols = pd.read_parquet(Path(args.data) / f'molecules_{args.variant}.parquet')
    mols = mols[mols['seed'] == seed]
    first = {m: [x for x in (f if isinstance(f, str) else '').split(';') if x] for m, f in zip(mols['molecule_id'], mols['first'])}
    groups = {m: d for m, d in h.queries.groupby('molecule_id', sort=False)}
    mids = list(groups)
    if args.limit:
        mids = [m for c in (1, 2, 3, 4) for m in [m for m in mids if int(groups[m]['cls'].iat[0]) == c][:args.limit]]
    G.update(gd=load_gen_model(args.gd) if args.gd else None, denovo=load_denovo(args.denovo), frag_ref=load_frag_ref(args.frag_ref, args.variant, seed_of(args.holdout)),
             h=h, groups=groups, rows={m: d.reset_index(drop=True) for m, d in rows.groupby('molecule_id', sort=False)},
             first=first, model=model, k=model.k, seed=seed, enc=load_enc_pred(args.enc_pred), top_n=args.top_n,
             lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
             analogs=AnalogIndex.load(args.analogs, mmap=True), w=RankWeights.parse(args.weights), tau=args.tau)
    t0 = time.time()
    with mp.get_context('fork').Pool(args.workers) as pool:
        recs = list(pool.imap_unordered(_safe, mids, chunksize=2))
    df = pd.DataFrame(recs)
    err = df['error'].notna() if 'error' in df else pd.Series(False, index=df.index)
    ok = df[~err]
    res = {'tag': args.tag, 'model': args.model, 'holdout': args.holdout, 'n': len(df), 'errors': int(err.sum()),
           'n_diff': int((~ok['same']).sum()), 'frag_checked': int(ok['frag_diff'].notna().sum()),
           'frag_max_abs_diff': float(ok['frag_diff'].max()) if ok['frag_diff'].notna().any() else None, 'by_class': {int(c): {'n': len(d), 'n_diff': int((~d['same']).sum())}
                                                            for c, d in ok.groupby('cls')},
           'first_diffs': ok.loc[~ok['same'], ['molecule_id', 'first_diff']].head(20).to_dict('records'),
           'seconds': time.time() - t0}
    if err.any():
        res['error_examples'] = df.loc[err, 'error'].head(3).tolist()
    Path('reports').mkdir(exist_ok=True)
    Path(f'reports/gen_parity_{args.tag}.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str), flush=True)
    bad_frag = res['frag_max_abs_diff'] is not None and res['frag_max_abs_diff'] > 1e-5   # training parquet: float32
    sys.exit(1 if res['n_diff'] or res['errors'] or bad_frag else 0)


if __name__ == '__main__':
    main()
