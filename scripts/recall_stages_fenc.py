"""Measurement (a) of the formula-conditioned encoder: is it a better candidate SELECTOR than the plain encoders?

  recall_stages_fenc.py --holdouts data/artifacts/holdout_v31_s{0,1,2} --fenc fenc=$SCRATCH/fenc_pred \
      --enc prod=runs/2247525/enc_pred ens4=data/artifacts/enc_pred_2248046/v31 --ref ens4 --out runs/$ID/recall

Same frames and the same notion of selection as scripts/recall_stages.py and the 0.320 base
(casmi.select.selection_mask: rule 500 ∪ COCONUT ∪ scorer up to 800 rows), so every scorer is compared with the same
number of rows. Scorers:
  NAME (--enc)        cosine with a plain encoder's prediction (one per molecule)
  NAME (--fenc)       cosine with the prediction under the candidate's own formula
  NAME:nf             the same model run formula-free
  NAME+REF            mean of NAME and the --ref plain scorer
  NAME*expl           NAME times (0.5 + 0.5 * explained intensity under the candidate's formula)
Per class and scorer: recall of the selection, of the scorer's own top 500, rank of the truth overall and among the
candidates of its own formula; paired cluster bootstrap (cluster = truth identity) against --ref and the other plain
scorers. The truth is used only to measure. Writes OUT/rows.parquet and OUT/summary.json (new dir)."""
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

from fenc_formulas import _smiles_formula, window_keys  # noqa: E402

G = {}
METRICS = ['recall_sel', 'recall_top500', 'rank_f_lt10', 'top1_f']


def rank_desc(score) -> np.ndarray:
    """0-based rank of every row by descending score (stable)."""
    return np.argsort(np.argsort(-np.asarray(score, float), kind='stable'), kind='stable')


def truth_metrics(score, t: int, same, coco, select) -> dict:
    """Where the truth (row `t` of the rule-ordered frame) lands under `score`: overall rank, rank among the rows of
    its formula (`same`), whether the scorer's own top 500 and the production selection keep it."""
    from casmi.select import selection_mask
    r = rank_desc(score)
    keep = selection_mask(len(r), coco, score, *select)
    same = np.asarray(same, bool)
    return {'rank': int(r[t]), 'rank_f': int((r[same] < r[t]).sum()), 'n_f': int(same.sum()),
            'keep:top500': bool(r[t] < 500), 'keep:sel': bool(keep[t]), 'size:sel': int(keep.sum())}


def process(task):
    from casmi.fencoder_data import formula_key, parse_formula
    from casmi.fencoder_score import fenc_features
    from casmi.ltr import encoder_features
    from casmi.metric import identity
    from casmi.ranker import candidate_frame
    from casmi.validation import CLASS_KEYS_V31
    seed, mid = task
    h, g = G['holdouts'][seed], G['groups'][(seed, mid)]
    truth_smiles = g['truth_smiles'].iat[0]
    truth = identity(truth_smiles)
    first, frame = candidate_frame(g, G['lib'], G['idx'], G['tau'], h.exclude_rows.get(mid), h.exclude_ik14.get(mid),
                                   G['w'], G['analogs'], h.exclude_lib_ik.get(mid))
    rec = {'seed': seed, 'molecule_id': mid, 'cls': CLASS_KEYS_V31[int(g['cls'].iat[0])], 'truth': truth,
           'n_frame': len(frame), 'in_frame': False}
    if truth is None or len(frame) == 0:
        return rec
    fkeys = window_keys(frame)
    tkey = formula_key(parse_formula(_smiles_formula(truth_smiles)))
    same = fkeys == tkey
    cand = np.flatnonzero(same | (frame['in_pool'].to_numpy() == 0))   # identity only where the truth can live
    smiles = frame['smiles'].to_numpy()
    hit = [i for i in cand if identity(smiles[i]) == truth]
    if not hit:
        return rec
    t = hit[0]
    same = fkeys == fkeys[t]
    fp = frame.attrs['fps'][frame['fp_row'].to_numpy()]
    coco = frame['in_coconut'].to_numpy(float)
    scores = {}
    for name, enc in G['enc'].items():
        p = enc.get((seed, mid))
        scores[name] = encoder_features(fp, p)['enc_cos'] if p is not None else np.zeros(len(frame))
    for name, preds in G['fenc'].items():
        pr = preds[seed].of(mid)
        if pr is None:
            scores[name] = scores[f'{name}:nf'] = np.zeros(len(frame))
            continue
        keys, probs, expl = pr
        f = fenc_features(fp, fkeys, keys, probs, expl)
        scores[name] = f['fenc_cos']
        free = keys.get('')
        scores[f'{name}:nf'] = encoder_features(fp, probs[free])['enc_cos'] if free is not None else np.zeros(len(frame))
        scores[f'{name}*expl'] = f['fenc_cos'] * (0.5 + 0.5 * f['fenc_expl'])
        if G['ref'] in scores:
            scores[f'{name}+{G["ref"]}'] = 0.5 * (f['fenc_cos'] + scores[G['ref']])
        rec[f'{name}|truth_expl'], rec[f'{name}|truth_known'] = float(f['fenc_expl'][t]), int(f['fenc_known'][t])
    rec.update(in_frame=True, rule_rank=int(t), truth_coco=bool(coco[t] > 0), n_formulas=int(len(set(fkeys))))
    for name, s in scores.items():
        rec.update({f'{name}|{k}': v for k, v in truth_metrics(s, t, same, coco, G['select']).items()})
    return rec


def _safe(task):
    try:
        return process(task)
    except Exception as exc:   # noqa: BLE001
        import traceback
        return {'seed': task[0], 'molecule_id': task[1], 'error': f'{exc!r}\n{traceback.format_exc()}'}


def summary(rows: pd.DataFrame, scorers, ref=None, n_boot: int = 2000, others=()) -> dict:
    """{class: {scorer: metrics (+ vs_<ref> paired bootstrap of each metric)}}; a truth outside the frame is a miss
    for every scorer."""
    from casmi.validation import paired_bootstrap
    out = {}
    key = [f'{s}:{m}' for s, m in zip(rows['seed'], rows['molecule_id'])]
    cluster = dict(zip(key, [t if isinstance(t, str) else k for t, k in zip(rows['truth'], key)]))
    inf = rows['in_frame'].fillna(False).to_numpy(bool)

    def indicators(d, name):
        ok = inf[d.index]
        col = lambda c: d[f'{name}|{c}'].to_numpy(float)   # noqa: E731
        with np.errstate(invalid='ignore'):
            return {'recall_sel': ok & (col('keep:sel') > 0), 'recall_top500': ok & (col('keep:top500') > 0),
                    'rank_f_lt10': ok & (col('rank_f') < 10), 'top1_f': ok & (col('rank_f') == 0)}

    rows = rows.reset_index(drop=True)
    for cls, d in rows.groupby('cls'):
        ks = [key[i] for i in d.index]
        res, ind = {}, {name: indicators(d, name) for name in scorers}
        for name in scorers:
            ok = inf[d.index]
            r = {'n': len(d), **{m: float(ind[name][m].mean()) for m in METRICS}}
            if ok.any():
                r['rank_median'] = float(np.median(d.loc[ok, f'{name}|rank']))
                r['rank_f_median'] = float(np.median(d.loc[ok, f'{name}|rank_f']))
                r['size_sel_median'] = float(np.median(d.loc[ok, f'{name}|size:sel']))
            for base in [b for b in ([ref] if ref else []) + list(others) if b and b != name and b in ind]:
                r[f'vs_{base}'] = {m: paired_bootstrap(dict(zip(ks, ind[base][m].astype(float))),
                                                       dict(zip(ks, ind[name][m].astype(float))), n=n_boot,
                                                       clusters=cluster) for m in METRICS}
            res[name] = r
        out[cls] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--fenc', nargs='*', default=[], help='name=dir with s<seed>/ prediction sets')
    ap.add_argument('--enc', nargs='*', default=[], help='name=dir with s<seed>.parquet (predict_encoder.py)')
    ap.add_argument('--ref', default=None, help='plain scorer the others are compared with (and mixed with)')
    ap.add_argument('--select', default='500,800,1')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True)   # FileExistsError: never overwrite
    from casmi.analogs import AnalogIndex
    from casmi.candidates import CandidateIndex
    from casmi.fencoder_score import FencPred
    from casmi.library import SpectralLibrary
    from casmi.ranker import RankWeights
    from casmi.validation import Holdout, load_enc_pred, seed_of
    holdouts = {seed_of(p): Holdout.load(p) for p in args.holdouts}
    groups = {(s, m): g for s, h in holdouts.items() for m, g in h.queries.groupby('molecule_id', sort=False)}
    tasks = list(groups)
    if args.limit:
        tasks = [t for s in holdouts for t in [t for t in tasks if t[0] == s][:args.limit]]
    enc = {n: load_enc_pred([f'{d}/s{s}.parquet' for s in holdouts]) for n, d in (x.split('=', 1) for x in args.enc)}
    fenc = {n: {s: FencPred(Path(d) / f's{s}') for s in holdouts} for n, d in (x.split('=', 1) for x in args.fenc)}
    a, b, c = args.select.split(',')
    G.update(holdouts=holdouts, groups=groups, enc=enc, fenc=fenc, ref=args.ref, select=(int(a), int(b), bool(int(c))),
             lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
             analogs=AnalogIndex.load(args.analogs, mmap=True), w=RankWeights.parse(args.weights), tau=args.tau)
    t0 = time.time()
    with mp.get_context('fork').Pool(args.workers) as pool:
        recs = list(pool.imap_unordered(_safe, tasks, chunksize=2))
    rows = pd.DataFrame(recs)
    if 'error' in rows and rows['error'].notna().any():
        print(f'ERRORS {int(rows["error"].notna().sum())}:', rows.loc[rows['error'].notna(), 'error'].head(2).tolist())
        rows = rows[rows['error'].isna()].drop(columns=['error']).reset_index(drop=True)
    rows.to_parquet(out / 'rows.parquet', index=False)
    scorers = sorted({c.split('|')[0] for c in rows.columns if c.endswith('|rank')},
                     key=lambda n: (n not in enc, n))
    rep = summary(rows, scorers, args.ref, args.n_boot, others=[n for n in enc if n != args.ref])
    (out / 'summary.json').write_text(json.dumps(rep, indent=1))
    print(f'{len(rows)} molecules in {time.time() - t0:.0f}s; scorers: {scorers}\n')
    for cls, res in rep.items():
        n = next(iter(res.values()))['n']
        print(f'### {cls} (n = {n})\n| scorer | selection recall (rows) | own top-500 recall | truth rank, median | rank within its '
              f'formula, median | within-formula top-10 | within-formula top-1 | selection recall vs {args.ref} [IC95] | '
              f'within-formula top-10 vs {args.ref} [IC95] |\n' + '|---' * 9 + '|')
        for name, r in res.items():
            v = r.get(f'vs_{args.ref}')
            ci = lambda m: f'{v[m]["diff"]:+.3f} [{v[m]["lo"]:+.3f}, {v[m]["hi"]:+.3f}]' if v else '—'   # noqa: E731
            print(f'| {name} | {r["recall_sel"]:.3f} ({r.get("size_sel_median", 0):.0f}) | {r["recall_top500"]:.3f} | '
                  f'{r.get("rank_median", float("nan")):.0f} | {r.get("rank_f_median", float("nan")):.0f} | '
                  f'{r["rank_f_lt10"]:.3f} | {r["top1_f"]:.3f} | {ci("recall_sel")} | {ci("rank_f_lt10")} |')
        print(flush=True)


if __name__ == '__main__':
    main()
