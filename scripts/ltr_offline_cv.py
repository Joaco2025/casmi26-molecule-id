"""Offline what-if experiments on an export_topn_v31.py output made with --dump-cols <all model features>.
Nothing is re-scored by the pipeline, so one run takes minutes.

  ltr_offline_cv.py --topn runs/<id>/topn --model-features data/artifacts/<model>/features.json \
      --out reports/ltr_offline_<tag>.json [--train-cls 1,3,5] [--folds 5] [--threads 64] [--no-cv]

1. Library prefix. The submission list is [library hits with cosine >= tau] + candidates by ranker score. For a
   molecule without a public spectrum every such hit is a wrong structure. Variants of the list, per class:
   real (prefix always), none (ranker only), ge<t> (prefix entries with lib_cos >= t), agree (prefix only when the
   ranker's own top-1 is in it), after1 (ranker top-1, then the prefix).
2. Grouped CV. LambdaRank re-trained on THESE rows (classes --train-cls) with folds by truth identity, i.e. on the
   harness-v3.1 mix instead of the v2h mix of the packaged model; out-of-fold scores are compared with the base
   scores on the same rows: cv (all rows) and cv_np (a dedicated ranker for the natural-product channel = COCONUT
   members + generated rows, listed first; the other rows keep the base order after them), next to base_np (same
   channel order with the base scores).

Every variant reports per-class MRR and the paired cluster bootstrap (clusters = truth identity) against `real`."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.validation import CLASS_KEYS_V31, paired_bootstrap  # noqa: E402

W32 = {'c1': 0.14, 'c2p': 0.12, 'c2q': 0.06, 'c3': 0.11}   # v3.2 weights without c2 popular (not in this export)


def list_rr(first, idents, scores, truth, k: int = 25, shortlist: int = 60) -> float:
    """rr@k of [first] + candidates by descending score (stable), identity-deduplicated, as ranker.assemble."""
    if truth is None:
        return 0.0
    order = np.argsort(-np.asarray(scores, float), kind='stable')
    seen, pos = set(), 0
    for ident in (list(first) + [idents[i] for i in order])[:shortlist]:
        if ident is None or ident in seen:
            continue
        seen.add(ident)
        pos += 1
        if ident == truth:
            return 1.0 / pos
        if pos == k:
            break
    return 0.0


def prefix_variants(first, idents, scores, lib_cos, truth, thresholds=(0.85, 0.9, 0.95)) -> dict:
    """rr of each prefix policy for one molecule. `lib_cos`: {identity: best library cosine} (unknown -> kept)."""
    out = {'real': list_rr(first, idents, scores, truth), 'none': list_rr([], idents, scores, truth)}
    for t in thresholds:
        out[f'ge{t}'] = list_rr([i for i in first if lib_cos.get(i, 1.0) >= t], idents, scores, truth)
    top = idents[int(np.argmax(np.asarray(scores, float)))] if len(idents) else None
    out['agree'] = list_rr(first if top in set(first) else [], idents, scores, truth)
    out['after1'] = list_rr(([top] if top is not None else []) + list(first), idents, scores, truth)
    return out


def np_first(scores, member) -> np.ndarray:
    """Scores with every member row above every non-member row, each side keeping its own order."""
    s = np.asarray(scores, float)
    return np.where(np.asarray(member, bool), s + (np.nanmax(s) - np.nanmin(s) + 1.0), s) if len(s) else s


def cv_oof(df: pd.DataFrame, features, train_cls, folds: int, seed: int, threads: int, rows=None,
           rounds: int = 250) -> np.ndarray:
    """Out-of-fold LambdaRank scores (NaN where a row is outside `rows`); folds by truth identity."""
    from casmi.ltr import group_kfold, train_lambdarank
    fold = group_kfold(df['truth'].fillna('?').to_numpy(), folds, seed)
    rows = np.ones(len(df), bool) if rows is None else np.asarray(rows, bool)
    oof = np.full(len(df), np.nan)
    for f in range(folds):
        tr = (fold != f) & df['cls'].isin(train_cls).to_numpy() & rows
        te = (fold == f) & rows
        booster = train_lambdarank(df[tr], features, seed=seed, num_threads=threads,
                                   es_key=df.loc[tr, 'truth'].to_numpy(), num_rounds=rounds or None)
        oof[te] = booster.predict(df.loc[te, features].to_numpy(float), num_threads=threads)
        print(f'  fold {f}: {int(tr.sum())} train rows, {booster.num_trees()} trees', flush=True)
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--model-features', required=True)
    ap.add_argument('--train-cls', default='1,3,5')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--no-cv', action='store_true')
    ap.add_argument('--rounds', type=int, default=250, help='fixed boosting rounds per fold (0: early stopping; it '
                    'can stop at 1 tree when the internal validation groups are all class 1)')
    ap.add_argument('--drop', default='', help='comma-separated features left out of the CV rankers (e.g. popularity)')
    ap.add_argument('--dump-oof', default=None, help='parquet for the out-of-fold `cv` score of every row (seed, '
                    'molecule_id, base_rank, cv): an honest base score for later offline fusions')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    if args.dump_oof and (args.no_cv or Path(args.dump_oof).exists()):
        sys.exit('--dump-oof needs the CV and a new file')
    d = Path(args.topn)
    mols = pd.read_parquet(d / 'molecules.parquet')
    cands = pd.read_parquet(d / 'cands.parquet')
    drop = {c for c in args.drop.split(',') if c}
    feats = [f for f in json.loads(Path(args.model_features).read_text())['features']
             if f in cands.columns and f not in drop]
    print(f'{len(mols)} molecules, {len(cands)} rows, {len(feats)} features, dropped {sorted(drop)}', flush=True)
    df = cands.merge(mols[['seed', 'molecule_id', 'cls', 'truth']], on=['seed', 'molecule_id'], how='left')
    df['label'] = df['is_truth'].astype(int)
    df['variant'] = 'x'
    member = (np.nan_to_num(df['in_coconut'].to_numpy(float)) > 0) | (df['is_generated'].to_numpy() > 0)
    df['base_np'] = 0.0
    scores = {'base_np': None}
    if not args.no_cv:
        train_cls = [int(c) for c in args.train_cls.split(',')]
        print('cv (all rows)', flush=True)
        df['cv'] = cv_oof(df, feats, train_cls, args.folds, args.seed, args.threads, rounds=args.rounds)
        if args.dump_oof:
            Path(args.dump_oof).parent.mkdir(parents=True, exist_ok=True)
            df[['seed', 'molecule_id', 'base_rank', 'cv']].to_parquet(args.dump_oof, index=False)
        print('cv_np (natural-product channel)', flush=True)
        df['cv_np_raw'] = cv_oof(df, feats, train_cls, args.folds, args.seed, args.threads, rows=member,
                                 rounds=args.rounds)
    df['_member'] = member
    rr, cls_of, cluster = {}, {}, {}
    for (seed, mid), g in df.groupby(['seed', 'molecule_id'], sort=False):
        key = f'{seed}:{mid}'
        m = g.iloc[0]
        truth = m['truth']
        first = json.loads(mols.loc[(mols['seed'] == seed) & (mols['molecule_id'] == mid), 'first'].iloc[0])
        idents, base = g['ident'].tolist(), g['base_score'].to_numpy(float)
        lc = g.groupby('ident')['lib_cos'].max().to_dict() if 'lib_cos' in g else {}
        v = prefix_variants(first, idents, base, lc, truth)
        mem = g['_member'].to_numpy()
        v['base_np'] = list_rr(first, idents, np_first(base, mem), truth)
        if not args.no_cv:
            cv = np.nan_to_num(g['cv'].to_numpy(float), nan=-1e9)
            v['cv'] = list_rr(first, idents, cv, truth)
            v['cv_none'] = list_rr([], idents, cv, truth)
            raw = g['cv_np_raw'].to_numpy(float)
            lo = np.nanmin(raw) if np.isfinite(raw).any() else 0.0
            rest = (base - base.min()) / (np.ptp(base) + 1e-9)          # non-members: base order, below every member
            v['cv_np'] = list_rr(first, idents, np.where(np.isfinite(raw), raw, lo - 2.0 + rest), truth)
        rr[key], cls_of[key], cluster[key] = v, CLASS_KEYS_V31.get(int(m['cls']), str(m['cls'])), truth or key
    done = {f'{s}:{m}' for s, m in zip(df['seed'], df['molecule_id'])}
    for s, mid, c, t, r in zip(mols['seed'], mols['molecule_id'], mols['cls'], mols['truth'], mols['rr_base']):
        key = f'{s}:{mid}'
        if key not in done:   # molecule without scored rows: every variant keeps the real list
            rr[key] = {}
            cls_of[key], cluster[key] = CLASS_KEYS_V31.get(int(c), str(c)), t or key
            rr[key]['real'] = float(r)
    variants = sorted({v for d_ in rr.values() for v in d_})
    res = {'topn': str(d), 'n': len(rr), 'features': len(feats), 'train_cls': args.train_cls, 'by_class': {}, 'vs_real': {}}
    for c in sorted(set(cls_of.values())):
        keys = [k for k in rr if cls_of[k] == c]
        res['by_class'][c] = {'n': len(keys), **{v: float(np.mean([rr[k].get(v, rr[k]['real']) for k in keys]))
                                                 for v in variants}}
    for v in variants:
        if v == 'real':
            continue
        res['vs_real'][v] = {}
        for c in sorted(set(cls_of.values())):
            keys = [k for k in rr if cls_of[k] == c]
            a = {k: rr[k]['real'] for k in keys}
            b = {k: rr[k].get(v, rr[k]['real']) for k in keys}
            res['vs_real'][v][c] = paired_bootstrap(a, b, clusters=cluster)
        res['vs_real'][v]['w32'] = float(sum(W32.get(c, 0.0) * res['vs_real'][v][c]['diff'] for c in res['vs_real'][v]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    cs = sorted(res['by_class'])
    print('variant      ' + '  '.join(f'{c:>22}' for c in cs) + '   w32')
    print('real         ' + '  '.join(f'{res["by_class"][c]["real"]:>22.4f}' for c in cs))
    for v in variants:
        if v != 'real':
            print(f'{v:<12} ' + '  '.join(
                f'{x["diff"]:+.4f}[{x["lo"]:+.3f},{x["hi"]:+.3f}]'.rjust(22) for x in (res['vs_real'][v][c] for c in cs))
                + f'  {res["vs_real"][v]["w32"]:+.4f}')


if __name__ == '__main__':
    main()
