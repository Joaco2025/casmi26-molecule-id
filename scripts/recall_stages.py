"""Where does the truth get lost before the LTR sees it? Candidate-window recall on harness v3.1.

  recall_stages.py --holdouts data/artifacts/holdout_v31_s{0,1,2} --enc-pred EP/s{0,1,2}.parquet --tag sel

For every molecule: size of the mass-window frame, rank of the truth by the rule order (what the K=500 cut uses) and
by the encoder similarity over the WHOLE frame, COCONUT membership, and whether the truth survives several ways of
choosing the rows the LTR scores (rule top-K, encoder top-K, their unions, COCONUT members). Report per class:
reports/recall_stages_<tag>.json + _rows.parquet. Uses the truth only to measure; nothing here is a feature."""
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
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import RankWeights, candidate_frame  # noqa: E402
from casmi.validation import CLASS_KEYS_V31, Holdout, load_enc_pred, seed_of  # noqa: E402

G = {}
SCHEMES = {
    'rule500': dict(rule=500), 'rule1000': dict(rule=1000), 'rule2000': dict(rule=2000),
    'enc500': dict(enc=500), 'rule250+enc250': dict(rule=250, enc=250), 'rule500+enc500': dict(rule=500, enc=500),
    'rule500+enc200': dict(rule=500, enc=200), 'rule500+coco': dict(rule=500, coco=True),
    'rule500+enc500+coco': dict(rule=500, enc=500, coco=True), 'rule300+enc300+tani300': dict(rule=300, enc=300, tani=300),
}


def process(task):
    from casmi.ltr import encoder_features
    seed, mid = task
    h = G['holdouts'][seed]
    g = G['groups'][(seed, mid)]
    truth = identity(g['truth_smiles'].iat[0])
    probs = G['enc'].get((seed, mid))
    first, frame = candidate_frame(g, G['lib'], G['idx'], G['tau'], h.exclude_rows.get(mid), h.exclude_ik14.get(mid),
                                   G['w'], G['analogs'], h.exclude_lib_ik.get(mid))
    rec = {'seed': seed, 'molecule_id': mid, 'cls': CLASS_KEYS_V31[int(g['cls'].iat[0])], 'n_frame': len(frame),
           'in_first': bool(truth is not None and any(identity(s) == truth for s in first)),
           'n_coco': int(frame['in_coconut'].sum()) if len(frame) else 0}
    if truth is None or len(frame) == 0:
        return rec
    hit = np.array([identity(s) == truth for s in frame['smiles']], bool)   # frame is rule-ordered
    rec['in_frame'] = bool(hit.any())
    if not hit.any():
        return rec
    t = int(np.flatnonzero(hit)[0])
    n = len(frame)
    fps = frame.attrs['fps']
    fp = fps[frame['fp_row'].to_numpy()] if 'fp_row' in frame else fps[:n]
    if probs is not None:
        enc = encoder_features(fp, probs)
        r_enc = np.argsort(np.argsort(-enc['enc_cos'], kind='stable'), kind='stable')
        r_tani = np.argsort(np.argsort(-enc['enc_tani'], kind='stable'), kind='stable')
    else:
        r_enc = r_tani = np.arange(n)
    coco = frame['in_coconut'].to_numpy(float) > 0
    same = (frame['formula'].to_numpy() == frame['formula'].iat[t])
    rec.update(rule_rank=t, enc_rank=int(r_enc[t]), tani_rank=int(r_tani[t]), truth_coco=bool(coco[t]),
               n_same_formula=int(same.sum()), enc_rank_same_formula=int((r_enc[same] < r_enc[t]).sum()),
               coco_rule_rank=int(coco[:t].sum()) if coco[t] else -1)
    idx = np.arange(n)
    for name, s in SCHEMES.items():
        keep = np.zeros(n, bool)
        if 'rule' in s:
            keep |= idx < s['rule']
        if 'enc' in s:
            keep |= r_enc < s['enc']
        if 'tani' in s:
            keep |= r_tani < s['tani']
        if s.get('coco'):
            keep |= coco
        rec[f'keep:{name}'] = bool(keep[t])
        rec[f'size:{name}'] = int(keep.sum())
    return rec


def _safe(task):
    try:
        return process(task)
    except Exception as exc:   # noqa: BLE001
        return {'seed': task[0], 'molecule_id': task[1], 'error': repr(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--enc-pred', nargs='+', required=True)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()
    out = Path('reports') / f'recall_stages_{args.tag}.json'
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    holdouts = {seed_of(p): Holdout.load(p) for p in args.holdouts}
    groups = {(s, m): g for s, h in holdouts.items() for m, g in h.queries.groupby('molecule_id', sort=False)}
    G.update(holdouts=holdouts, groups=groups, enc=load_enc_pred(args.enc_pred),
             lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
             analogs=AnalogIndex.load(args.analogs, mmap=True), w=RankWeights.parse(args.weights), tau=args.tau)
    t0 = time.time()
    with mp.get_context('fork').Pool(args.workers) as pool:
        recs = list(pool.imap_unordered(_safe, list(groups), chunksize=2))
    d = pd.DataFrame(recs)
    d.to_parquet(out.with_name(out.stem + '_rows.parquet'), index=False)
    if 'error' in d:
        print('errors', int(d['error'].notna().sum()), d['error'].dropna().head(2).tolist())
    rep = {}
    print(f'{len(d)} molecules in {time.time() - t0:.0f}s\n')
    print('| class | n | frame median | truth in frame | rule<500 | rule<1000 | rule<2000 | enc<100 | enc<500 | truth in COCONUT '
          '| COCONUT rows median | median rule rank | median enc rank | median enc rank within formula / n same formula |')
    print('|---' * 14 + '|')
    for cls, g in d.groupby('cls'):
        inf = g['in_frame'].fillna(False).astype(bool)
        h = g[inf]
        r = {'n': len(g), 'in_frame': float(inf.mean()),
             **{f'rule<{k}': float((h['rule_rank'] < k).sum() / len(g)) for k in (500, 1000, 2000)},
             **{f'enc<{k}': float((h['enc_rank'] < k).sum() / len(g)) for k in (100, 500)},
             'truth_coco': float(h['truth_coco'].sum() / len(g)),
             'schemes': {n: {'recall': float(h[f'keep:{n}'].sum() / len(g)), 'size': float(h[f'size:{n}'].median())}
                         for n in SCHEMES}}
        rep[cls] = r
        print(f'| {cls} | {len(g)} | {g["n_frame"].median():.0f} | {r["in_frame"]:.3f} | {r["rule<500"]:.3f} | '
              f'{r["rule<1000"]:.3f} | {r["rule<2000"]:.3f} | {r["enc<100"]:.3f} | {r["enc<500"]:.3f} | '
              f'{r["truth_coco"]:.3f} | {g["n_coco"].median():.0f} | {h["rule_rank"].median():.0f} | '
              f'{h["enc_rank"].median():.0f} | {h["enc_rank_same_formula"].median():.0f} / '
              f'{h["n_same_formula"].median():.0f} |', flush=True)
    print('\n| scheme | ' + ' | '.join(f'{c} recall (rows)' for c in rep) + ' |')
    print('|---' * (len(rep) + 1) + '|')
    for n in SCHEMES:
        print(f'| {n} | ' + ' | '.join(f'{rep[c]["schemes"][n]["recall"]:.3f} ({rep[c]["schemes"][n]["size"]:.0f})'
                                       for c in rep) + ' |', flush=True)
    out.write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
