"""Harness v3.1 through the REAL inference entry point (casmi.gen_rank.rank_molecule_gen), with the model exactly as
it is packaged: its fragment stage (frag.json + topn_ranker/), its candidate selection (select.json) and its judge
stage (judge.json). This is the number a zip built from that model dir should reproduce.

  eval_infer_v31.py --holdouts data/artifacts/holdout_v31_s{0,1,2} --enc-pred EP/s{0,1,2}.parquet \
      --model data/artifacts/<model dir> --out runs/$ID/topn

Writes <out>/molecules.parquet (seed, molecule_id, cls, truth, rr_base, seconds) in the layout of
export_topn_v31.py, so scripts/compare_topn.py pairs it with any export. Prints per-class MRR and timing."""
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

import casmi.gen_rank as gen_rank  # noqa: E402
from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import RankWeights  # noqa: E402
from casmi.validation import CLASS_KEYS_V31, Holdout, load_enc_pred, seed_of  # noqa: E402
from eval_frag_v31 import rr_of  # noqa: E402

G = {}


def process(task):
    seed, mid = task
    h = G['holdouts'][seed]
    g = G['groups'][(seed, mid)]
    truth = identity(g['truth_smiles'].iat[0])
    t0 = time.time()
    out = gen_rank.rank_molecule_gen(g, G['lib'], G['idx'], G['model'], G['enc'].get((seed, mid)), tau=G['tau'],
                                     weights=G['w'], analogs=G['analogs'], exclude_rows=h.exclude_rows.get(mid),
                                     exclude_ik14=h.exclude_ik14.get(mid), exclude_ident=h.exclude_ident.get(mid),
                                     exclude_lib_ik=h.exclude_lib_ik.get(mid), time_budget=G['budget'],
                                     top_n=G['top_n'], backup=None)
    return {'seed': seed, 'molecule_id': mid, 'cls': int(g['cls'].iat[0]), 'truth': truth,
            'rr_base': rr_of(out, truth), 'seconds': time.time() - t0, 'n_out': len(out),
            'top25': json.dumps([identity(s) for s in out[:25]])}   # metric identities of the submitted list


def _safe(task):
    try:
        return process(task)
    except Exception as exc:   # noqa: BLE001
        return {'seed': task[0], 'molecule_id': task[1], 'error': repr(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--enc-pred', nargs='+', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--time-budget', type=float, default=5.0)
    ap.add_argument('--top-n', type=int, default=200)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if (out / 'molecules.parquet').exists():
        raise SystemExit(f'{out}/molecules.parquet exists; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    d = Path(args.model)
    model = gen_rank.load_gen_model(d)
    sel = None
    if (d / 'select.json').is_file():
        a, b, c = json.loads((d / 'select.json').read_text())['select'].split(',')
        sel = (int(a), int(b), bool(int(c)))
    gen_rank.SELECT = sel   # exactly what infer.py does from the same file
    holdouts = {seed_of(p): Holdout.load(p) for p in args.holdouts}
    groups = {(s, m): g for s, h in holdouts.items() for m, g in h.queries.groupby('molecule_id', sort=False)}
    G.update(holdouts=holdouts, groups=groups, enc=load_enc_pred(args.enc_pred), model=model,
             lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
             analogs=AnalogIndex.load(args.analogs, mmap=True), w=RankWeights.parse(args.weights), tau=args.tau,
             budget=args.time_budget, top_n=args.top_n)
    print(f'{len(groups)} molecules; model {d} k={model.k} select={sel} frag={bool(model.frag)} judge={model.judge}',
          flush=True)
    t0 = time.time()
    with mp.get_context('fork').Pool(args.workers) as pool:
        recs = list(pool.imap_unordered(_safe, list(groups), chunksize=2))
    df = pd.DataFrame(recs)
    if 'error' in df and df['error'].notna().any():
        print(f'ERRORS {int(df["error"].notna().sum())}:', df['error'].dropna().head(3).tolist(), flush=True)
        df = df[df['error'].isna()].drop(columns=['error'])
    df.to_parquet(out / 'molecules.parquet', index=False)
    by = df.groupby('cls')['rr_base'].mean()
    print(f'wall {time.time() - t0:.0f}s; MRR by class ' + ', '.join(f'{CLASS_KEYS_V31[int(c)]} {v:.4f}' for c, v in by.items()),
          flush=True)
    s = df['seconds']
    print(f'seconds per molecule: mean {s.mean():.1f} median {s.median():.1f} p95 {np.percentile(s, 95):.1f} '
          f'max {s.max():.1f}; total CPU {s.sum():.0f}s for {len(df)} molecules', flush=True)


if __name__ == '__main__':
    main()
