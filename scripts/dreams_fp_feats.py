"""Candidate features from the fine-tuned DreaMS fingerprint predictions (scripts/dreams_fp_predict.py): the same
similarities the ranker already has for our own encoder (casmi.ltr.encoder_features), under new names:

  dfp_cos, dfp_tani           predicted bit probabilities vs the candidate's Morgan bits
  dfp_cos_rel, dfp_tani_rel   minus the best value among the molecule's candidates

  dreams_fp_feats.py --pred runs/X/dfp --holdouts v31=data/artifacts/holdout_v31_s0 ... \
      --topn v31=runs/2248346/topn v2h=runs/2248731/topn --out runs/X/dfp_side.parquet

Output: one row per (variant, seed, molecule_id, smiles). Refuses to overwrite."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

FEATS = ['dfp_cos', 'dfp_tani', 'dfp_cos_rel', 'dfp_tani_rel']


def _fps(smiles):
    from casmi.fingerprints import morgan_packed
    return morgan_packed(smiles)


def fingerprints(smiles: list, workers: int) -> np.ndarray:
    chunks = [smiles[i:i + 5000] for i in range(0, len(smiles), 5000)]
    if workers <= 1 or len(chunks) <= 1:
        return np.concatenate([_fps(c) for c in chunks]) if chunks else np.zeros((0, 32), np.uint64)
    from multiprocessing import Pool
    with Pool(workers) as pool:
        return np.concatenate(pool.map(_fps, chunks))


def molecule_feats(cand_fps: np.ndarray, probs) -> dict:
    """FEATS arrays (n_cand,) for one molecule; `probs` None (no prediction) -> NaN."""
    from casmi.ltr import encoder_features
    n = len(cand_fps)
    if probs is None or n == 0:
        return {f: np.full(n, np.nan, np.float32) for f in FEATS}
    f = encoder_features(cand_fps, np.asarray(probs, np.float64))
    return {'dfp_cos': f['enc_cos'].astype(np.float32), 'dfp_tani': f['enc_tani'].astype(np.float32),
            'dfp_cos_rel': (f['enc_cos'] - f['enc_cos'].max()).astype(np.float32),
            'dfp_tani_rel': (f['enc_tani'] - f['enc_tani'].max()).astype(np.float32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--holdouts', nargs='+', required=True, help='variant=holdout dir')
    ap.add_argument('--topn', nargs='+', required=True, help='variant=export dir')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    from casmi.validation import seed_of
    topn = dict(s.split('=', 1) for s in args.topn)
    cands = {v: pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles']) for v, d in topn.items()}
    zero = np.zeros(32, np.uint64)
    parts = []
    for s in args.holdouts:
        v, hp = s.split('=', 1)
        seed, name = seed_of(hp), Path(hp).name
        probs = np.load(Path(args.pred) / f'p_{name}.npy')
        mids = json.loads((Path(args.pred) / f'p_{name}.ids.json').read_text())
        by_mid = {m: probs[i] for i, m in enumerate(mids)}
        c = cands[v][cands[v]['seed'] == seed]
        uniq = c['smiles'].dropna().unique().tolist()
        cfp = dict(zip(uniq, fingerprints(uniq, args.workers)))
        miss = 0
        for mid, g in c.groupby('molecule_id', sort=False):
            p = by_mid.get(mid)
            miss += p is None
            f = molecule_feats(np.stack([cfp.get(x, zero) for x in g['smiles']]), p)
            parts.append(pd.DataFrame({'variant': v, 'seed': seed, 'molecule_id': mid, 'smiles': g['smiles'].to_numpy(), **f}))
        print(f'{v} {name}: {c["molecule_id"].nunique()} molecules ({miss} without prediction), {len(c)} rows', flush=True)
    side = pd.concat(parts, ignore_index=True).drop_duplicates(['variant', 'seed', 'molecule_id', 'smiles'])
    out.parent.mkdir(parents=True, exist_ok=True)
    side.to_parquet(out, index=False)
    print(f'{len(side)} rows -> {out}', flush=True)


if __name__ == '__main__':
    main()
