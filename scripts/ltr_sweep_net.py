"""Transductive test-test network features (casmi.netfeat) for an LTR dataset, one query set per holdout seed.

Each holdout seed simulates a test set: the network links only molecules of the same seed (same queries for std and
honest; the neighbours' top candidates come from each variant's own rule order). Writes, row-aligned with
rows_<variant>.parquet of --data: OUT/net_<variant>.parquet (NET_BASE columns, float32) and OUT/net_stats.json
(per seed: molecules, linked molecules, timings, and label-based diagnostics that are NOT features: pairs of
neighbours sharing the truth identity, and how often a neighbour's top-1 is the query's truth).
With --drop-same-ident, neighbour pairs with the same truth identity are removed (evaluation-only control).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.metric import identity  # noqa: E402
from casmi.netfeat import NET_BASE, query_set_features, spectral_network, top_prefix  # noqa: E402
from casmi.ranker import SHORTLIST  # noqa: E402

VARIANTS = ('std', 'honest')
QCOLS = ['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'ionization_mode']


def dataset_frames(rows: pd.DataFrame, fps: np.ndarray, mols: pd.DataFrame, seed: int):
    """{mid: (first, frame)} for one seed of one variant of the LTR dataset (rows in rule order per molecule;
    frame.attrs['fps'] = the row-aligned fingerprints) and {mid: row positions in `rows`}."""
    pos_all = np.flatnonzero(rows['seed'].to_numpy() == seed)
    sub = rows.iloc[pos_all]
    first = {m: [x for x in f.split(';') if x] if isinstance(f, str) else []
             for m, s, f in zip(mols['molecule_id'], mols['seed'], mols['first']) if s == seed}
    frames, positions = {}, {}
    for mid, idx in sub.groupby('molecule_id', sort=False).indices.items():
        p = pos_all[idx]
        fr = pd.DataFrame({'smiles': rows['smiles'].to_numpy()[p], 'lib_cos': rows['lib_cos'].to_numpy()[p]})
        fr.attrs['fps'] = np.ascontiguousarray(fps[p])
        frames[mid] = (first.get(mid, []), fr)
        positions[mid] = p
    for mid in first:   # molecules without candidate rows still take part as (empty) query molecules
        if mid not in frames:
            fr = pd.DataFrame({'smiles': pd.Series(dtype=object), 'lib_cos': pd.Series(dtype=float)})
            fr.attrs['fps'] = np.zeros((0, 32), np.uint64)
            frames[mid] = (first[mid], fr)
            positions[mid] = np.zeros(0, int)
    return frames, positions


def drop_same_ident(network: dict, truth: dict) -> dict:
    return {m: [(j, s) for j, s in nb if not (truth.get(m) and truth.get(m) == truth.get(j))]
            for m, nb in network.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--holdouts-root', default='data/artifacts')
    ap.add_argument('--threshold', type=float, default=0.6)
    ap.add_argument('--min-matched', type=int, default=4)
    ap.add_argument('--drop-same-ident', action='store_true')
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    stats = {'threshold': args.threshold, 'min_matched': args.min_matched, 'drop_same_ident': args.drop_same_ident,
             'seeds': {}}
    rows = {v: pd.read_parquet(data / f'rows_{v}.parquet', columns=['seed', 'molecule_id', 'smiles', 'lib_cos'])
            for v in VARIANTS}
    fps = {v: np.load(data / f'fps_{v}.npy', mmap_mode='r') for v in VARIANTS}
    mols = {v: pd.read_parquet(data / f'molecules_{v}.parquet') for v in VARIANTS}
    feats = {v: np.zeros((len(rows[v]), len(NET_BASE)), np.float32) for v in VARIANTS}
    for seed in sorted(mols['std']['seed'].unique()):
        q = pd.read_parquet(Path(args.holdouts_root) / f'holdout_v2_s{seed}' / 'queries.parquet', columns=QCOLS)
        t0 = time.time()
        network = spectral_network(q, args.threshold, args.min_matched)
        t_net = time.time() - t0
        ms = mols['std'][mols['std']['seed'] == seed]
        truth = {m: t for m, t in zip(ms['molecule_id'], ms['truth_ident']) if isinstance(t, str)}
        n_same = sum(1 for m, nb in network.items() for j, _ in nb if truth.get(m) and truth.get(m) == truth.get(j))
        if args.drop_same_ident:
            network = drop_same_ident(network, truth)
        st = {'molecules': len(network), 'spectra': len(q), 'linked': sum(1 for nb in network.values() if nb),
              'mean_neighbours': float(np.mean([len(nb) for nb in network.values()])),
              'same_ident_pairs_directed': n_same, 't_network_s': t_net}
        for v in VARIANTS:
            t1 = time.time()
            frames, positions = dataset_frames(rows[v], fps[v], mols[v], seed)
            f = query_set_features(q, frames, network=network)
            for mid, p in positions.items():
                feats[v][p] = f[mid].to_numpy(np.float32)
            st[f't_features_{v}_s'] = time.time() - t1
            # label diagnostics (not features): neighbour top-1 == query truth
            top1 = {m: (top_prefix(fi, fr['smiles'].head(SHORTLIST).tolist(), 1) or [None])[0]
                    for m, (fi, fr) in frames.items()}
            id1 = {m: identity(s) if s else None for m, s in top1.items()}
            hit = [any(id1.get(j) is not None and id1.get(j) == truth.get(m) for j, _ in network[m])
                   for m in network if network[m] and truth.get(m)]
            st[f'neigh_top1_is_truth_{v}'] = int(sum(hit))
        st['per_1000_molecules_s'] = (t_net + st['t_features_honest_s']) / len(network) * 1000
        stats['seeds'][int(seed)] = st
        print(f'seed {seed}: {json.dumps(st)}', flush=True)
    for v in VARIANTS:
        pd.DataFrame(feats[v], columns=NET_BASE).to_parquet(out / f'net_{v}.parquet', index=False)
    (out / 'net_stats.json').write_text(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
