"""Analog-propagation features from DreaMS embeddings (scripts/dreams_embed.py) for the candidates of an export.

Today's analogs (casmi.analogs) are the library structures with the highest modified cosine to the query (>= 0.5,
>= 4 matched peaks). Here the neighbours are the K library structures with the highest DreaMS cosine instead (same
ionization mode, enveda-np-examples rows left out as in the analog index, the holdout's hidden identities excluded),
and each candidate gets, from its Morgan Tanimoto to them:

  dre_analog        sum_k s_k^2 T(c, n_k) / sum_k s_k^2          (the analog_score formula with s = DreaMS cosine)
  dre_sharp         the same with weights exp((s_k - s_1) / 0.05) (the closest neighbours dominate)
  dre_nb_tani_max   max_k T(c, n_k)
  dre_nb_tani_top1  T(c, n_1)
  dre_sim_top1      s_1   (per molecule: how close the best neighbour is)
  dre_sim_mean      mean_k s_k

  dreams_analog_feats.py --emb runs/dreams_emb_v1 --holdouts v31=data/artifacts/holdout_v31_s0 ... \
      --topn v31=runs/2248346/topn v2h=runs/2248731/topn --out runs/X/dre_side.parquet

Output: one row per (variant, seed, molecule_id, smiles) of the exports. Refuses to overwrite."""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

FEATS = ['dre_analog', 'dre_sharp', 'dre_nb_tani_max', 'dre_nb_tani_top1', 'dre_sim_top1', 'dre_sim_mean']
SHARP_T = 0.05


def merge_top(best_s, best_i, s, idx, m: int):
    """Running top-m per query row: best_s/best_i (nq, <=m) merged with the scores s (nq, n) of the rows `idx` (n,)."""
    if s.shape[1] > m:
        part = np.argpartition(-s, m - 1, axis=1)[:, :m]
        s, i = np.take_along_axis(s, part, 1), idx[part]
    else:
        i = np.broadcast_to(idx, s.shape)
    if best_s is None:
        return s, i
    s, i = np.concatenate([best_s, s], 1), np.concatenate([best_i, i], 1)
    if s.shape[1] > m:
        part = np.argpartition(-s, m - 1, axis=1)[:, :m]
        s, i = np.take_along_axis(s, part, 1), np.take_along_axis(i, part, 1)
    return s, i


def neighbours(rows, sims, row_ik, exclude, k: int):
    """Best similarity per library identity among `rows` (any shape), hidden identities dropped -> (iks, sims) top-k."""
    best = {}
    for r, s in zip(np.asarray(rows).ravel(), np.asarray(sims, float).ravel()):
        ik = row_ik[r]
        if ik in exclude or not np.isfinite(s):
            continue
        if s > best.get(ik, -np.inf):
            best[ik] = s
    top = sorted(best.items(), key=lambda kv: -kv[1])[:k]
    return [ik for ik, _ in top], np.array([s for _, s in top], float)


def analog_feats(t: np.ndarray, sims: np.ndarray) -> dict:
    """t: (n_neigh, n_cand) Tanimoto, neighbours ordered by decreasing similarity `sims` -> the FEATS arrays (n_cand,)."""
    n = t.shape[1]
    if t.shape[0] == 0:
        return {f: np.full(n, np.nan, np.float32) for f in FEATS}
    w2 = sims ** 2
    ws = np.exp((sims - sims[0]) / SHARP_T)
    return {'dre_analog': ((w2[:, None] * t).sum(0) / max(w2.sum(), 1e-12)).astype(np.float32),
            'dre_sharp': ((ws[:, None] * t).sum(0) / ws.sum()).astype(np.float32),
            'dre_nb_tani_max': t.max(0).astype(np.float32), 'dre_nb_tani_top1': t[0].astype(np.float32),
            'dre_sim_top1': np.full(n, sims[0], np.float32), 'dre_sim_mean': np.full(n, sims.mean(), np.float32)}


def load_lib_emb(emb_dir: Path, n_rows: int) -> np.ndarray:
    shards = sorted(((int(p.stem.split('_')[1]), int(p.stem.split('_')[2]), p) for p in emb_dir.glob('lib_*_*.npy')))
    pos = 0
    for a, b, _ in shards:
        if a != pos:
            raise SystemExit(f'library embeddings are not contiguous at row {pos} (next shard starts at {a})')
        pos = b
    if pos != n_rows:
        raise SystemExit(f'library embeddings cover {pos} rows, the library has {n_rows}')
    return np.concatenate([np.load(p) for _, _, p in shards])


def _fps(smiles):
    from casmi.fingerprints import morgan_packed
    return morgan_packed(smiles)


def fingerprints(smiles: list, workers: int) -> np.ndarray:
    chunks = [smiles[i:i + 5000] for i in range(0, len(smiles), 5000)]
    if workers <= 1 or len(chunks) <= 1:
        return np.concatenate([_fps(c) for c in chunks]) if chunks else np.zeros((0, 32), np.uint64)
    with Pool(workers) as pool:
        return np.concatenate(pool.map(_fps, chunks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', required=True)
    ap.add_argument('--holdouts', nargs='+', required=True, help='variant=holdout dir')
    ap.add_argument('--topn', nargs='+', required=True, help='variant=export dir')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--fps', default='data/artifacts/analogs_val')
    ap.add_argument('--exclude-libs', default='enveda-np-examples')
    ap.add_argument('--m', type=int, default=200, help='library rows kept per query spectrum before grouping by identity')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--block', type=int, default=100000)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    from casmi.fingerprints import tanimoto_matrix
    from casmi.library import SpectralLibrary
    from casmi.validation import Holdout, seed_of
    emb_dir = Path(args.emb)
    lib = SpectralLibrary.load(args.library, mmap=True)
    meta = lib.meta
    E = load_lib_emb(emb_dir, len(meta))
    row_ik = meta['ik'].to_numpy()
    lib_mode = meta['mode'].to_numpy()
    usable = ~meta['ingest_lib'].isin([x for x in args.exclude_libs.split(',') if x]).to_numpy()
    fp_ik = pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].to_numpy()
    fp_pos = {ik: i for i, ik in enumerate(fp_ik)}
    lib_fps = np.load(Path(args.fps) / 'fps.npy', mmap_mode='r')
    topn = dict(s.split('=', 1) for s in args.topn)
    cands = {v: pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles']) for v, d in topn.items()}
    parts = []
    for spec in args.holdouts:
        v, hp = spec.split('=', 1)
        seed, h = seed_of(hp), Holdout.load(hp)
        name = Path(hp).name
        ids = pd.read_parquet(emb_dir / f'q_{name}.npy.ids.parquet')
        if ids['spectrum_id'].tolist() != h.queries['spectrum_id'].tolist():
            raise SystemExit(f'{name}: embedding ids do not match the holdout queries')
        Q = np.load(emb_dir / f'q_{name}.npy').astype(np.float32)
        qmode = h.queries['ionization_mode'].to_numpy()
        top_s = np.full((len(Q), args.m), -np.inf, np.float32)
        top_i = np.zeros((len(Q), args.m), np.int64)
        for mode in pd.unique(qmode):
            qi = np.flatnonzero(qmode == mode)
            li = np.flatnonzero(usable & (lib_mode == mode))
            bs = bi = None
            for a in range(0, len(li), args.block):
                blk = li[a:a + args.block]
                bs, bi = merge_top(bs, bi, Q[qi] @ E[blk].astype(np.float32).T, blk, args.m)
            if bs is not None:
                top_s[qi, :bs.shape[1]], top_i[qi, :bs.shape[1]] = bs, bi
        spec_of = h.queries.groupby('molecule_id', sort=False).indices
        c = cands[v][cands[v]['seed'] == seed]
        uniq = c['smiles'].dropna().unique().tolist()
        cfp = dict(zip(uniq, fingerprints(uniq, args.workers)))
        zero = np.zeros(32, np.uint64)
        n_nb, s1 = [], []
        for mid, g in c.groupby('molecule_id', sort=False):
            rows = spec_of.get(mid)
            iks, sims = ([], np.zeros(0)) if rows is None else \
                neighbours(top_i[rows], top_s[rows], row_ik, h.exclude_lib_ik.get(mid, set()), args.k)
            nfp = np.stack([np.asarray(lib_fps[fp_pos[ik]]) if ik in fp_pos else zero for ik in iks]) if iks else \
                np.zeros((0, 32), np.uint64)
            cf = np.stack([cfp.get(s, zero) for s in g['smiles']])
            f = analog_feats(tanimoto_matrix(nfp, cf) if len(nfp) else np.zeros((0, len(cf)), np.float32), sims)
            parts.append(pd.DataFrame({'variant': v, 'seed': seed, 'molecule_id': mid, 'smiles': g['smiles'].to_numpy(), **f}))
            n_nb.append(len(iks))
            s1.append(sims[0] if len(sims) else np.nan)
        print(f'{v} {name}: {len(n_nb)} molecules, {len(c)} rows, neighbours/molecule {np.mean(n_nb):.1f}, '
              f'top-1 DreaMS cosine median {np.nanmedian(s1):.3f}', flush=True)
    side = pd.concat(parts, ignore_index=True).drop_duplicates(['variant', 'seed', 'molecule_id', 'smiles'])
    out.parent.mkdir(parents=True, exist_ok=True)
    side.to_parquet(out, index=False)
    print(f'{len(side)} rows -> {out}', flush=True)


if __name__ == '__main__':
    main()
