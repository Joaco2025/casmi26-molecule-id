"""Build the three-scenario local holdout into data/artifacts/holdout/."""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.metric import std_ik14  # noqa: E402
from casmi.validation import build_holdout  # noqa: E402


def natural_product_identities(meta: pd.DataFrame, candidates: str, workers: int) -> set:
    coco = pd.read_parquet(candidates, columns=['ik14', 'in_coconut'])
    coco = set(coco.loc[coco['in_coconut'], 'ik14'])
    smiles = meta.drop_duplicates('smiles')[['smiles', 'ik']]
    with Pool(workers) as pool:
        std = pool.map(std_ik14, smiles['smiles'].tolist(), chunksize=2000)
    return set(smiles['ik'][[s in coco for s in std]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--train', default='data/train.parquet')
    ap.add_argument('--out', default='data/artifacts/holdout')
    ap.add_argument('--n-per-class', type=int, default=200)
    ap.add_argument('--n-c2b', type=int, default=0, help='class 2b: timsTOF enveda-180-only structures')
    ap.add_argument('--fps', default=None, help='dir with fps.npy (n,32) uint64 and fps_ik.parquet (column ik)')
    ap.add_argument('--c3-neighbour-tanimoto', type=float, default=None,
                    help='hide library structures with Tanimoto >= t to each class-3 truth')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    if args.c3_neighbour_tanimoto is not None and not args.fps:
        ap.error('--c3-neighbour-tanimoto requires --fps')
    t0 = time.time()
    meta = pd.read_parquet(Path(args.library) / 'meta.parquet')
    np_iks = natural_product_identities(meta, args.candidates, args.workers)
    lib_fps = None
    if args.fps:
        lib_fps = (pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].to_numpy(),
                   np.load(Path(args.fps) / 'fps.npy'))
        if len(lib_fps[0]) != len(lib_fps[1]):
            ap.error(f'--fps mismatch: {len(lib_fps[0])} iks vs {len(lib_fps[1])} fingerprints')
    h = build_holdout(meta, args.train, np_iks, args.n_per_class, args.seed, n_c2b=args.n_c2b,
                      lib_fps=lib_fps, c3_neighbour_tanimoto=args.c3_neighbour_tanimoto)
    h.save(args.out)
    q = h.queries
    print(f'np_structures={len(np_iks):,} molecules={q.molecule_id.nunique()} spectra={len(q)} '
          f'per_class={q.groupby("cls").molecule_id.nunique().to_dict()} seconds={time.time() - t0:,.0f}')


if __name__ == '__main__':
    main()
