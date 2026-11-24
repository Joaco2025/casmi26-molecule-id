"""Build the spectral AnalogIndex plus the per-identity fingerprints (fps.npy, fps_ik.parquet)."""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.fingerprints import morgan_packed  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402

CHUNK = 5000


def library_fingerprints(meta: pd.DataFrame, workers: int):
    """One Morgan fingerprint per library identity (`ik`, first SMILES seen): (iks, (n, 32) uint64)."""
    uniq = meta.drop_duplicates('ik')[['ik', 'smiles']].reset_index(drop=True)
    smiles = uniq['smiles'].tolist()
    chunks = [smiles[i:i + CHUNK] for i in range(0, len(smiles), CHUNK)]
    if workers > 1 and len(chunks) > 1:
        with Pool(workers) as pool:
            parts = pool.map(morgan_packed, chunks)
    else:
        parts = [morgan_packed(c) for c in chunks]
    fps = np.concatenate(parts) if parts else np.zeros((0, 32), np.uint64)
    return uniq['ik'].astype(str).to_numpy(), fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--out', default='data/artifacts/analogs_val')
    ap.add_argument('--keep-np-examples', action='store_true',
                    help='index enveda-np-examples rows too (Kaggle index); default excludes them (validation)')
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    t0 = time.time()
    lib = SpectralLibrary.load(args.library, mmap=True)
    exclude = () if args.keep_np_examples else ('enveda-np-examples',)
    index = AnalogIndex.build(lib, exclude_libs=exclude, workers=args.workers)
    out = Path(args.out)
    index.save(out)
    iks, fps = library_fingerprints(lib.meta, args.workers)
    np.save(out / 'fps.npy', fps)
    pd.DataFrame({'ik': iks}).to_parquet(out / 'fps_ik.parquet', index=False)
    print(f'index_vectors={len(index.vec):,} identities={len(iks):,} exclude={list(exclude)} '
          f'seconds={time.time() - t0:,.0f}', flush=True)


if __name__ == '__main__':
    main()
