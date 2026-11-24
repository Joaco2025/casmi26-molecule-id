"""Build the reference spectral library from train.parquet."""
import argparse
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.data import LIBRARY_COLUMNS, iter_spectra  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='data/train.parquet')
    ap.add_argument('--out', default='data/artifacts/library')
    ap.add_argument('--top-n', type=int, default=64)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--batch-rows', type=int, default=50_000)
    args = ap.parse_args()
    t0 = time.time()
    lib = SpectralLibrary.build(iter_spectra(args.train, LIBRARY_COLUMNS, args.batch_rows),
                                top_n=args.top_n, workers=args.workers)
    lib.save(args.out)
    m = lib.meta
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f'rows={len(m):,} structures={m.ik.nunique():,} libs={m.ingest_lib.value_counts().to_dict()} '
          f'seconds={time.time() - t0:,.0f} max_rss_gb={rss:.2f}', flush=True)


if __name__ == '__main__':
    main()
