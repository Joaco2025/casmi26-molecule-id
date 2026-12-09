"""Overlay stage dataset (casmi.overlay_stage) from an ingested external library parquet (scripts/ingest_msp.py).

  build_overlay_dataset.py --ext runs/2250765/extlib/multiplex.parquet --out runs/$ID/overlay_ds \
      [--smoke-sub runs/2250670/kernel_output/submission.csv --test data/test.parquet --library data/artifacts/library]

Writes <out>/library (SpectralLibrary), overlay.json (stage config), overlay_stage.py (standalone copy for the kernel).
With --smoke-sub it also runs the stage over that submission and reports what it would change. Never overwrites."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.data import LIBRARY_COLUMNS  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.overlay_stage import DEFAULT_CFG, apply_overlay  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ext', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tau', type=float, default=DEFAULT_CFG['tau'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--smoke-sub')
    ap.add_argument('--test', default='data/test.parquet')
    ap.add_argument('--library', default='data/artifacts/library')
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    t0 = time.time()
    ext = SpectralLibrary.build([pd.read_parquet(args.ext, columns=LIBRARY_COLUMNS)], top_n=64, workers=args.workers)
    ext.save(out / 'library')
    cfg = {**DEFAULT_CFG, 'tau': args.tau, 'source': str(args.ext)}
    (out / 'overlay.json').write_text(json.dumps(cfg, indent=1))
    shutil.copy(Path(__file__).resolve().parents[1] / 'src' / 'casmi' / 'overlay_stage.py', out / 'overlay_stage.py')
    print(f'library rows={len(ext.meta):,} identities={ext.meta.ik.nunique():,} ({time.time() - t0:.0f}s)', flush=True)
    if args.smoke_sub:
        sub = pd.read_csv(args.smoke_sub, dtype=str, keep_default_na=False)
        test = pd.read_parquet(args.test)
        own = SpectralLibrary.load(args.library, mmap=True)
        new, stats = apply_overlay(sub, test, SpectralLibrary.load(out / 'library', mmap=True), own, cfg)
        print(f'smoke on {args.smoke_sub}: {stats}', flush=True)
        new.to_csv(out.parent / 'smoke_overlay_submission.csv', index=False)


if __name__ == '__main__':
    main()
