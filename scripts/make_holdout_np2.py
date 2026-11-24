"""In-domain class-2 panels from existing holdouts (casmi.validation.np_class2_variant): the enveda-np-examples
molecules (timsTOF natural products) with every library spectrum of their truth hidden.

  make_holdout_np2.py --holdouts data/artifacts/holdout_v31_s{0,1,2} --out-prefix data/artifacts/holdout_v31np_s \
      [--honest-prefix data/artifacts/holdout_v31nph_s --threshold 0.85]

Writes <out-prefix><seed> (and, with --honest-prefix, the variant that also hides library neighbours with Morgan
Tanimoto >= threshold). Refuses to overwrite."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.library import SpectralLibrary  # noqa: E402
from casmi.validation import Holdout, honest_variant, np_class2_variant, seed_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--honest-prefix', default=None)
    ap.add_argument('--threshold', type=float, default=0.85)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--fps', default='data/artifacts/analogs_val')
    args = ap.parse_args()
    outs = [(p, Path(args.out_prefix + str(seed_of(p))),
             Path(args.honest_prefix + str(seed_of(p))) if args.honest_prefix else None) for p in args.holdouts]
    for _, o, oh in outs:
        for x in (o, oh):
            if x is not None and x.exists():
                sys.exit(f'{x} exists; refusing to overwrite')
    meta = SpectralLibrary.load(args.library, mmap=True).meta[['row', 'ik']]
    fp_ik = fps = None
    if args.honest_prefix:
        fp_ik = pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].to_numpy()
        fps = np.load(Path(args.fps) / 'fps.npy')
    for src, o, oh in outs:
        h = np_class2_variant(Holdout.load(src), meta)
        h.save(o)
        n = h.queries['molecule_id'].nunique()
        hid = np.mean([len(v) for v in h.exclude_rows.values()])
        print(f'{o}: {n} molecules, {len(h.queries)} spectra, {hid:.0f} library rows hidden per molecule', flush=True)
        if oh is not None:
            hh = honest_variant(h, fp_ik, fps, args.threshold, meta)
            hh.save(oh)
            print(f'{oh}: {np.mean([len(v) for v in hh.exclude_lib_ik.values()]):.1f} identities hidden per molecule, '
                  f'{np.mean([len(v) for v in hh.exclude_rows.values()]):.0f} rows', flush=True)


if __name__ == '__main__':
    main()
