"""Write honest variants of the local holdouts: library neighbours (Morgan Tanimoto >= threshold) of every class
2/2b/3 truth are hidden from the library rows and the analog index (see casmi.validation.honest_variant).

  make_honest_holdouts.py --src data/artifacts/holdout_v2_s{0..4} --threshold 0.85
writes data/artifacts/holdout_v2h_s{i} next to each source (never overwrites) and a JSON summary.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.library import SpectralLibrary  # noqa: E402
from casmi.validation import CLASS_KEYS, Holdout, honest_variant  # noqa: E402


def write_honest(src, dst, fp_iks, fps, lib_meta, threshold: float = 0.85) -> dict:
    """Save honest_variant(Holdout.load(src)) to the NEW dir `dst`; returns per-class median structures/rows hidden."""
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(f'{dst} exists; refusing to overwrite')
    h = honest_variant(Holdout.load(src), fp_iks, fps, threshold, lib_meta)
    h.save(dst)
    cls = h.queries.groupby('molecule_id')['cls'].first()
    out = {}
    for c, key in CLASS_KEYS.items():
        mids = [m for m in cls.index[cls == c] if m in h.exclude_lib_ik]
        if mids:
            out[key] = {'n': len(mids),
                        'median_structures': float(np.median([len(h.exclude_lib_ik[m]) for m in mids])),
                        'median_rows': float(np.median([len(h.exclude_rows[m]) for m in mids]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', nargs='+', required=True)
    ap.add_argument('--threshold', type=float, default=0.85)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--fps', default='data/artifacts/analogs_val', help='dir with fps.npy and fps_ik.parquet')
    ap.add_argument('--summary', default='reports/honest_holdouts_summary.json')
    args = ap.parse_args()
    for s in args.src:   # fail before doing any work
        if 'holdout_v2_' not in s:
            sys.exit(f'{s}: name must contain holdout_v2_')
        if Path(s.replace('holdout_v2_', 'holdout_v2h_')).exists():
            sys.exit(f'{s.replace("holdout_v2_", "holdout_v2h_")} exists; refusing to overwrite')
    meta = SpectralLibrary.load(args.library, mmap=True).meta[['row', 'ik']]
    fps = np.load(Path(args.fps) / 'fps.npy', mmap_mode='r')
    fp_iks = pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].to_numpy()
    summary = {}
    for s in args.src:
        dst = s.replace('holdout_v2_', 'holdout_v2h_')
        summary[dst] = write_honest(s, dst, fp_iks, fps, meta, args.threshold)
        print(dst, json.dumps(summary[dst]), flush=True)
    Path(args.summary).parent.mkdir(exist_ok=True)
    Path(args.summary).write_text(json.dumps({'threshold': args.threshold, 'holdouts': summary}, indent=2))


if __name__ == '__main__':
    main()
