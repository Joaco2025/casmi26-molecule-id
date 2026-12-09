"""Mean of the fingerprint probabilities of several fine-tuned DreaMS models (scripts/dreams_fp_predict.py outputs):

  dreams_fp_avg.py --pred runs/A/dfp runs/B/dfp --out runs/X/dfp_avg

Every input must hold the same p_<holdout>.npy files with identical p_<holdout>.ids.json. Writes the same layout.
Refuses an existing --out."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def mean_probs(arrays: list) -> np.ndarray:
    """Element-wise mean of equally shaped arrays, accumulated in float64, returned as float16."""
    acc = np.zeros(arrays[0].shape, np.float64)
    for a in arrays:
        if a.shape != acc.shape:
            raise ValueError(f'shape {a.shape} != {acc.shape}')
        acc += a
    return (acc / len(arrays)).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out, preds = Path(args.out), [Path(p) for p in args.pred]
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    names = sorted(p.name for p in preds[0].glob('p_*.npy'))
    if not names:
        sys.exit(f'no p_*.npy in {preds[0]}')
    out.mkdir(parents=True)
    for name in names:
        ids = [(p / name.replace('.npy', '.ids.json')).read_text() for p in preds]
        if any(json.loads(i) != json.loads(ids[0]) for i in ids[1:]):
            sys.exit(f'{name}: molecule ids differ between inputs')
        np.save(out / name, mean_probs([np.load(p / name) for p in preds]))
        (out / name.replace('.npy', '.ids.json')).write_text(ids[0])
        print(f'{name}: mean of {len(preds)}', flush=True)


if __name__ == '__main__':
    main()
