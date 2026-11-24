"""Identities the encoder must never train on: every truth of the local holdouts plus every library structure whose
Morgan Tanimoto to a class 2/2b/3 truth is >= threshold (same neighbour logic as casmi.validation.honest_variant).

  encoder_exclusions.py --holdouts holdout_v2_s{0..4} --fps data/artifacts/analogs_val --threshold 0.85 \
      --out data/artifacts/encoder_excl.json
A holdout name without a directory part is looked up under data/artifacts/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.metric import identity  # noqa: E402
from casmi.validation import Holdout, honest_variant  # noqa: E402


def compute_exclusions(holdouts, fp_iks, fps, threshold: float = 0.85) -> dict:
    truths, neigh = set(), set()
    for path in holdouts:
        h = Holdout.load(path)
        truths |= {i for i in h.queries['truth_smiles'].drop_duplicates().map(identity) if i}
        hv = honest_variant(h, fp_iks, fps, threshold)
        for near in hv.exclude_lib_ik.values():
            neigh |= {str(n) for n in near}
    neigh -= truths
    return {'ik': sorted(truths | neigh), 'threshold': threshold, 'holdouts': [str(p) for p in holdouts],
            'n_truth': len(truths), 'n_neigh': len(neigh)}


def write(res: dict, out) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--fps', default='data/artifacts/analogs_val', help='dir with fps.npy and fps_ik.parquet')
    ap.add_argument('--threshold', type=float, default=0.85)
    ap.add_argument('--out', default='data/artifacts/encoder_excl.json')
    args = ap.parse_args()
    if Path(args.out).exists():
        sys.exit(f'{args.out} exists; refusing to overwrite')
    paths = [p if Path(p).exists() or '/' in p else f'data/artifacts/{p}' for p in args.holdouts]
    fps = np.load(Path(args.fps) / 'fps.npy', mmap_mode='r')
    fp_iks = pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].to_numpy()
    res = compute_exclusions(paths, fp_iks, fps, args.threshold)
    write(res, args.out)
    print(f"{args.out}: {len(res['ik'])} identities ({res['n_truth']} truths, {res['n_neigh']} neighbours)")


if __name__ == '__main__':
    main()
