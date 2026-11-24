"""Paired comparison of two exported top-N runs (scripts/export_topn_v31.py) over the same holdout molecules.

  compare_topn.py --a runs/X/topn --b runs/Y/topn [--name-a base --name-b new]

Per class: mean rr of each, diff (b - a) with the paired cluster bootstrap CI, and how many molecules got better or
worse; the v3.1 and v3.2-style weighted differences (v3.2 without c2pop, which these holdouts do not contain)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap  # noqa: E402
from casmi.validation import CLASS_KEYS_V31, LB_WEIGHTS_V31, paired_bootstrap_by_class  # noqa: E402

W_V32 = {'c1': 0.14, 'c2p': 0.12, 'c2q': 0.06, 'c3': 0.11}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--name-a', default='a')
    ap.add_argument('--name-b', default='b')
    ap.add_argument('--n-boot', type=int, default=2000)
    args = ap.parse_args()
    a = pd.read_parquet(Path(args.a) / 'molecules.parquet')
    b = pd.read_parquet(Path(args.b) / 'molecules.parquet')
    m = a.merge(b[['seed', 'molecule_id', 'rr_base']], on=['seed', 'molecule_id'], suffixes=('_a', '_b'))
    key = [f'{s}:{i}' for s, i in zip(m['seed'], m['molecule_id'])]
    cls_of = dict(zip(key, [CLASS_KEYS_V31[int(c)] for c in m['cls']]))
    cluster = dict(zip(key, [t if isinstance(t, str) else k for t, k in zip(m['truth'], key)]))
    ra, rb = dict(zip(key, m['rr_base_a'].astype(float))), dict(zip(key, m['rr_base_b'].astype(float)))
    bc = paired_bootstrap_by_class(ra, rb, cls_of, n=args.n_boot, clusters=cluster)
    print(f'{len(m)} common molecules; a = {args.name_a} ({args.a}), b = {args.name_b} ({args.b})\n')
    print(f'| class | n | {args.name_a} | {args.name_b} | diff [IC95] | better / worse |')
    print('|---|---|---|---|---|---|')
    for c in sorted(set(cls_of.values())):
        ks = [k for k in key if cls_of[k] == c]
        d = np.array([rb[k] - ra[k] for k in ks])
        v = bc[c]
        print(f'| {c} | {len(ks)} | {np.mean([ra[k] for k in ks]):.4f} | {np.mean([rb[k] for k in ks]):.4f} | '
              f'{v["diff"]:+.4f} [{v["lo"]:+.4f}, {v["hi"]:+.4f}] | {(d > 1e-9).sum()} / {(d < -1e-9).sum()} |')
    if 'lib_cos_max' in m:   # the class-1 molecules that got worse: how good was their best library match?
        w1 = m[(m['cls'] == 1) & (m['rr_base_b'] < m['rr_base_a'] - 1e-9)]
        print('c1 worse (seed, rr a -> b, lib_cos_max): ' + '; '.join(
            f'{r.seed} {r.rr_base_a:.2f}->{r.rr_base_b:.2f} {r.lib_cos_max:.2f}' for r in w1.itertuples()))
        b1 = m[(m['cls'] == 1) & (m['rr_base_b'] > m['rr_base_a'] + 1e-9)]
        print('c1 better: ' + '; '.join(f'{r.seed} {r.rr_base_a:.2f}->{r.rr_base_b:.2f} {r.lib_cos_max:.2f}'
                                        for r in b1.itertuples()))
    for name, w in (('lb_v31', LB_WEIGHTS_V31), ('v3.2 weights without c2pop', W_V32)):
        r = class_weighted_bootstrap(ra, rb, cls_of, w, n=args.n_boot, clusters=cluster)
        print(f'{name}: {r["diff"]:+.4f} [{r["lo"]:+.4f}, {r["hi"]:+.4f}]')


if __name__ == '__main__':
    main()
