"""v3.2-weighted delta of two scripts/ltr_union_cv.py outputs (their per-molecule cv_none in 'rr'), with the cluster
bootstrap by truth identity (truths read from the exports' molecules.parquet). Read-only.

  v32_pair.py --ref reports/lessons/ceiling_cv_2250563.json --alt reports/lessons/<x>.json \
      --topn v2h=runs/2248731/topn v31=runs/2248346/topn
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.validation import CLASS_KEYS_V31  # noqa: E402

W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--alt', nargs='+', required=True)
    ap.add_argument('--topn', nargs='+', required=True)
    a = ap.parse_args()
    cls_of, cluster = {}, {}
    for spec in a.topn:
        fam, _, d = spec.partition('=')
        m = pd.read_parquet(Path(d) / 'molecules.parquet', columns=['seed', 'molecule_id', 'cls', 'truth'])
        for s, mid, c, t in zip(m['seed'], m['molecule_id'], m['cls'], m['truth']):
            k = f'{fam}:{s}:{mid}'
            cls_of[k] = f'{fam}:{CLASS_KEYS_V31.get(int(c), str(c))}'
            cluster[k] = t if isinstance(t, str) else k
    ref = json.loads(Path(a.ref).read_text())['rr']
    print(f'ref v3.2 = {weighted_score(ref, cls_of, W_V32):.4f}')
    for p in a.alt:
        alt = json.loads(Path(p).read_text())['rr']
        b = class_weighted_bootstrap(ref, alt, cls_of, W_V32, clusters=cluster)
        print(f'{p}: v3.2 {weighted_score(alt, cls_of, W_V32):.4f}  delta {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}]')


if __name__ == '__main__':
    main()
