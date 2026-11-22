"""Paired cluster bootstrap between two OOF runs of train_ltr.py (rr files), per variant and class.

Usage: compare_ltr_oof.py --data DIR --a reports/ltr_oof_A_rr.json --b reports/ltr_oof_B_rr.json
Prints, per variant, mean(b - a) with a 95% CI for c1, c2, c2b and all molecules (clusters: truth identity)."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi.validation import CLASS_KEYS, paired_bootstrap, paired_bootstrap_by_class  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    args = ap.parse_args()
    ra, rb = (json.loads(Path(p).read_text())['ltr'] for p in (args.a, args.b))
    for v in ('std', 'honest'):
        m = pd.read_parquet(Path(args.data) / f'molecules_{v}.parquet')
        key = [f'{s}:{i}' for s, i in zip(m['seed'], m['molecule_id'])]   # as in rr files from rr_layout
        cls = {k: CLASS_KEYS[int(c)] for k, c in zip(key, m['cls'])}
        cl = {k: (t if isinstance(t, str) else k) for k, t in zip(key, m['truth_ident'])}
        by = paired_bootstrap_by_class(ra[v], rb[v], cls, clusters=cl)
        for c, r in by.items():
            print(f'{v} {c} n={r["n"]} diff={r["diff"]:+.4f} CI=({r["lo"]:+.4f}, {r["hi"]:+.4f})')
        r = paired_bootstrap(ra[v], rb[v], clusters=cl)
        print(f'{v} all diff={r["diff"]:+.4f} CI=({r["lo"]:+.4f}, {r["hi"]:+.4f})')


if __name__ == '__main__':
    main()
