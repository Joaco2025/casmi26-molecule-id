"""Pairwise cluster-bootstrap between configs of an eval_gen_v3 rows parquet (rr:<config> columns), for lb_v3 and
lb_v31 and per class. Usage: c3_pairwise.py ROWS.parquet --pairs A:B [A:B ...] --out JSON (diff = B - A)."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap  # noqa: E402
from casmi.metric import identity  # noqa: E402,F401
from casmi.validation import CLASS_KEYS_V31, LB_WEIGHTS_V3, LB_WEIGHTS_V31, paired_bootstrap_by_class  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rows')
    ap.add_argument('--pairs', nargs='+', required=True)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    df = pd.read_parquet(a.rows)
    key = [f'{s}:{m}' for s, m in zip(df['seed'], df['molecule_id'])]
    cls_of = dict(zip(key, [CLASS_KEYS_V31[int(c)] for c in df['cls']]))
    cluster = dict(zip(key, [t if isinstance(t, str) else k for t, k in zip(df['truth'], key)]))
    out = {}
    for p in a.pairs:
        x, y = p.split(':')
        ra, rb = dict(zip(key, df[f'rr:{x}'])), dict(zip(key, df[f'rr:{y}']))
        res = {m: class_weighted_bootstrap(ra, rb, cls_of, w, n=a.n_boot, clusters=cluster)
               for m, w in (('lb_v3', LB_WEIGHTS_V3), ('lb_v31', LB_WEIGHTS_V31))}
        res['by_class'] = paired_bootstrap_by_class(ra, rb, cls_of, n=a.n_boot, clusters=cluster)
        out[f'{y} - {x}'] = res
        print(f'{y} - {x}: ' + ', '.join(f'{m} {r["diff"]:+.4f} [{r["lo"]:+.4f}, {r["hi"]:+.4f}]'
                                          for m, r in res.items() if m != 'by_class') + ' | ' +
              ', '.join(f'{c} {r["diff"]:+.4f} [{r["lo"]:+.4f}, {r["hi"]:+.4f}]' for c, r in sorted(res['by_class'].items())),
              flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
