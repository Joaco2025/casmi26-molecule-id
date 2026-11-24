"""Pool and analog diagnostics per class (E1-E4); writes reports/diagnose_<date>_<tag>.json."""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.diagnostics import analog_oracle, pool_stats, truth_in_coconut  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.validation import CLASS_KEYS, Holdout  # noqa: E402

BINS = [('ge_0.85', 0.85, 2.0), ('0.70_0.85', 0.70, 0.85), ('0.50_0.70', 0.50, 0.70), ('lt_0.50', -1.0, 0.50)]
_S = {}


def _one(item):
    mid, group = item
    h, truth = _S['h'], group['truth_smiles'].iat[0]
    cls = int(group['cls'].iat[0])
    ex = h.exclude_ik14.get(mid)
    out = {'molecule_id': mid, 'cls': cls, **pool_stats(group, _S['idx'], truth, ex)}
    out.update(analog_oracle(group, _S['analogs'], _S['lib'], truth, h.exclude_lib_ik.get(mid)))
    out['in_coconut'] = truth_in_coconut(group, _S['idx'], truth, ex)
    return out


def _quart(x):
    q = np.percentile(x, [25, 50, 75])
    return {'q1': float(q[0]), 'median': float(q[1]), 'q3': float(q[2])}


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for c, key in CLASS_KEYS.items():
        d = df[df['cls'] == c]
        if d.empty:
            continue
        t = d['max_tanimoto'].to_numpy()
        out[key] = {
            'n': int(len(d)), 'n_pool': _quart(d['n_pool']), 'n_same_formula': _quart(d['n_same_formula']),
            'truth_in_pool': float(d['truth_in_pool'].mean()), 'random_mrr': float(d['random_mrr'].mean()),
            'max_tanimoto_hist': {name: int(((t >= lo) & (t < hi)).sum()) for name, lo, hi in BINS}}
        if c == 4:  # E4
            out[key]['frac_in_coconut_in_pool'] = float(d['in_coconut'].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdout', default='data/artifacts/holdout')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--tag', default='full')
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()

    h = Holdout.load(args.holdout)
    _S.update(h=h, idx=CandidateIndex(args.candidates), lib=SpectralLibrary.load(args.library, mmap=True),
              analogs=AnalogIndex.load(args.analogs, mmap=True))
    items = list(h.queries.groupby('molecule_id', sort=True))
    if args.workers > 1:
        with mp.get_context('fork').Pool(args.workers) as pool:
            rows = pool.map(_one, items, chunksize=1)
    else:
        rows = [_one(i) for i in items]
    df = pd.DataFrame(rows)
    report = {'tag': args.tag, 'holdout': args.holdout, 'molecules': int(len(df)), 'classes': summarise(df)}
    out = Path('reports') / f'diagnose_{dt.date.today().isoformat()}_{args.tag}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report['classes'], indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
