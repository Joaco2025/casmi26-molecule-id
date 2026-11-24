"""Diagnostic: how much of the LTR signal could come from a "candidate comes from train" proxy.

Proxy (never a feature by itself, CLAUDE.md): in_pool == 1 and log_nsid == 0 and log_npmid == 0 and in_coconut == 0,
i.e. a pool structure with no PubChem/COCONUT evidence — in practice the structures that enter the pool only via the
competition train set (pop = 0 for the rule). Reports, per variant, the share of candidate rows (all rows and first K)
and of truths per class with the proxy, and the OOF rr of LTR and rule for truths with / without it.

Usage: proxy_train_only.py --data DIR --rr reports/ltr_oof_M2rr_job2247143_rr.json --k 500 --tag T
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.validation import CLASS_KEYS  # noqa: E402

VARIANTS = ('std', 'honest')


def proxy_mask(df: pd.DataFrame) -> np.ndarray:
    return ((df['in_pool'] == 1) & (df['log_nsid'] == 0) & (df['log_npmid'] == 0) & (df['in_coconut'] == 0)).to_numpy()


def summarize(rows: pd.DataFrame, mols: pd.DataFrame, rr: dict, k: int) -> dict:
    """rows: one variant's dataset rows (dataset order); mols: its molecules; rr: {'ltr'|'rule': {'<seed>:<mid>': rr}}."""
    pos = rows.groupby(['seed', 'molecule_id'], sort=False).cumcount().to_numpy()
    px = proxy_mask(rows)
    out = {'rows_all': int(len(rows)), 'rows_proxy': int(px.sum()), 'frac_rows_proxy': float(px.mean()) if len(rows) else 0.0,
           'rows_k': int((pos < k).sum()), 'frac_rows_k_proxy': float(px[pos < k].mean()) if (pos < k).any() else 0.0}
    truth = rows[rows['label'] == 1].drop_duplicates(['seed', 'molecule_id'])
    tpx = dict(zip(zip(truth['seed'], truth['molecule_id']), proxy_mask(truth)))
    by = {}
    for s, m, c in zip(mols['seed'], mols['molecule_id'], mols['cls']):
        cls = CLASS_KEYS[int(c)]
        if cls == 'c3':
            continue
        key, mk = (int(s), m), f'{int(s)}:{m}'
        group = 'absent' if key not in tpx else ('proxy' if tpx[key] else 'other')
        e = by.setdefault(cls, {}).setdefault(group, {'n': 0, 'rr_ltr': [], 'rr_rule': []})
        e['n'] += 1
        for name in ('ltr', 'rule'):
            if mk in rr.get(name, {}):
                e[f'rr_{name}'].append(rr[name][mk])
    for cls, d in by.items():
        for e in d.values():
            for name in ('ltr', 'rule'):
                vals = e.pop(f'rr_{name}')
                e[f'mrr_{name}'] = float(np.mean(vals)) if vals else None
    out['truths'] = by
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--rr', required=True, help='train_ltr rr file with seed-keyed molecules')
    ap.add_argument('--k', type=int, default=500)
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()
    rr = json.loads(Path(args.rr).read_text())
    cols = ['seed', 'molecule_id', 'label', 'in_pool', 'log_nsid', 'log_npmid', 'in_coconut']
    rep = {'data': args.data, 'rr': args.rr, 'k': args.k, 'variants': {}}
    for v in VARIANTS:
        rows = pd.read_parquet(Path(args.data) / f'rows_{v}.parquet', columns=cols)
        mols = pd.read_parquet(Path(args.data) / f'molecules_{v}.parquet')
        res = summarize(rows, mols, {n: rr[n][v] for n in ('ltr', 'rule') if n in rr and v in rr[n]}, args.k)
        rep['variants'][v] = res
        print(f'{v}: rows proxy {res["rows_proxy"]}/{res["rows_all"]} ({res["frac_rows_proxy"]:.3f}); '
              f'first {args.k}: {res["frac_rows_k_proxy"]:.3f}', flush=True)
        for cls, d in sorted(res['truths'].items()):
            for g, e in sorted(d.items()):
                print(f'  {cls} {g:6s} n={e["n"]} mrr ltr={e["mrr_ltr"]} rule={e["mrr_rule"]}', flush=True)
    out = Path('reports') / f'proxy_train_only_{args.tag}.json'
    out.write_text(json.dumps(rep, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
