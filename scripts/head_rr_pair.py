"""Paired delta between two head-stage measurements (per-molecule rr parquets of head_stage_oof.py oof --rr-out) made
on DIFFERENT rankers over the same harness molecules, e.g. ens4 + ICEBERG + head against production + ICEBERG + head.

Joins the two tables by (variant, seed, molecule_id), keeps the chosen seeds and writes the report format that
scripts/verify_candidate.py reads (--delta): v32 and by_class.<class>.<key> = {diff, lo, hi} of B - A, cluster
bootstrap by truth identity.

  head_rr_pair.py --a runs/A/head_rr.parquet --b runs/B/head_rr.parquet --col 'rr:ice_only|reorder_r0.020' \
      --seeds 3 4 --key ens4head_vs_head --ref v2026-11-30-gpu-fase3g-ice-head --out reports/lessons/x.json"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap  # noqa: E402

KEYS = ['variant', 'seed', 'molecule_id']
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}


def pair(a: pd.DataFrame, b: pd.DataFrame, col_a: str, col_b: str, seeds=None, key: str = 'b_vs_a',
         n_boot: int = 2000) -> dict:
    """Report of rr(b[col_b]) - rr(a[col_a]) over the molecules present in both tables (and in `seeds`)."""
    m = a[KEYS + ['cname', 'truth', col_a]].rename(columns={col_a: 'ra'}).merge(
        b[KEYS + [col_b]].rename(columns={col_b: 'rb'}), on=KEYS, how='inner', validate='one_to_one')
    if seeds is not None:
        m = m[m['seed'].isin(list(seeds))]
    ids = [f'{v}:{s}:{i}' for v, s, i in m[KEYS].itertuples(index=False)]
    ra, rb = dict(zip(ids, m['ra'].astype(float))), dict(zip(ids, m['rb'].astype(float)))
    cls = dict(zip(ids, m['cname']))
    clu = {i: (t if isinstance(t, str) else i) for i, t in zip(ids, m['truth'])}
    rep = {'n': len(m), 'n_a': len(a), 'n_b': len(b), 'weights_v32': W_V32,
           'v32': class_weighted_bootstrap(ra, rb, cls, W_V32, n=n_boot, clusters=clu), 'by_class': {}}
    for c in sorted(set(cls.values())):
        d = class_weighted_bootstrap(ra, rb, cls, {c: 1.0}, n=n_boot, clusters=clu)
        sub = m[m['cname'] == c]
        rep['by_class'][c] = {key: d, 'n': len(sub), 'a': float(sub['ra'].mean()), 'b': float(sub['rb'].mean())}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='reference head_rr.parquet')
    ap.add_argument('--b', required=True, help='candidate head_rr.parquet')
    ap.add_argument('--col', default='rr:ice_only|reorder_r0.020')
    ap.add_argument('--col-a', default=None, help='column of A when it differs from --col')
    ap.add_argument('--seeds', nargs='*', type=int, default=None)
    ap.add_argument('--key', default='b_vs_a')
    ap.add_argument('--ref', default='', help='assets version the reference stands for')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; refusing to overwrite')
    a, b = pd.read_parquet(args.a), pd.read_parquet(args.b)
    col_a = args.col_a or args.col
    for name, t, c in (('a', a, col_a), ('b', b, args.col)):
        if c not in t.columns:
            raise SystemExit(f'{c} not in --{name}; rr columns: {[x for x in t.columns if x.startswith("rr:")]}')
    rep = pair(a, b, col_a, args.col, args.seeds, args.key, args.n_boot)
    rep = {'source': f'{args.b} [{args.col}] minus {args.a} [{col_a}], seeds {args.seeds or "all"}', 'ref': args.ref,
           **rep}
    v = rep['v32']
    print(f'n={rep["n"]} (a {rep["n_a"]}, b {rep["n_b"]})  v3.2 {v["diff"]:+.4f} [{v["lo"]:+.4f}, {v["hi"]:+.4f}]')
    for c, r in rep['by_class'].items():
        d = r[args.key]
        print(f'| {c} | n {r["n"]} | a {r["a"]:.4f} | b {r["b"]:.4f} | {d["diff"]:+.4f} [{d["lo"]:+.4f}, {d["hi"]:+.4f}] |')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
