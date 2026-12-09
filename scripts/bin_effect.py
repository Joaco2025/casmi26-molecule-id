"""Where does a ranker change help? Paired per-molecule delta (ltr_union_cv.py outputs B vs A) split by the class-2'
bins of the truth (popularity percentile x nearest-library Tanimoto, data/artifacts/holdout_v3_meta/c2p_bins.parquet).

  bin_effect.py --a reports/lessons/c2x_A_base.json --b reports/lessons/c2x_B_all.json \
      --family v31=data/artifacts/holdout_v31_s --family c2x=data/artifacts/holdout_v31x_s --out reports/lessons/x.json

Question it answers (2026-11-26): the extra class-2' training molecules (holdout_v31x, encoder-honest) sit almost all
in the near-library bin; does adding them help only the near-library slice of the original c2' molecules?"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def group_keys(keys, truth: dict, bins: dict, family: str, cls_prefix: str = 'h5_', by: str = 'tani') -> dict:
    """rr key 'fam:seed:mid' -> group label, for the molecules of `family` whose id starts with `cls_prefix` and whose
    truth identity has a bin. by='tani': 'tani<t>' (nearest-library Tanimoto bin); by='pop': 'pop0-3' / 'pop4-7'."""
    out = {}
    for k in keys:
        fam, seed, mid = k.split(':', 2)
        if fam != family or not mid.startswith(cls_prefix):
            continue
        ik = truth.get((fam, int(seed), mid))
        if ik is None or ik not in bins:
            continue
        p, t = bins[ik]
        out[k] = f'tani{t}' if by == 'tani' else ('pop0-3' if p <= 3 else 'pop4-7')
    return out


def main():
    from casmi.metric import identity
    from casmi.validation import paired_bootstrap_by_class, pop_bin
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--family', action='append', required=True, help='name=holdout prefix (seed appended)')
    ap.add_argument('--bins', default='data/artifacts/holdout_v3_meta/c2p_bins.parquet')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    ra, rb = json.loads(Path(args.a).read_text())['rr'], json.loads(Path(args.b).read_text())['rr']
    cb = pd.read_parquet(args.bins)
    bins = {ik: pop_bin(p, t) for ik, p, t in zip(cb['ik'], cb['pop_pct'], cb['near_tani'])}
    res = {'a': args.a, 'b': args.b}
    for spec in args.family:
        fam, prefix = spec.split('=', 1)
        seeds = sorted({int(k.split(':')[1]) for k in rb if k.startswith(fam + ':')})
        truth = {}
        for s in seeds:
            q = pd.read_parquet(Path(prefix + str(s)) / 'queries.parquet', columns=['molecule_id', 'truth_smiles'])
            q = q.drop_duplicates('molecule_id')
            truth.update({(fam, s, m): identity(smi) for m, smi in zip(q['molecule_id'], q['truth_smiles'])})
        for by in ('tani', 'pop'):
            g = group_keys(rb.keys(), truth, bins, fam, by=by)
            r = paired_bootstrap_by_class(ra, rb, g)
            for lab, v in r.items():
                v['a'] = float(pd.Series([ra[k] for k in g if g[k] == lab and k in ra]).mean())
            res[f'{fam}:{by}'] = r
            for lab, v in sorted(r.items()):
                print(f"{fam:4s} {lab:7s} n={v['n']:5d} a={v['a']:.3f} d={v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]")
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
