"""Check of a partition-diagnostic submission (casmi.gen_rank._answered / infer.py ANSWER_MODE) against the
production submission it was cut from. Read-only.

  partition_check.py --diag <diag.csv> --prod <prod.csv> [--complement <other side.csv>] [--labels <visible labels>]
                     [--out <report.json>]

answered = rows whose list is not the placeholder 'C'. Reports: answered / placeholder counts; answered rows whose
list is byte-identical to production (parity); placeholder rows are exactly 'C' and never the truth; with
--complement (a diagnostic of the other side, e.g. the pre-ANSWER_MODE file of the weak-group kernel) the overlap
and union of the two answered sets (complementary partitions: overlap 0, union = all); with --labels (visible test,
molecule_id + smiles) MRR@25 of production, of the diagnostic and of production on the placeholder rows
(diag + rest = prod).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PLACEHOLDER = 'C'


def _rr(field, truth, identity) -> float:
    t = identity(truth)
    ids = [identity(s) for s in str(field).split(';')[:25]]
    return 1.0 / (ids.index(t) + 1) if t is not None and t in ids else 0.0


def check(diag: pd.DataFrame, prod: pd.DataFrame, complement=None, truth=None, identity=None) -> dict:
    if identity is None:
        from casmi.metric import identity
    d = dict(zip(diag['molecule_id'].astype(str), diag['smiles'].astype(str)))
    p = dict(zip(prod['molecule_id'].astype(str), prod['smiles'].astype(str)))
    if set(d) != set(p):
        raise ValueError('diag and prod cover different molecules')
    ans = [m for m in p if d[m] != PLACEHOLDER]
    ph = [m for m in p if d[m] == PLACEHOLDER]
    differs = [m for m in ans if d[m] != p[m]]
    r = {'molecules': len(p), 'answered': len(ans), 'placeholder': len(ph),
         'answered_identical': len(ans) - len(differs), 'answered_differs': len(differs), 'differs_ids': differs[:20],
         'placeholder_only_C': all(d[m] == PLACEHOLDER for m in ph),
         'placeholder_prod_also_C': sum(p[m] == PLACEHOLDER for m in ph)}
    if complement is not None:
        c = dict(zip(complement['molecule_id'].astype(str), complement['smiles'].astype(str)))
        cans = {m for m in c if c[m] != PLACEHOLDER}
        r['complement_answered'] = len(cans)
        r['complement_overlap'] = len(set(ans) & cans)
        r['complement_union'] = len(set(ans) | cans)
    if truth is not None:
        t = {str(k): v for k, v in truth.items()}
        ms = [m for m in p if m in t]
        r['labelled'] = len(ms)
        r['placeholder_hits_truth'] = sum(_rr(d[m], t[m], identity) > 0 for m in ph if m in t)
        n = max(len(ms), 1)
        r['mrr_prod'] = sum(_rr(p[m], t[m], identity) for m in ms) / n
        r['mrr_diag'] = sum(_rr(d[m], t[m], identity) for m in ms) / n
        r['mrr_prod_rest'] = sum(_rr(p[m], t[m], identity) for m in ms if d[m] == PLACEHOLDER) / n
    return r


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    ap = argparse.ArgumentParser()
    ap.add_argument('--diag', required=True)
    ap.add_argument('--prod', required=True)
    ap.add_argument('--complement')
    ap.add_argument('--labels')
    ap.add_argument('--out')
    a = ap.parse_args()
    rd = lambda f: pd.read_csv(f, dtype=str, keep_default_na=False)   # noqa: E731
    truth = None
    if a.labels:
        lab = pd.read_parquet(a.labels)
        col = [c for c in lab.columns if 'smiles' in c.lower()][0]
        truth = lab.drop_duplicates('molecule_id').set_index('molecule_id')[col].to_dict()
    r = check(rd(a.diag), rd(a.prod), rd(a.complement) if a.complement else None, truth)
    r.update(diag=a.diag, prod=a.prod, complement=a.complement, labels=a.labels)
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1) + '\n')


if __name__ == '__main__':
    main()
