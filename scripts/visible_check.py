"""Sanity check of the visible-test labels against a submission: hit@1 / MRR@25 by metric identity and a few rows
printed side by side (truth SMILES vs the first guesses). Read-only.

  visible_check.py --labels runs/diagnose_test_vs_harness/visible_test_labels.parquet --sub <submission.csv>
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.metric import identity  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--sub', required=True)
    ap.add_argument('--show', type=int, default=8)
    a = ap.parse_args()
    lab = pd.read_parquet(a.labels)
    print('labels columns:', list(lab.columns), 'rows:', len(lab), 'molecules:', lab['molecule_id'].nunique())
    print(lab.head(3).to_string())
    sub = pd.read_csv(a.sub, dtype=str, keep_default_na=False)
    smi_col = [c for c in lab.columns if 'smiles' in c.lower()][0]
    truth = lab.drop_duplicates('molecule_id').set_index('molecule_id')[smi_col]
    print('distinct truth smiles per molecule (max):', lab.groupby('molecule_id')[smi_col].nunique().max())
    rr, hit, shown = [], 0, 0
    for mid, field in zip(sub['molecule_id'], sub['smiles']):
        if mid not in truth.index:
            continue
        t = identity(truth[mid])
        ids = [identity(s) for s in field.split(';')[:25]]
        r = 1.0 / (ids.index(t) + 1) if t in ids else 0.0
        rr.append(r)
        hit += int(bool(ids) and ids[0] == t)
        if shown < a.show:
            shown += 1
            print(f'{mid} rr={r:.3f}\n  truth {truth[mid]}\n  top3  {field.split(";")[:3]}')
    print(f'n={len(rr)} MRR@25={sum(rr) / max(len(rr), 1):.4f} hit@1={hit / max(len(rr), 1):.4f}')


if __name__ == '__main__':
    main()
