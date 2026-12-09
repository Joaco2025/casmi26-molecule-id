"""Are there library-only rows (library hit outside the mass pool: in_pool 0, not generated, lib_cos > 0) at all?
(a) In the ranker's training exports: crosstab of in_pool x is_generated x (lib_cos > 0), and the truth rows.
(b) On the visible test, with the inference candidate pool and library (casmi.ranker.candidate_frame, no analogs):
    the truth row's in_pool, pop, in_coconut, lib_cos, lib_matched and the pool size. Read-only.

  lib_only_rows_check.py --topn v2h=runs/2248731/topn v31=runs/2248346/topn \
      --labels runs/diagnose_test_vs_harness/visible_test_labels.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', nargs='+', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--test', default='data/test.parquet')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    a = ap.parse_args()
    for spec in a.topn:
        fam, _, d = spec.partition('=')
        c = pd.read_parquet(Path(d) / 'cands.parquet', columns=['in_pool', 'is_generated', 'lib_cos', 'is_truth'])
        c['lib'] = np.nan_to_num(c['lib_cos'].to_numpy(float)) > 0
        c['in_pool'] = c['in_pool'].fillna(-1)
        print(f'\n{fam}: rows {len(c)}; in_pool x is_generated x lib_cos>0 (all rows / truth rows)')
        print(c.groupby(['in_pool', 'is_generated', 'lib']).size().to_string())
        print(c[c['is_truth']].groupby(['in_pool', 'is_generated', 'lib']).size().to_string())

    from casmi.candidates import CandidateIndex
    from casmi.library import SpectralLibrary
    from casmi.metric import std_ik14
    from casmi.ranker import candidate_frame
    lab = pd.read_parquet(a.labels).drop_duplicates('molecule_id').set_index('molecule_id')['smiles']
    test = pd.read_parquet(a.test)
    lib = SpectralLibrary.load(a.library, mmap=True)
    idx = CandidateIndex(a.candidates)
    rows = []
    for mid, g in test.groupby('molecule_id', sort=False):
        if mid not in lab.index:
            continue
        _, fr = candidate_frame(g, lib, idx)
        t = std_ik14(lab[mid])
        tr = fr[fr['ik14'] == t]
        r = {'mid': mid, 'n_rows': len(fr), 'n_pool': int((fr['in_pool'] == 1).sum()),
             'n_libonly': int(((fr['in_pool'] == 0) & (fr['lib_cos'] > 0)).sum()), 'truth_rows': len(tr)}
        if len(tr):
            e = tr.iloc[0]
            r.update(truth_in_pool=float(e['in_pool']), truth_pop=float(np.nan_to_num(e['pop'])),
                     truth_coconut=float(np.nan_to_num(e['in_coconut'])), truth_cos=float(e['lib_cos']),
                     truth_matched=float(e['lib_matched']), truth_rule_rank=float(e['rule_rank']))
        rows.append(r)
    r = pd.DataFrame(rows)
    print(f'\nvisible test: {len(r)} molecules; truth row present {int((r["truth_rows"] > 0).sum())}')
    if 'truth_in_pool' in r:
        print('truth in_pool counts:', r['truth_in_pool'].value_counts(dropna=False).to_dict())
        print('truth pop > 0:', int((r['truth_pop'] > 0).sum()), ' truth in COCONUT:', int((r['truth_coconut'] > 0).sum()))
        print('truth matched peaks quantiles:', r['truth_matched'].quantile([.05, .25, .5, .75, .95]).to_dict())
        print('truth rule_rank quantiles:', r['truth_rule_rank'].quantile([.05, .25, .5, .75, .95]).to_dict())
    print('library-only rows per molecule (median, share of molecules with any):',
          float(r['n_libonly'].median()), float((r['n_libonly'] > 0).mean()))
    print('pool size quantiles:', r['n_pool'].quantile([.05, .5, .95]).to_dict())


if __name__ == '__main__':
    main()
