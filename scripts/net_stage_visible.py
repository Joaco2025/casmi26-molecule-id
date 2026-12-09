"""Visible-test check and timing of the network post-process (casmi.net_stage) on a shipped submission.

1. Applies the stage (every arm of net_stage_oof.ARMS) to `--sub` (e.g. the head-stage kernel output, 400 visible
   molecules) with the visible test spectra and our train library as anchors; reports MRR@25 / hit@1 by metric
   identity before and after (labels: runs/diagnose_test_vs_harness/visible_test_labels.parquet), lists changed,
   leader changes, edges, anchors and the time of every part of the stage. Writes each arm's submission.
2. Scale: the test-test graph (the quadratic part) and the anchor search on the union of `--scale-queries` (holdout
   query sets, molecule ids prefixed by the set) at growing sizes, to extrapolate to the hidden test.

  net_stage_visible.py --sub runs/2251228/kernel_output/submission.csv --test data/test.parquet \
      --labels runs/diagnose_test_vs_harness/visible_test_labels.parquet --library data/artifacts/library \
      --scale-queries data/artifacts/holdout_v31_s0/queries.parquet ... --out runs/<job>/net_visible.json"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi import net_stage as ns  # noqa: E402
from casmi.metric import identity  # noqa: E402


def mrr_by_identity(sub: pd.DataFrame, truth: dict) -> dict:
    """MRR@25 and hit@1 over the molecules of `sub` that have a truth SMILES in `truth`."""
    rr, hit = [], 0
    for mid, field in zip(sub['molecule_id'].astype(str), sub['smiles']):
        if mid not in truth:
            continue
        t = identity(truth[mid])
        ids = [identity(s) for s in field.split(';')[:25]]
        rr.append(1.0 / (ids.index(t) + 1) if t in ids else 0.0)
        hit += int(bool(ids) and ids[0] == t)
    n = len(rr)
    return {'n': n, 'mrr': float(np.mean(rr)) if n else 0.0, 'hit1': hit / n if n else 0.0}


def main():
    import net_stage_oof as no
    from casmi.library import SpectralLibrary
    ap = argparse.ArgumentParser()
    ap.add_argument('--sub', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--scale-queries', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    out_dir = Path(a.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = pd.read_csv(a.sub, dtype=str, keep_default_na=False)
    test = pd.read_parquet(a.test)
    lab = pd.read_parquet(a.labels)
    smi_col = [c for c in lab.columns if 'smiles' in c.lower()][0]
    d = lab.drop_duplicates('molecule_id')
    truth = dict(zip(d['molecule_id'].astype(str), d[smi_col]))
    t = time.time()
    lib = SpectralLibrary.load(a.library, mmap=True)
    rep = {'args': vars(a), 'library_load_s': time.time() - t, 'adducts': test['adduct'].value_counts().to_dict(),
           'before': mrr_by_identity(sub, truth), 'arms': {}}
    print(f'adducts in the test: {rep["adducts"]}\nbefore: {rep["before"]}', flush=True)
    for arm, c in no.ARMS.items():
        t = time.time()
        new, stats = ns.apply_stage(sub, test, lib=lib, cfg={k: v for k, v in c.items()})
        stats['wall_s'] = time.time() - t
        after = mrr_by_identity(new, truth)
        lead_same = all(x.split(';')[0] == y.split(';')[0] for x, y in zip(sub['smiles'], new['smiles']))
        rep['arms'][arm] = {'stats': stats, 'after': after, 'leaders_kept': lead_same,
                            'delta_mrr': after['mrr'] - rep['before']['mrr']}
        new.to_csv(out_dir / f'submission_net_{arm}.csv', index=False)
        print(f'{arm}: {stats}\n  after {after} delta {after["mrr"] - rep["before"]["mrr"]:+.4f} '
              f'leaders kept {lead_same}', flush=True)
    # scale: graph + anchors on growing unions of holdout query sets
    if a.scale_queries:
        parts = []
        for p in a.scale_queries:
            q = pd.read_parquet(p, columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs',
                                            'ms2_normalized_intensities'])
            q['molecule_id'] = Path(p).parent.name + ':' + q['molecule_id'].astype(str)
            parts.append(q)
        t = time.time()
        index = ns.library_index(lib)
        rep['index_full_s'] = time.time() - t
        rep['scale'] = []
        for k in sorted({x for x in (1, 2, 5, 10) if x < len(parts)} | {len(parts)}):
            q = pd.concat(parts[:k], ignore_index=True)
            t = time.time()
            sp = ns.build_spectra(q)
            t_sp = time.time() - t
            t = time.time()
            g, _, gst = ns.spectral_graph(sp)
            t_g = time.time() - t
            t = time.time()
            anc, ast = ns.library_edges(sp, index['spectra'])
            t_a = time.time() - t
            row = {'sets': k, 'molecules': int(q['molecule_id'].nunique()), 'spectra_rows': len(q),
                   'with_spectra': len(sp), 'edges': gst['edges'], 'pairs_checked': gst['pairs_checked'],
                   'with_anchors': len(anc), **ast, 't_spectra': t_sp, 't_graph': t_g, 't_anchor': t_a}
            rep['scale'].append(row)
            print(f'scale {row}', flush=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print(f'-> {a.out}', flush=True)


if __name__ == '__main__':
    main()
