"""Harness v3 holdouts: data/artifacts/holdout_v3_s{seed} (never overwrites; v2/v2h untouched).

Classes: 1 (enveda-np-examples, as v2), 3 (natural product removed from the pool, library neighbours >= 0.7 hidden,
as v2) and 2' (cls 5): natural product with all its spectra hidden, drawn so that the truth's popularity percentile
in its 10 ppm pool window x nearest-library Tanimoto follow COCONUT structures WITHOUT public spectra (the real class
2, reports/diagnose_test_vs_harness.md). Every holdout is saved in its honest form (library neighbours >= 0.85 of
2'/3 truths hidden). Spectra per molecule 1-16 (mean 3.75); Enveda np-examples queries get the electron correction.

  make_holdouts_v3.py --stage bins   -> <meta>/c2p_bins.parquet, target_bins.parquet, availability table
  make_holdouts_v3.py --stage build --seeds 0 1 2 3 4 [--avoid data/artifacts/holdout_v2_s*] [--require-encoder-excluded]
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.chem import ADDUCT_DELTA  # noqa: E402
from casmi.fingerprints import morgan_packed, tanimoto_one_to_many  # noqa: E402
from casmi.metric import identity, std_ik14  # noqa: E402
from casmi.validation import (MASS_RANGE, Holdout, build_holdout_v3, honest_variant, pop_bin,  # noqa: E402
                              window_pop_percentile)

_FPS = None


def _nearest(qs):
    """Nearest library Tanimoto per query fingerprint, ignoring FP-identical entries (>= 0.999: itself, stereo)."""
    out = []
    for q in qs:
        s = tanimoto_one_to_many(q, _FPS)
        s = s[s < 0.999]
        out.append(float(s.max()) if len(s) else 0.0)
    return out


def nearest_parallel(fp_rows: np.ndarray, workers: int) -> np.ndarray:
    chunks = np.array_split(fp_rows, max(1, min(len(fp_rows), workers * 8)))
    with mp.get_context('fork').Pool(workers) as pool:
        parts = pool.map(_nearest, chunks)
    return np.array([x for p in parts for x in p])


def stage_bins(args):
    global _FPS
    t0 = time.time()
    meta_dir = Path(args.meta)
    meta_dir.mkdir(parents=True, exist_ok=True)
    t = pq.read_table(args.candidates, columns=['ik14', 'mono_mass', 'pop', 'in_coconut', 'in_train'])
    mass = t['mono_mass'].to_numpy()
    pop = t['pop'].to_numpy().astype(np.float32)
    coco = t['in_coconut'].to_numpy(zero_copy_only=False)
    train = t['in_train'].to_numpy(zero_copy_only=False)
    coco_ik = set(pc.filter(t['ik14'], t['in_coconut']).to_pylist())
    tc_rows = np.flatnonzero(coco & train)
    tc_ik = t['ik14'].take(pa.array(tc_rows)).to_pylist()
    row_of = {}
    for r, k in zip(tc_rows, tc_ik):   # several pool rows per ik14 (tautomer copies): keep the most popular
        if k not in row_of or pop[r] > pop[row_of[k]]:
            row_of[k] = int(r)
    del t
    print(f'bins: pool {len(mass):,} rows, coconut ik14 {len(coco_ik):,}, train&coconut rows {len(tc_rows):,} '
          f'{time.time() - t0:.0f}s', flush=True)

    meta = pd.read_parquet(Path(args.library) / 'meta.parquet', columns=['ik', 'smiles', 'adduct', 'struct_mass'])
    el = meta[meta['adduct'].isin(ADDUCT_DELTA.keys()) & meta['struct_mass'].between(*MASS_RANGE)]
    uniq = el.drop_duplicates('ik')[['ik', 'smiles']]
    with mp.get_context('fork').Pool(args.workers) as pool:
        std = pool.map(std_ik14, uniq['smiles'].tolist(), chunksize=2000)
    uniq = uniq.assign(ik14=std)
    np_iks = set(uniq.loc[uniq['ik14'].isin(coco_ik), 'ik'])
    cand = uniq[uniq['ik14'].isin(row_of)].copy()
    cand['pool_row'] = cand['ik14'].map(row_of)
    cand['pop_pct'] = [window_pop_percentile(mass, pop, r) for r in cand['pool_row']]
    cand['pop'] = pop[cand['pool_row'].to_numpy()]
    fp_ik = pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].astype(str).to_numpy()
    _FPS = np.load(Path(args.fps) / 'fps.npy')
    fp_index = {k: i for i, k in enumerate(fp_ik)}
    cand = cand[cand['ik'].isin(fp_index)]
    cand['near_tani'] = nearest_parallel(_FPS[[fp_index[k] for k in cand['ik']]], args.workers)
    cand = cand[cand['ik'].isin(np_iks)]
    print(f'bins: c2p candidates {len(cand):,} (np identities {len(np_iks):,}) {time.time() - t0:.0f}s', flush=True)

    rng = np.random.default_rng(args.seed)
    inr = (mass >= MASS_RANGE[0]) & (mass <= MASS_RANGE[1])
    ids = np.sort(rng.choice(np.flatnonzero(inr & coco & ~train), size=args.n_target, replace=False))
    pf = pq.ParquetFile(args.candidates)
    starts = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])])
    groups = np.searchsorted(starts, ids, 'right') - 1
    smiles = []
    for g in np.unique(groups):
        col = pf.read_row_group(int(g), columns=['smiles'])['smiles']
        smiles += col.take(pa.array(ids[groups == g] - starts[g])).to_pylist()
    tgt = pd.DataFrame({'pool_row': ids, 'pop_pct': [window_pop_percentile(mass, pop, r) for r in ids],
                        'pop': pop[ids]})
    tgt['near_tani'] = nearest_parallel(morgan_packed(smiles), args.workers)
    cand.drop(columns=['smiles']).to_parquet(meta_dir / 'c2p_bins.parquet', index=False)
    tgt.to_parquet(meta_dir / 'target_bins.parquet', index=False)
    pd.DataFrame({'ik': sorted(np_iks)}).to_parquet(meta_dir / 'np_iks.parquet', index=False)
    print(availability(cand, tgt, args).to_string(), flush=True)
    print(f'bins: done {time.time() - t0:.0f}s', flush=True)


def stage_bins_q(args):
    """v3.1 class 2'': train identities in PubChem but not in COCONUT (pool rows in_train & ~in_coconut), with the
    target taken from PubChem-only structures without public spectra (~in_coconut & ~in_train). Writes
    c2q_bins.parquet and target_q_bins.parquet next to the v3 bins (v3 files untouched)."""
    global _FPS
    t0 = time.time()
    meta_dir = Path(args.meta)
    t = pq.read_table(args.candidates, columns=['ik14', 'mono_mass', 'pop', 'in_coconut', 'in_train'])
    mass = t['mono_mass'].to_numpy()
    pop = t['pop'].to_numpy().astype(np.float32)
    coco = t['in_coconut'].to_numpy(zero_copy_only=False)
    train = t['in_train'].to_numpy(zero_copy_only=False)
    coco_ik = set(pc.filter(t['ik14'], t['in_coconut']).to_pylist())
    # PubChem evidence: n_sid/n_pmid come only from PubChem, so pop > 0 marks a PubChem row (train-only rows have 0)
    rows = np.flatnonzero(~coco & train & (pop > 0))
    row_of = {}
    for r, k in zip(rows, t['ik14'].take(pa.array(rows)).to_pylist()):
        if k not in row_of or pop[r] > pop[row_of[k]]:
            row_of[k] = int(r)
    del t
    meta = pd.read_parquet(Path(args.library) / 'meta.parquet', columns=['ik', 'smiles', 'adduct', 'struct_mass'])
    el = meta[meta['adduct'].isin(ADDUCT_DELTA.keys()) & meta['struct_mass'].between(*MASS_RANGE)]
    uniq = el.drop_duplicates('ik')[['ik', 'smiles']]
    with mp.get_context('fork').Pool(args.workers) as pool:
        std = pool.map(std_ik14, uniq['smiles'].tolist(), chunksize=2000)
    uniq = uniq.assign(ik14=std)
    cand = uniq[uniq['ik14'].isin(row_of) & ~uniq['ik14'].isin(coco_ik)].copy()
    cand['pool_row'] = cand['ik14'].map(row_of)
    cand['pop_pct'] = [window_pop_percentile(mass, pop, r) for r in cand['pool_row']]
    cand['pop'] = pop[cand['pool_row'].to_numpy()]
    fp_ik = pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].astype(str).to_numpy()
    _FPS = np.load(Path(args.fps) / 'fps.npy')
    fp_index = {k: i for i, k in enumerate(fp_ik)}
    cand = cand[cand['ik'].isin(fp_index)]
    cand['near_tani'] = nearest_parallel(_FPS[[fp_index[k] for k in cand['ik']]], args.workers)
    print(f'bins_q: c2q candidates {len(cand):,} {time.time() - t0:.0f}s', flush=True)
    rng = np.random.default_rng(args.seed + 1)
    inr = (mass >= MASS_RANGE[0]) & (mass <= MASS_RANGE[1])
    ids = np.sort(rng.choice(np.flatnonzero(inr & ~coco & ~train & (pop > 0)), size=args.n_target, replace=False))
    pf = pq.ParquetFile(args.candidates)
    starts = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])])
    groups = np.searchsorted(starts, ids, 'right') - 1
    smiles = []
    for g in np.unique(groups):
        col = pf.read_row_group(int(g), columns=['smiles'])['smiles']
        smiles += col.take(pa.array(ids[groups == g] - starts[g])).to_pylist()
    tgt = pd.DataFrame({'pool_row': ids, 'pop_pct': [window_pop_percentile(mass, pop, r) for r in ids], 'pop': pop[ids]})
    tgt['near_tani'] = nearest_parallel(morgan_packed(smiles), args.workers)
    cand.drop(columns=['smiles']).to_parquet(meta_dir / 'c2q_bins.parquet', index=False)
    tgt.to_parquet(meta_dir / 'target_q_bins.parquet', index=False)
    print(availability(cand, tgt, args).to_string(), flush=True)
    print(f'bins_q: done {time.time() - t0:.0f}s', flush=True)


def _bins(df):
    return [pop_bin(p, t) for p, t in zip(df['pop_pct'], df['near_tani'])]


def availability(cand, tgt, args):
    tb = pd.Series(_bins(tgt)).value_counts(normalize=True)
    cb = pd.Series(_bins(cand)).value_counts()
    excl = set(json.loads(Path(args.encoder_excl).read_text())['ik']) if args.encoder_excl else set()
    eb = pd.Series(_bins(cand[cand['ik'].isin(excl)])).value_counts() if excl else pd.Series(dtype=float)
    out = pd.DataFrame({'target_share': tb, 'need_per_200': (tb * 200).round(1), 'available': cb,
                        'available_encoder_excluded': eb}).fillna(0).sort_index()
    return out


def stage_build(args):
    global _FPS
    t0 = time.time()
    meta_dir = Path(args.meta)
    outs = [Path(args.out_prefix + str(s)) for s in args.seeds]
    for o in outs:
        if o.exists():
            sys.exit(f'{o} exists; refusing to overwrite')
    cand = pd.read_parquet(meta_dir / 'c2p_bins.parquet')
    tgt = pd.read_parquet(meta_dir / 'target_bins.parquet')
    np_iks = set(pd.read_parquet(meta_dir / 'np_iks.parquet')['ik'])
    avoid = set()
    for p in args.avoid:
        avoid |= {i for i in Holdout.load(p).queries['truth_smiles'].drop_duplicates().map(identity) if i}
    pool_cand = cand
    if args.require_encoder_excluded:
        excl = set(json.loads(Path(args.encoder_excl).read_text())['ik'])
        pool_cand = cand[cand['ik'].isin(excl)]
    pool_cand = pool_cand[~pool_cand['ik'].isin(avoid)]
    c2p_bins = dict(zip(pool_cand['ik'], _bins(pool_cand)))
    probs = pd.Series(_bins(tgt)).value_counts(normalize=True).to_dict()
    c2q_bins, probs_q, cand_q = None, None, None
    if args.n_c2q > 0:
        cand_q = pd.read_parquet(meta_dir / 'c2q_bins.parquet')
        cand_q = cand_q[~cand_q['ik'].isin(avoid)]
        c2q_bins = dict(zip(cand_q['ik'], _bins(cand_q)))
        probs_q = pd.Series(_bins(pd.read_parquet(meta_dir / 'target_q_bins.parquet'))).value_counts(normalize=True).to_dict()
    from casmi.library import SpectralLibrary
    lib = SpectralLibrary.load(args.library, mmap=True)
    fp_ik = pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].to_numpy()
    fps = np.load(Path(args.fps) / 'fps.npy')
    summary = {'avoid_n': len(avoid), 'c2p_candidates': len(c2p_bins),
               'require_encoder_excluded': bool(args.require_encoder_excluded), 'target_n': len(tgt),
               'target_probs': {str(k): float(v) for k, v in probs.items()}, 'holdouts': {}}
    for seed, out in zip(args.seeds, outs):
        if args.disjoint_seeds and args.n_c3 == 0 and args.n_c2q == 0 and not set(c2p_bins) - avoid:
            print(f'class 2\' pool exhausted before {out}; stopping', flush=True)
            break
        h = build_holdout_v3(lib.meta, args.train, np_iks, c2p_bins, probs, n_c2p=args.n_c2p, n_c3=args.n_c3,
                             seed=seed, avoid_iks=avoid, lib_fps=(fp_ik, fps), c3_neighbour_tanimoto=0.7,
                             c2q_bins=c2q_bins, target_probs_q=probs_q, n_c2q=args.n_c2q,
                             include_c1=not args.no_c1)
        h = honest_variant(h, fp_ik, fps, args.threshold, lib.meta[['row', 'ik']])
        h.save(out)
        q = h.queries
        mols = q.groupby('molecule_id').agg(cls=('cls', 'first'), smi=('truth_smiles', 'first'), n=('cls', 'size'))
        c5 = mols[mols['cls'] == 5]['smi'].map(identity)
        if args.disjoint_seeds:   # later seeds never reuse this seed's class 2'/3 truths
            avoid |= set(c5) | set(mols[mols['cls'] == 3]['smi'].map(identity))
        sel = cand.set_index('ik').reindex(c5.to_numpy())
        summary['holdouts'][str(out)] = {
            'per_class': mols.groupby('cls').size().to_dict(), 'spectra': int(len(q)),
            'spectra_per_molecule_mean': float(mols['n'].mean()), 'spectra_per_molecule_max': int(mols['n'].max()),
            'c2p_pop_pct_median': float(sel['pop_pct'].median()), 'c2p_near_tani_median': float(sel['near_tani'].median()),
            'c2p_bins': {str(k): int(v) for k, v in pd.Series(_bins(sel)).value_counts().sort_index().items()}}
        if cand_q is not None:
            c6 = mols[mols['cls'] == 6]['smi'].map(identity)
            sq = cand_q.set_index('ik').reindex(c6.to_numpy())
            summary['holdouts'][str(out)].update({'c2q_pop_pct_median': float(sq['pop_pct'].median()),
                                                  'c2q_near_tani_median': float(sq['near_tani'].median())})
        print(out, json.dumps(summary['holdouts'][str(out)]), f'{time.time() - t0:.0f}s', flush=True)
    summary['target_pop_pct_median'] = float(tgt['pop_pct'].median())
    summary['target_near_tani_median'] = float(tgt['near_tani'].median())
    Path(args.summary).parent.mkdir(exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=1, default=str))
    print('wrote', args.summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['bins', 'bins_q', 'build'], required=True)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--train', default='data/train.parquet')
    ap.add_argument('--fps', default='data/artifacts/analogs_val')
    ap.add_argument('--meta', default='data/artifacts/holdout_v3_meta')
    ap.add_argument('--encoder-excl', default='data/artifacts/encoder_excl.json')
    ap.add_argument('--require-encoder-excluded', action='store_true',
                    help="draw class 2' only among identities the encoder never trained on")
    ap.add_argument('--avoid', nargs='*', default=[], help='holdouts whose truths class 2\'/3 must not reuse')
    ap.add_argument('--out-prefix', default='data/artifacts/holdout_v3_s')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--n-c2p', type=int, default=200)
    ap.add_argument('--n-c3', type=int, default=200)
    ap.add_argument('--n-c2q', type=int, default=0, help="v3.1: class 2'' (PubChem-only truths) per holdout")
    ap.add_argument('--n-target', type=int, default=5000)
    ap.add_argument('--threshold', type=float, default=0.85)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--summary', default='reports/holdouts_v3_summary.json')
    ap.add_argument('--no-c1', action='store_true', help="class 2'(+3) only holdouts (extra ranker training data)")
    ap.add_argument('--disjoint-seeds', action='store_true', help="each seed avoids the class 2'/3 truths of earlier ones")
    args = ap.parse_args()
    {'bins': stage_bins, 'bins_q': stage_bins_q, 'build': stage_build}[args.stage](args)


if __name__ == '__main__':
    main()
