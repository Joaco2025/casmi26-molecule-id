"""In-silico fragmentation features (casmi.fragscore) for the LTR-gen training rows, as a join-able parquet.

Rows: the first K pool rows of DATA/rows_<variant>.parquet + the generated rows of GEN/gen_rows_<variant>.parquet
(every gen_source). Spectra: the molecule's queries in holdout_v2[h]_s<seed>. One task per (variant, seed, molecule);
tasks are sorted by precursor mass (std and honest of a molecule adjacent) so the per-worker fragment cache is hit.

Writes OUT/frag_<variant>.parquet: variant, seed, molecule_id, smiles + FRAG_BASE (float32), keyed like the LTR rows,
and OUT/frag_molecules_<variant>.parquet (n_cand, t_frag seconds on one core per molecule, cls).
The *_rel / *_rk columns depend on the scored candidate list and are added by the consumer (add_frag_relative).
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.fragscore import FRAG_BASE, FragScorer  # noqa: E402
from casmi.validation import Holdout  # noqa: E402

HOLDOUT_DIRS = {'std': 'holdout_v2_s{seed}', 'honest': 'holdout_v2h_s{seed}'}
QCOLS = ['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode']
G = {}


def process(key):
    v, s, m = key
    smiles = G['cands'][key]
    t0 = time.time()
    f = G['scorer'].score(smiles, G['groups'][(v, s, m)])
    dt = time.time() - t0
    f = f.astype(np.float32)
    f.insert(0, 'smiles', smiles)
    f.insert(0, 'molecule_id', m)
    f.insert(0, 'seed', s)
    f.insert(0, 'variant', v)
    return f, {'variant': v, 'seed': s, 'molecule_id': m, 'cls': G['cls'].get(key, -1), 'n_cand': len(smiles),
               't_frag': dt}


def _safe(key):
    try:
        return process(key)
    except Exception as exc:   # noqa: BLE001
        import traceback
        return key, f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/artifacts/ltr_data_enc_2247113')
    ap.add_argument('--gen', nargs='*', default=[])
    ap.add_argument('--variants', default='std,honest')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--k', type=int, default=500)
    ap.add_argument('--holdouts-root', default='data/artifacts')
    ap.add_argument('--max-cuts', type=int, default=3)
    ap.add_argument('--ppm', type=float, default=15.0)
    ap.add_argument('--abs-tol', type=float, default=0.002)
    ap.add_argument('--limit', type=int, default=0, help='first N molecules per class and seed (timing runs)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    variants = args.variants.split(',')
    seeds = [int(s) for s in args.seeds.split(',')]

    cands, cls = {}, {}
    for v in variants:
        r = pd.read_parquet(Path(args.data) / f'rows_{v}.parquet', columns=['variant', 'seed', 'molecule_id', 'smiles',
                                                                            'cls'])
        r = r[r['seed'].isin(seeds)]
        r = r[r.groupby(['seed', 'molecule_id'], sort=False).cumcount() < args.k]
        parts = [r]
        for d in args.gen:
            p = Path(d) / f'gen_rows_{v}.parquet'
            if p.exists():
                gr = pd.read_parquet(p, columns=['variant', 'seed', 'molecule_id', 'smiles', 'cls'])
                parts.append(gr[gr['seed'].isin(seeds)])
        r = pd.concat(parts, ignore_index=True).drop_duplicates(['variant', 'seed', 'molecule_id', 'smiles'])
        for (vv, s, m), d in r.groupby(['variant', 'seed', 'molecule_id'], sort=False):
            cands[(vv, int(s), m)] = d['smiles'].tolist()
            cls[(vv, int(s), m)] = int(d['cls'].iat[0])
    groups, mass = {}, {}
    for v in variants:
        for s in seeds:
            q = Holdout.load(Path(args.holdouts_root) / HOLDOUT_DIRS[v].format(seed=s)).queries[QCOLS]
            for m, g in q.groupby('molecule_id', sort=False):
                groups[(v, s, m)] = g.reset_index(drop=True)
                mass[(v, s, m)] = float(g['precursor_mz'].median())
    keys = [k for k in cands if k in groups]
    if args.limit:
        keys = [k for v in variants for s in seeds for c in sorted(set(cls.values()))
                for k in [k for k in keys if k[0] == v and k[1] == s and cls[k] == c][:args.limit]]
    keys.sort(key=lambda k: (round(mass[k], 1), k[1], k[2], k[0]))
    G.update(cands=cands, groups=groups, cls=cls,
             scorer=FragScorer(max_cuts=args.max_cuts, ppm=args.ppm, abs_tol=args.abs_tol))
    n_rows = sum(len(cands[k]) for k in keys)
    print(f'{len(keys)} molecules, {n_rows} candidate rows, workers={args.workers}', flush=True)
    t0, parts, mols, failed = time.time(), [], [], []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap(_safe, keys, chunksize=16), 1):
            if isinstance(res[1], str):
                failed.append(res)
            else:
                parts.append(res[0])
                mols.append(res[1])
            if i % 1000 == 0:
                print(f'  {i}/{len(keys)} {time.time() - t0:.0f}s failed={len(failed)}', flush=True)
    if failed:
        print(f'FAILED {len(failed)}: {failed[:3]}', flush=True)
        if len(failed) > 0.01 * len(keys):
            raise SystemExit('more than 1% of molecules failed; nothing written')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat(parts, ignore_index=True)
    mdf = pd.DataFrame(mols)
    for v in variants:
        df[df['variant'] == v].to_parquet(out / f'frag_{v}.parquet', index=False)
        mdf[mdf['variant'] == v].to_parquet(out / f'frag_molecules_{v}.parquet', index=False)
    wall = time.time() - t0
    print(f'wrote {len(df)} rows in {wall:.0f}s; NaN fs_int {df["fs_int"].isna().mean():.3f}', flush=True)
    per = mdf['t_frag'] / mdf['n_cand'].clip(lower=1)
    print(f'timing (one core, worker cache warm across neighbours): {mdf["t_frag"].mean():.2f} s/molecule '
          f'(p95 {mdf["t_frag"].quantile(0.95):.2f}), {1e3 * mdf["t_frag"].sum() / max(mdf["n_cand"].sum(), 1):.2f} '
          f'ms/candidate (median per molecule {1e3 * per.median():.2f})', flush=True)
    for c, d in mdf.groupby('cls'):
        print(f'  cls {c}: n={len(d)} n_cand={d["n_cand"].mean():.0f} t={d["t_frag"].mean():.2f}s '
              f'p95={d["t_frag"].quantile(0.95):.2f}s', flush=True)
    for c in FRAG_BASE:
        print(f'  {c}: mean={df[c].mean():.4f} sd={df[c].std():.4f}', flush=True)


if __name__ == '__main__':
    main()
