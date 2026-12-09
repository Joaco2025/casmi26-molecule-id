"""Harness check of a rank-1 overlay from an external spectral library (GNPS MULTIPLEX-SYNTHESIS).

For every harness question (holdouts behind the production OOF, runs/2250563/oof.parquet), query the external library
with the same spectra and mass window as the train library, and simulate the public lineage's overlay:
  - best external hit with cosine >= tau, >= min_matched peaks, and no own-library match >= own_max -> rank 1;
  - band [band_lo, tau) -> rank 2.
The harness truths come from train, so the benefit (truth only reachable through the external library) is mostly
invisible here; what this measures fairly is the harm: how often a wrong external hit would displace a correct answer.

  multiplex_overlay_diag.py --ext runs/2250765/extlib/multiplex.parquet --scores runs/2250563/oof.parquet \
      --library data/artifacts/library --out reports/lessons/multiplex_overlay_<job>.json"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.data import LIBRARY_COLUMNS  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.ranker import library_hits, molecule_mass  # noqa: E402
from casmi.validation import Holdout  # noqa: E402

TAUS = (0.70, 0.75, 0.80, 0.85, 0.90)
G = {}


def overlay_rr(rr_base: float, hit_is_truth: bool, hit_is_top1: bool, slot) -> float:
    """Reciprocal rank after inserting the external hit at `slot` (1, 2 or None = no insertion).
    rr_base is the truth's reciprocal rank in the original list (0 when absent)."""
    if slot is None or hit_is_top1:
        return rr_base
    r = round(1 / rr_base) if rr_base > 0 else None
    if hit_is_truth:
        return 1.0 if slot == 1 or r == 1 else max(rr_base, 0.5)
    if r is None:
        return 0.0
    return rr_base if r < slot else 1.0 / (r + 1)


def slot_of(cos: float, matched: float, own: float, tau: float, band_lo: float, min_matched: int, own_max: float):
    if not np.isfinite(cos) or matched < min_matched or own >= own_max:
        return None
    if cos >= tau:
        return 1
    return 2 if cos >= band_lo else None


def _one(task):
    key, mid = task
    h, g = G['holdouts'][key], G['groups'][(key, mid)]
    mass = molecule_mass(g)
    if mass is None:
        return None
    ext = library_hits(g, G['ext'], mass)
    own = library_hits(g, G['lib'], mass, exclude_rows=h.exclude_rows.get(mid))
    rec = {'key': key, 'molecule_id': mid, 'own_cos': float(own['lib_cos'].max()) if len(own) else 0.0}
    if len(ext):
        rec.update(ext_ik=ext['ik'].iat[0], ext_cos=float(ext['lib_cos'].iat[0]),
                   ext_matched=float(ext['lib_matched'].iat[0]))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ext', required=True)
    ap.add_argument('--scores', required=True)
    ap.add_argument('--library', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--band-lo', type=float, default=0.72)
    ap.add_argument('--min-matched', type=int, default=4)
    ap.add_argument('--own-max', type=float, default=0.90)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    t0 = time.time()
    ext_df = pd.read_parquet(args.ext, columns=LIBRARY_COLUMNS)
    G['ext'] = SpectralLibrary.build([ext_df], top_n=64, workers=args.workers)
    G['lib'] = SpectralLibrary.load(args.library, mmap=True)
    print(f'external library rows {len(G["ext"].meta):,} ({time.time() - t0:.0f}s)', flush=True)

    oof = pd.read_parquet(args.scores, columns=['variant', 'seed', 'molecule_id', 'cname', 'ident', 'truth', 'cv'])
    oof = oof.sort_values(['variant', 'seed', 'molecule_id', 'cv'], ascending=[True, True, True, False], kind='stable')
    oof['r'] = oof.groupby(['variant', 'seed', 'molecule_id'], sort=False).cumcount() + 1
    head = oof[oof['r'] <= 25]
    base = head.groupby(['variant', 'seed', 'molecule_id'], sort=False).agg(
        cname=('cname', 'first'), truth=('truth', 'first'), top1=('ident', 'first')).reset_index()
    hit_r = head[head['ident'] == head['truth']].groupby(['variant', 'seed', 'molecule_id'])['r'].min()
    base = base.merge(hit_r.rename('truth_r').reset_index(), how='left', on=['variant', 'seed', 'molecule_id'])
    base['rr_base'] = (1.0 / base['truth_r']).fillna(0.0)
    base['key'] = base['variant'] + '_s' + base['seed'].astype(str)

    G['holdouts'] = {k: Holdout.load(f'data/artifacts/holdout_{k}') for k in sorted(base['key'].unique())}
    G['groups'] = {(k, m): g for k, h in G['holdouts'].items() for m, g in h.queries.groupby('molecule_id', sort=False)}
    tasks = [(k, m) for k, m in zip(base['key'], base['molecule_id']) if (k, m) in G['groups']]
    print(f'{len(tasks)} questions; {len(base) - len(tasks)} without a holdout group', flush=True)
    recs = []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, tasks, chunksize=8), 1):
            if r is not None:
                recs.append(r)
            if i % 2000 == 0:
                print(f'  {i}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    q = base.merge(pd.DataFrame(recs), on=['key', 'molecule_id'], how='inner')
    for c, v in (('ext_cos', np.nan), ('ext_matched', 0.0), ('ext_ik', None)):
        q[c] = q[c].where(q[c].notna(), v) if c in q else v

    rng = np.random.default_rng(0)
    rep = {'ext': args.ext, 'scores': args.scores, 'rule': vars(args), 'questions': int(len(q)), 'by_class': {}}
    for (v, c), g in q.groupby(['variant', 'cname']):
        is_truth, is_top1 = (g['ext_ik'] == g['truth']).to_numpy(), (g['ext_ik'] == g['top1']).to_numpy()
        row = {'n': int(len(g)), 'ext_truth_reachable': int(is_truth.sum()), 'mrr_base': float(g['rr_base'].mean()),
               'tau': {}}
        boot = rng.integers(0, len(g), (2000, len(g)))
        for tau in TAUS:
            slots = [slot_of(cs, mt, ow, tau, args.band_lo, args.min_matched, args.own_max)
                     for cs, mt, ow in zip(g['ext_cos'], g['ext_matched'], g['own_cos'])]
            new = np.array([overlay_rr(rb, t, tp, s) for rb, t, tp, s in
                            zip(g['rr_base'], is_truth, is_top1, slots)])
            d = new - g['rr_base'].to_numpy()
            fired = np.array([s is not None and not tp for s, tp in zip(slots, is_top1)])
            bm = d[boot].mean(1)
            row['tau'][str(tau)] = {
                'fired': int(fired.sum()), 'fired_correct': int((fired & is_truth).sum()),
                'broke_rank1': int((fired & ~is_truth & (g['rr_base'].to_numpy() == 1.0)).sum()),
                'delta': float(d.mean()), 'ci': [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))]}
        rep['by_class'][f'{v}/{c}'] = row
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    for k, x in rep['by_class'].items():
        t = x['tau']
        print(f"{k:14s} n={x['n']:5d} reach={x['ext_truth_reachable']:3d} " + ' '.join(
            f"t{tau}: fired {t[tau]['fired']} ok {t[tau]['fired_correct']} broke {t[tau]['broke_rank1']} "
            f"{t[tau]['delta']:+.4f}" for tau in ('0.75', '0.8', '0.85')), flush=True)
    print(f'seconds {time.time() - t0:.0f}', flush=True)


if __name__ == '__main__':
    main()
