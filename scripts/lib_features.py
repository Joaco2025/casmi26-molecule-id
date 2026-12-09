"""Richer library-search features per (molecule, candidate structure) for the harness exports, as a small side table
(experiment 2 of reports/lessons/lib_features_2026-12-02.md). Own code; entropy similarity after Li et al. (2021).

The library is the one the honest exports search (data/artifacts/library: train.parquet rows, same struct_mass index,
same modes, same +-10 ppm window, same per-molecule exclude_rows of the holdout), but the peaks are re-read from
train.parquet (same offset fix as the build) so they can be cleaned with up to 256 peaks and a 0.2 % floor. Only
library rows whose structure is a candidate of the molecule's export are scored. Per structure:
  lib_ent_max / lib_ent_mean / lib_ent_2nd  best entropy similarity per query spectrum (same mode; 0 when the
                                            structure has no spectrum in that mode), max / mean / 2nd best over the
                                            molecule's query spectra
  lib_cos256_max   best square-root cosine, 256 peaks, >= 3 matched peaks
  lib_mcos_max     best modified cosine (peaks also matched shifted by the precursor difference), >= 3 matched
  lib_same_adduct  1 when the best lib_cos256 match has the query spectrum's adduct
  lib_nspec        library spectra of the structure in the window (after the exclusion, the molecule's modes)
Rows with lib_nspec 0 are not written (the join fills 0). `in_train` is never used.

  lib_features.py --set v2h=runs/2251286/topn:data/artifacts/holdout_v2h v31=runs/2251282/topn:data/artifacts/holdout_v31 \
      --workers 32 --out runs/$ID/lib_side.parquet"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.data import LIBRARY_COLUMNS, iter_spectra  # noqa: E402
from casmi.ranker import molecule_mass  # noqa: E402
from casmi.spectra import (_entropy_match, _greedy_cosine, _modified_cosine, clean_peaks, clean_peaks_raw,  # noqa: E402
                           entropy_weight)

FEATURES = ['lib_ent_max', 'lib_ent_mean', 'lib_ent_2nd', 'lib_cos256_max', 'lib_mcos_max', 'lib_same_adduct',
            'lib_nspec']
TOP_N, MIN_REL, TOL = 256, 0.002, 0.01


def window_rows(mass_sorted, mode, ik, mass: float, modes, exclude, idents, ppm: float = 10.0) -> np.ndarray:
    """Library rows within +-ppm of `mass` (mass_sorted ascending), in one of `modes`, not in `exclude`, whose
    structure is in `idents` (the export's candidates): the rows SpectralLibrary.query would compare."""
    lo = np.searchsorted(mass_sorted, mass * (1 - ppm * 1e-6), 'left')
    hi = np.searchsorted(mass_sorted, mass * (1 + ppm * 1e-6), 'right')
    rows = np.arange(lo, hi)
    rows = rows[np.isin(np.asarray(mode)[lo:hi], list(modes))]
    if exclude is not None and len(exclude):
        rows = rows[~np.isin(rows, exclude)]
    return rows[np.fromiter((ik[r] in idents for r in rows), bool, len(rows))]


def prepare(spec: dict) -> dict:
    """Adds the cleaned forms of a raw spectrum dict (mz, it, prec, adduct, mode): 'cm'/'cw' sqrt-L2 256 peaks (the
    cosines), 'em'/'ep' entropy-weighted 256 peaks (the entropy similarity)."""
    if 'cm' in spec:
        return spec
    cm, cw = clean_peaks(spec['mz'], spec['it'], spec['prec'], top_n=TOP_N, min_rel=MIN_REL)
    em, ep = clean_peaks_raw(spec['mz'], spec['it'], spec['prec'], top_n=TOP_N, min_rel=MIN_REL)
    return {**spec, 'cm': cm.astype(np.float64), 'cw': cw.astype(np.float64), 'em': em,
            'ep': entropy_weight(ep) if ep.size else ep}


def structure_features(queries: list, lib: dict, min_matched: int = 3, tol: float = TOL) -> dict:
    """{structure: {feature: value}} for the query spectra `queries` against `lib` = {structure: [spectrum dicts]}
    (raw or prepared)."""
    qs = [prepare(q) for q in queries]
    out = {}
    for ik, specs in lib.items():
        specs = [prepare(s) for s in specs]
        ent = np.zeros(len(qs))
        best_c, same, best_m = 0.0, 0.0, 0.0
        for i, q in enumerate(qs):
            for s in specs:
                if s['mode'] != q['mode']:
                    continue
                if q['em'].size and s['em'].size:
                    e, _ = _entropy_match(q['em'], q['ep'], s['em'], s['ep'], tol)
                    ent[i] = max(ent[i], e)
                if q['cm'].size and s['cm'].size:
                    c, n = _greedy_cosine(q['cm'], q['cw'], s['cm'], s['cw'], tol)
                    if n >= min_matched and c > best_c:
                        best_c, same = c, float(q['adduct'] == s['adduct'])
                    m, n = _modified_cosine(q['cm'], q['cw'], float(q['prec']), s['cm'], s['cw'], float(s['prec']), tol)
                    if n >= min_matched and m > best_m:
                        best_m = m
        srt = np.sort(ent)[::-1]
        out[ik] = {'lib_ent_max': float(srt[0]) if len(srt) else 0.0,
                   'lib_ent_mean': float(ent.mean()) if len(ent) else 0.0,
                   'lib_ent_2nd': float(srt[1]) if len(srt) > 1 else 0.0,
                   'lib_cos256_max': float(best_c), 'lib_mcos_max': float(best_m), 'lib_same_adduct': same,
                   'lib_nspec': float(len(specs))}
    return out


G = {}


def _molecule(task):
    fam, seed, mid, rows, queries = task
    lib = {}
    for r in rows:
        lib.setdefault(G['ik'][r], []).append(G['spec'][r])
    feats = structure_features(queries, lib)
    return [{'variant': fam, 'seed': seed, 'molecule_id': mid, 'ident': ik, **f} for ik, f in feats.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', nargs='+', required=True, help='family=topn_dir:holdout_prefix (holdout dirs <prefix>_s<seed>)')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--train', default='data/train.parquet')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--parity-sample', type=int, default=5000)
    ap.add_argument('--limit', type=int, default=0, help='molecules per family (smoke runs)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    t0 = time.time()
    meta = pd.read_parquet(Path(args.library) / 'meta.parquet', columns=['row', 'src', 'ik', 'struct_mass', 'adduct', 'mode'])
    assert (meta['row'].to_numpy() == np.arange(len(meta))).all()
    mass_sorted, mode, ik = meta['struct_mass'].to_numpy(), meta['mode'].to_numpy(), meta['ik'].to_numpy()
    tasks, stats = [], {}
    for spec in args.set:
        fam, _, rest = spec.partition('=')
        topn, _, hprefix = rest.partition(':')
        sp = pd.read_parquet(Path(topn) / 'spectra.parquet')
        cands = pd.read_parquet(Path(topn) / 'cands.parquet', columns=['seed', 'molecule_id', 'ident'])
        idents = cands.dropna(subset=['ident']).groupby(['seed', 'molecule_id'])['ident'].agg(set).to_dict()
        excl = {}
        for seed in sorted(sp['seed'].unique()):
            ex = json.loads((Path(f'{hprefix}_s{int(seed)}') / 'exclusions.json').read_text())['rows']
            excl[int(seed)] = {k: np.asarray(v, np.int64) for k, v in ex.items()}
        n = 0
        for (seed, mid), g in sp.groupby(['seed', 'molecule_id'], sort=True):
            if args.limit and n >= args.limit:
                break
            n += 1
            m = molecule_mass(g)
            rows = window_rows(mass_sorted, mode, ik, m, set(g['ionization_mode']), excl[int(seed)].get(mid),
                               idents.get((seed, mid), set()))
            queries = [{'mz': a, 'it': b, 'prec': float(p), 'adduct': ad, 'mode': mo} for a, b, p, ad, mo in
                       zip(g['ms2_mzs'], g['ms2_normalized_intensities'], g['precursor_mz'], g['adduct'],
                           g['ionization_mode'])]
            tasks.append((fam, int(seed), mid, rows, queries))
        stats[fam] = {'molecules': n, 'rows_compared': int(sum(len(t[3]) for t in tasks if t[0] == fam))}
        print(f'{fam}: {n} molecules, {stats[fam]["rows_compared"]} library rows to compare', flush=True)
    need = np.unique(np.concatenate([t[3] for t in tasks] + [np.empty(0, np.int64)])).astype(np.int64)
    rng = np.random.default_rng(0)
    parity = set(rng.choice(len(meta), size=min(args.parity_sample, len(meta)), replace=False).tolist())
    src_of = meta['src'].to_numpy()
    want = {int(src_of[r]): int(r) for r in set(need.tolist()) | parity}
    print(f'{len(need)} distinct library rows needed; reading train.parquet ({time.time() - t0:.0f} s)', flush=True)
    spec, raw_parity = {}, {}
    adduct = meta['adduct'].to_numpy()
    need_set = set(need.tolist())
    for b in iter_spectra(args.train, LIBRARY_COLUMNS):
        hit = b.index.isin(list(want))
        for src, a, w, p in zip(b.index[hit], b['ms2_mzs'][hit], b['ms2_normalized_intensities'][hit],
                                b['precursor_mz'][hit]):
            r = want[int(src)]
            if r in need_set:
                spec[r] = prepare({'mz': np.asarray(a, float), 'it': np.asarray(w, float), 'prec': float(p),
                                   'adduct': adduct[r], 'mode': mode[r]})
            if r in parity:
                raw_parity[r] = (np.asarray(a, float), np.asarray(w, float), float(p))
    # parity: the 64-peak cleaning of the re-read peaks must be the stored library arrays
    lib_mz, lib_it, npk = (np.load(Path(args.library) / f, mmap_mode='r') for f in ('mz.npy', 'it.npy', 'npk.npy'))
    bad = 0
    for r, (a, w, p) in raw_parity.items():
        m, i = clean_peaks(a, w, p, top_n=64)
        k = int(npk[r])
        if m.size != k or not (np.allclose(m, lib_mz[r, :k]) and np.allclose(i, lib_it[r, :k], atol=1e-6)):
            bad += 1
    stats['parity'] = {'rows': len(raw_parity), 'mismatch': bad}
    print(f'parity with the stored library (64 peaks): {bad} of {len(raw_parity)} rows differ', flush=True)
    if bad:
        sys.exit('re-read library peaks do not reproduce data/artifacts/library')
    missing = need_set - set(spec)
    if missing:
        sys.exit(f'{len(missing)} library rows not found in train.parquet')
    G.update(spec=spec, ik=ik)
    print(f'scoring {len(tasks)} molecules with {args.workers} workers ({time.time() - t0:.0f} s)', flush=True)
    rows = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_molecule, tasks, chunksize=4)):
            rows.extend(res)
            if (i + 1) % 1000 == 0:
                print(f'  {i + 1} molecules ({time.time() - t0:.0f} s)', flush=True)
    df = pd.DataFrame(rows, columns=['variant', 'seed', 'molecule_id', 'ident'] + FEATURES)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    stats.update(rows=len(df), seconds=round(time.time() - t0, 1),
                 nonzero={f: int((df[f] > 0).sum()) for f in FEATURES})
    print(json.dumps(stats), flush=True)
    print(f'-> {out}')


if __name__ == '__main__':
    main()
