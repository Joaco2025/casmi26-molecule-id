"""Stage-1 measurement of the ICEBERG atlas as a candidate signal: similarity between the query spectra and the
atlas prediction of each top candidate, fused offline with the base ranker.

  atlas_stage1_eval.py --topn runs/<id>/topn --atlas data/external/iceberg_atlas/stage1 --seeds 0 --classes 5 \
      --top 50 --out runs/$ID/atlas_stage1

Only molecules whose top candidates were all requested (scripts/atlas_fetch.py) are evaluated, so a partial fetch
can be read early. For each such molecule the first rows of the base ranker down to its `--top`-th non-generated row
get  z(base) + lam * z(signal)  (z within those rows; a candidate without a prediction counts as the mean), the
rest keep the base order below them. The list is built without the library prefix (`none`, the current candidate)
and with it (`pfx`). Signals: ent01 / cos01 (0.1 Da bins, as the earlier ICEBERG-MassSpecGym measurement) and
ent002 (0.02 Da bins). Reports MRR, the paired cluster bootstrap against the base, coverage, and the same numbers
on the molecules whose truth has a prediction. Writes <out>/scores.parquet and <out>/summary.json."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.atlas import MODE_ADDUCT, fuse, fuse_slots, molecule_tags, score_query  # noqa: E402
from casmi.validation import paired_bootstrap  # noqa: E402
from ltr_offline_cv import list_rr  # noqa: E402

SIGNALS = ['ent01', 'cos01', 'ent002', 'cosbest', 'cosall']   # cosbest / cosall ignore the query's collision energy:
#                                                best single predicted energy / all predicted energies merged
SLOT_SIGNALS = ['cosbest', 'cos01']


def load_store(atlas_dir) -> dict:
    store = {}
    for p in sorted(Path(atlas_dir).glob('part_*.parquet')):
        for r in pd.read_parquet(p).itertuples(index=False):
            pred = None
            if r.status == 200 and len(r.mz):
                pred = {'precursor_mz': float(r.precursor_mz), 'ces': np.asarray(r.ces, np.int32),
                        'mz': np.asarray(r.mz, np.float32), 'inten': np.asarray(r.inten, np.float32),
                        'ce_idx': np.asarray(r.ce_idx, np.uint8)}
            store[(r.smiles, r.adduct)] = (int(r.status), pred)
    return store


def z(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    out = np.zeros(len(x))
    if ok.sum() >= 2 and x[ok].std() > 0:
        out[ok] = (x[ok] - x[ok].mean()) / x[ok].std()
    return out


def fused_rr_set(first, idents, base, sig, n_set, lam, truth):
    """rr of [first] + (first n_set rows by z(base) + lam z(sig)) + the remaining rows in base order."""
    head = z(base[:n_set]) + lam * z(sig[:n_set])
    order = list(np.argsort(-head, kind='stable')) + list(range(n_set, len(idents)))
    seq = [idents[i] for i in order]
    return list_rr(first, seq, -np.arange(len(seq), dtype=float), truth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--atlas', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--classes', type=int, nargs='+', default=[5])
    ap.add_argument('--top', type=int, default=50)
    ap.add_argument('--lams', type=float, nargs='+', default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument('--base-scores', default=None, help='parquet (seed, molecule_id, base_rank, cv) from '
                    'ltr_offline_cv.py --dump-oof: out-of-fold base scores replace the export scores (for panels '
                    'whose molecules the exported ranker was trained on); the fetched set stays the same and the '
                    'whole list is re-ordered with casmi.atlas.fuse')
    ap.add_argument('--headline', nargs='+', default=['cos01@1.0'],
                    help='signal@lam variants reported by tag and on the confirmation set')
    ap.add_argument('--confirm-excluding', default=None, help='scores.parquet of the earlier partial run on which the '
                    'headline was chosen; the headline is also reported on the molecules that were not in it')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    out.mkdir(parents=True)
    d = Path(args.topn)
    store = load_store(args.atlas)
    mols = pd.read_parquet(d / 'molecules.parquet')
    mols = mols[mols['seed'].isin(args.seeds) & mols['cls'].isin(args.classes)]
    cands = pd.read_parquet(d / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles', 'ident', 'base_score',
                                                           'base_rank', 'is_truth', 'is_generated'])
    cands = cands.merge(mols[['seed', 'molecule_id', 'truth', 'first']], on=['seed', 'molecule_id'])
    if args.base_scores:
        alt = pd.read_parquet(args.base_scores)
        if alt.duplicated(['seed', 'molecule_id', 'base_rank']).any():
            sys.exit('--base-scores: duplicated (seed, molecule_id, base_rank)')
        cands = cands.merge(alt, on=['seed', 'molecule_id', 'base_rank'], how='left')
        print(f'base scores from {args.base_scores}: {int(cands["cv"].notna().sum())}/{len(cands)} rows', flush=True)
    spec = pd.read_parquet(d / 'spectra.parquet')
    spectra = {k: g for k, g in spec.groupby(['seed', 'molecule_id'], sort=False)}
    rows, rr, cluster, info = [], {}, {}, {}
    for (seed, mid), g in cands.groupby(['seed', 'molecule_id'], sort=False):
        g = g.sort_values('base_rank', kind='stable').reset_index(drop=True)
        sp = spectra.get((seed, mid))
        if sp is None:
            continue
        nongen = np.flatnonzero(g['is_generated'].to_numpy() == 0)[:args.top]
        if not len(nongen):
            continue
        n_set = int(nongen[-1]) + 1
        adducts = sorted({MODE_ADDUCT[m] for m in sp['ionization_mode'] if m in MODE_ADDUCT})
        smiles = g['smiles'].tolist()
        if any((smiles[i], a) not in store for i in nongen for a in adducts):
            continue                                            # not fully fetched yet
        sig = {s: np.full(len(g), np.nan) for s in SIGNALS}
        status = np.zeros(len(g), int)
        for i in nongen:
            acc = {s: [] for s in SIGNALS}
            for q in sp.itertuples(index=False):
                st, pred = store.get((smiles[i], MODE_ADDUCT.get(q.ionization_mode)), (0, None))
                status[i] = max(status[i], st if pred is not None else 0) or st
                if pred is None:
                    continue
                e1, c1 = score_query(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz, q.collision_energy_ev, pred, 0.1)
                e2, _ = score_query(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz, q.collision_energy_ev, pred, 0.02)
                acc['ent01'].append(e1)
                acc['cos01'].append(c1)
                acc['ent002'].append(e2)
                acc['cosbest'].append(score_query(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz, None, pred, 0.1)[1])
                acc['cosall'].append(score_query(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz, pred['ces'], pred, 0.1)[1])
            for s in SIGNALS:
                if acc[s]:
                    sig[s][i] = float(np.mean(acc[s]))
        key, truth = f'{seed}:{mid}', g['truth'].iat[0]
        first, idents, base = json.loads(g['first'].iat[0]), g['ident'].tolist(), g['base_score'].to_numpy(float)
        is_truth = g['is_truth'].to_numpy(bool)
        t_in_set = bool(is_truth[:n_set].any())
        t_cov = bool(t_in_set and np.isfinite(sig['ent01'][:n_set][is_truth[:n_set]]).any())
        if args.base_scores:                                   # honest base: any row may outrank the fetched set
            cv = g['cv'].to_numpy(float)
            base = np.where(np.isfinite(cv), cv, (np.nanmin(cv) if np.isfinite(cv).any() else 0.0) - 1.0)
            in_set = np.arange(len(g)) < n_set

            def fused_rr(first_, idents_, base_, sig_, n_set_, lam_, truth_):
                return list_rr(first_, idents_, fuse(base_, sig_, in_set, lam_), truth_)
        else:
            fused_rr = fused_rr_set
        v = {'base_none': list_rr([], idents, base, truth), 'base_pfx': list_rr(first, idents, base, truth)}
        for s in SIGNALS:
            for lam in args.lams:
                v[f'{s}@{lam}_none'] = fused_rr([], idents, base, sig[s], n_set, lam, truth)
                v[f'{s}@{lam}_pfx'] = fused_rr(first, idents, base, sig[s], n_set, lam, truth)
        set_mask = np.arange(len(g)) < n_set
        for s in SLOT_SIGNALS:                                 # rows without a prediction keep their base position
            for lam in args.lams:
                seq = [idents[i] for i in fuse_slots(base, sig[s], set_mask, lam)]
                v[f'{s}+slot@{lam}_none'] = list_rr([], seq, -np.arange(len(seq), dtype=float), truth)
        t_rows = np.flatnonzero(is_truth[:n_set])
        t_state = ('covered' if t_cov else 'not in the fetched set' if not t_in_set
                   else f'no prediction ({int(status[t_rows].max())})')
        cov = np.isfinite(sig['ent01'][:n_set])
        if t_cov:                                              # channel strength among the candidates with a prediction
            idx = np.flatnonzero(cov)
            sub = [idents[i] for i in idx]
            v['alone_base'] = list_rr([], sub, base[idx], truth)
            for s in SIGNALS:
                v[f'alone_{s}'] = list_rr([], sub, sig[s][idx], truth)
        rr[key], cluster[key] = v, truth or key
        ces = [c for q in sp['collision_energy_ev'] for c in np.atleast_1d(q if q is not None else np.nan)]
        info[key] = {'n_set': n_set, 'covered': int(cov.sum()), 'truth_in_set': t_in_set, 'truth_covered': t_cov,
                     'nist_403': int((status[nongen] == 403).sum()),
                     'tags': {**molecule_tags(sp['instrument_type'].tolist(), sp['adduct'].tolist(), ces),
                              'truth': t_state}}
        rows.append(pd.DataFrame({'seed': seed, 'molecule_id': mid, 'smiles': [smiles[i] for i in nongen],
                                  **{s: sig[s][nongen] for s in SIGNALS}, 'status': status[nongen]}))
    if not rr:
        sys.exit('no fully fetched molecule yet')
    pd.concat(rows, ignore_index=True).to_parquet(out / 'scores.parquet', index=False)
    keys = sorted(rr)
    tc = [k for k in keys if info[k]['truth_covered']]
    res = {'molecules': len(keys), 'truth_in_set': float(np.mean([info[k]['truth_in_set'] for k in keys])),
           'truth_covered': float(np.mean([info[k]['truth_covered'] for k in keys])),
           'candidates_covered': float(sum(info[k]['covered'] for k in keys) / sum(min(info[k]['n_set'], args.top) for k in keys)),
           'nist_403_per_molecule': float(np.mean([info[k]['nist_403'] for k in keys])), 'all': {}, 'truth_covered_only': {},
           'alone': {}}
    for name, ks in (('all', keys), ('truth_covered_only', tc)):
        if not ks:
            continue
        for base in ('none', 'pfx'):
            a = {k: rr[k][f'base_{base}'] for k in ks}
            res[name][f'base_{base}'] = float(np.mean(list(a.values())))
            for v in sorted(x for x in rr[ks[0]] if x.endswith('_' + base) and '@' in x):
                res[name][v] = {'mrr': float(np.mean([rr[k][v] for k in ks])),
                                **paired_bootstrap(a, {k: rr[k][v] for k in ks}, clusters=cluster)}
    if tc:
        res['alone'] = {v: float(np.mean([rr[k][v] for k in tc])) for v in ['alone_base'] + [f'alone_{s}' for s in SIGNALS]}
    groups = {}
    for k in keys:
        for t, val in info[k]['tags'].items():
            groups.setdefault(f'{t}={val}', []).append(k)
    if args.confirm_excluding:
        prev = pd.read_parquet(args.confirm_excluding, columns=['seed', 'molecule_id']).drop_duplicates()
        seen = {f'{s}:{m}' for s, m in zip(prev['seed'], prev['molecule_id'])}
        groups['confirmation (not used to choose the headline)'] = [k for k in keys if k not in seen]
        groups['selection (headline chosen here)'] = [k for k in keys if k in seen]
    res['headline'] = {}
    for head in (f'{h}_none' for h in args.headline):
        res['headline'][head] = {}
        for name, ks in sorted(groups.items()):
            if ks:
                a = {k: rr[k]['base_none'] for k in ks}
                b = {k: rr[k][head] for k in ks}
                res['headline'][head][name] = {'n': len(ks), 'base': float(np.mean(list(a.values()))),
                                               'mrr': float(np.mean(list(b.values()))),
                                               **paired_bootstrap(a, b, clusters=cluster)}
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    print(f'molecules {res["molecules"]}; truth in fused set {res["truth_in_set"]:.3f}; truth with prediction '
          f'{res["truth_covered"]:.3f}; candidates with prediction {res["candidates_covered"]:.3f}; '
          f'NIST-restricted per molecule {res["nist_403_per_molecule"]:.1f}')
    for name in ('all', 'truth_covered_only'):
        r = res[name]
        if not r:
            continue
        n = len(keys) if name == 'all' else len(tc)
        print(f'== {name} (n={n}): base none {r["base_none"]:.4f}  base pfx {r["base_pfx"]:.4f}')
        for v, x in r.items():
            if isinstance(x, dict) and v.endswith('_none'):
                print(f'   {v:<18} {x["mrr"]:.4f}  {x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}]')
    for head, by in res['headline'].items():
        print(f'== headline {head} by group')
        for name, x in by.items():
            print(f'   {name:<52} n={x["n"]:<4} {x["base"]:.4f} -> {x["mrr"]:.4f}  {x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}]')
    if res['alone']:
        print('channel alone, among candidates with a prediction (truth covered):', {k: round(v, 4) for k, v in res['alone'].items()})


if __name__ == '__main__':
    main()
