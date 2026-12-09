"""Audit of the provenance leak in `mass_err_ppm` (reports/lessons/mass_leak_2026-11-30.md).

Two same-formula candidates should have the same mass error, but their stored mono masses come from different
sources (casmi/candidates via scripts/build_candidates.py: train structures and COCONUT-only structures get
casmi.chem.formula_mass, PubChem structures the PubChem `mono` value; generated rows get formula_mass in
casmi.gen_rank.finish_rows; library-only rows get NaN), so the decimals of `mass_err_ppm` mark the provenance of
each row, and in the harness provenance marks the truth (train / COCONUT structures).

  schema      --paths <parquet> ...                                  columns / dtypes / a few rows
  sanitize    --topn <export dir> --out <new dir>                    export copy whose mass_err_ppm is one value per
                                                                     (molecule, formula), rounded to 0.01 ppm
  characterise --topn fam=dir ... --candidates <pool> --model-features <features.json> --out X.json
                                                                     leak detectors per class, provenance table,
                                                                     generic float-precision test of every feature
  importance  --models final=<dir> topn=<dir> --topn fam=dir ... --out X.json
                                                                     gain / split share of mass_err_ppm, thresholds
                                                                     near 0 and close threshold pairs (smoking gun)
  oof         --topn fam=dir ... --clean-topn fam=dir ... --np2 dir --np2-clean dir --model-features F --out X.json
                                                                     production OOF reproduced; permutation of the
                                                                     mass error inside formula groups; sanitised at
                                                                     scoring; clean retrain; np2 panel; v3.2
  visible     --labels <parquet> --test data/test.parquet --candidates <pool> --importance X.json --out Y.json
                                                                     mass errors of the visible test (real timsTOF)
  combine     --parts name=file ... --out X.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

MOL = ['variant', 'seed', 'molecule_id']
QUANTUM = 0.01
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}


# ------------------------------------------------------------------------------------------------ pure functions
def formula_groups(df: pd.DataFrame) -> np.ndarray:
    """Int id of the (variant, seed, molecule, formula) group of each row; -1 for rows without a formula or without
    a finite mass error (library-only rows)."""
    f = df['formula'].fillna('').astype(str)
    cols = [c for c in MOL if c in df.columns]
    key = pd.MultiIndex.from_arrays([df[c].to_numpy() for c in cols] + [f.to_numpy()])
    gid = pd.factorize(key)[0]
    ok = (f.to_numpy() != '') & np.isfinite(df['mass_err_ppm'].to_numpy(float))
    return np.where(ok, gid, -1)


def _group_median(x: np.ndarray, gid: np.ndarray) -> np.ndarray:
    out = np.full(len(x), np.nan)
    m = gid >= 0
    if m.any():
        out[m] = pd.Series(x[m]).groupby(gid[m]).transform('median').to_numpy()
    return out


def sanitize_mass_err(x, gid, quantum: float = QUANTUM) -> np.ndarray:
    """One value per formula group (its median) rounded to `quantum`; rows outside groups (gid -1) with a finite
    value are rounded on their own; NaN stays NaN. Same-formula rows become exactly equal."""
    x, gid = np.asarray(x, float), np.asarray(gid)
    dec = int(round(-np.log10(quantum)))
    if not np.isclose(10.0 ** -dec, quantum):
        raise ValueError(f'quantum must be a power of ten, got {quantum}')
    out = x.copy()
    m = gid >= 0
    med = _group_median(x, gid)
    out[m] = np.round(med[m], dec)
    o = ~m & np.isfinite(x)
    out[o] = np.round(x[o], dec)
    return out + 0.0                                      # -0.0 -> 0.0


def permute_in_groups(x, gid, rng) -> np.ndarray:
    """Values shuffled among the rows of each formula group (gid >= 0); other rows unchanged."""
    x, gid = np.asarray(x), np.asarray(gid)
    out = x.copy()
    idx = np.flatnonzero(gid >= 0)
    g = gid[idx]
    src = idx[np.lexsort((rng.random(len(idx)), g))]
    dst = idx[np.lexsort((np.arange(len(idx)), g))]
    out[dst] = x[src]
    return out


def group_deviation(x, gid) -> np.ndarray:
    """x - median of its formula group (NaN outside groups)."""
    x = np.asarray(x, float)
    return x - _group_median(x, np.asarray(gid))


def minority(x, gid) -> np.ndarray:
    """1 when fewer than half of the row's formula group share its exact value, else 0 (NaN outside groups)."""
    x, gid = np.asarray(x, float), np.asarray(gid)
    out = np.full(len(x), np.nan)
    m = gid >= 0
    if m.any():
        s = pd.DataFrame({'g': gid[m], 'v': x[m]})
        size = s.groupby('g')['v'].transform('size').to_numpy()
        same = s.groupby(['g', 'v'])['v'].transform('size').to_numpy()
        out[m] = (same < size / 2).astype(float)
    return out


def tiny_deviation(x, gid, rel: float = 1e-6) -> np.ndarray:
    """1 when the row differs from its formula-group median by a non-zero amount <= rel * max(1, |median|): the
    float-precision signature of provenance; NaN outside groups or for non-finite values."""
    x, gid = np.asarray(x, float), np.asarray(gid)
    med = _group_median(x, gid)
    d = np.abs(x - med)
    out = ((d > 0) & (d <= rel * np.maximum(1.0, np.abs(med)))).astype(float)
    out[~np.isfinite(d)] = np.nan
    return out


def auc(score, label) -> float:
    """Rank AUC of `score` for label 1 (ties count 1/2); NaN scores dropped; NaN without both labels."""
    s, y = np.asarray(score, float), np.asarray(label).astype(int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = pd.Series(s).rank(method='average').to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def straddle_counts(thresholds, lo, hi) -> np.ndarray:
    """For each threshold t, the number of intervals [lo, hi] with lo <= t < hi (a LightGBM split x <= t puts the
    interval's minimum and maximum on different sides)."""
    lo_s, hi_s = np.sort(np.asarray(lo, float)), np.sort(np.asarray(hi, float))
    t = np.asarray(thresholds, float)
    return np.searchsorted(lo_s, t, 'right') - np.searchsorted(hi_s, t, 'right')


def threshold_bins(t, gain, edges=(0.001, 0.01, 0.1, 1.0)) -> dict:
    """Splits and gain by |threshold| band: abs<e0, e0<=abs<e1, ..., abs>=e_last."""
    a, gain = np.abs(np.asarray(t, float)), np.asarray(gain, float)
    out, lo = {}, 0.0
    for e in edges:
        m = (a >= lo) & (a < e)
        out[f'abs<{e:g}'] = {'n': int(m.sum()), 'gain': float(gain[m].sum())}
        lo = e
    m = a >= lo
    out[f'abs>={lo:g}'] = {'n': int(m.sum()), 'gain': float(gain[m].sum())}
    return out


def close_pairs(t, gain, gap: float = QUANTUM) -> dict:
    """Consecutive distinct thresholds closer than `gap`: a model carving bins narrower than `gap`. Gain of the
    splits that take part in such a pair."""
    t, gain = np.asarray(t, float), np.asarray(gain, float)
    u = np.unique(t)
    d = np.diff(u)
    close = d < gap
    members = set(u[:-1][close]) | set(u[1:][close])
    m = np.isin(t, list(members))
    return {'n_pairs': int(close.sum()), 'n_splits_in_pairs': int(m.sum()), 'gain_in_pairs': float(gain[m].sum()),
            'pairs_examples': [[float(a), float(b)] for a, b in zip(u[:-1][close][:20], u[1:][close][:20])]}


def leader_changes(df: pd.DataFrame, key: str, s1: str, s2: str) -> dict:
    """{molecule key: whether the top identity by s1 differs from the top identity by s2}."""
    out = {}
    for k, g in df.groupby(key, sort=False):
        a = g['ident'].iat[int(np.argmax(g[s1].to_numpy(float)))]
        b = g['ident'].iat[int(np.argmax(g[s2].to_numpy(float)))]
        out[k] = bool(a != b)
    return out


# ------------------------------------------------------------------------------------------------------- helpers
def _q(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {f'p{int(round(q * 100)):02d}': float(np.quantile(x, q)) for q in qs} if len(x) else {}


def _load(specs):
    from ltr_union_cv import load
    return load(specs)


def _row_kind(df: pd.DataFrame) -> np.ndarray:
    gen = df['is_generated'].fillna(0).to_numpy(float) > 0
    pool = (df['in_pool'].fillna(0).to_numpy(float) > 0) & ~gen
    return np.where(gen, 'generated', np.where(pool, 'pool', 'library_only'))


def _provenance(df: pd.DataFrame, candidates: str) -> pd.DataFrame:
    """For pool rows: in_train / in_coconut / n_sid of the pool row (joined by SMILES) and the origin of its mono
    mass: 'formula' when it equals casmi.chem.formula_mass of its formula (train and COCONUT-only structures),
    'pubchem' otherwise. Analysis only: in_train is never a feature."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    from casmi.chem import formula_mass
    pool_smiles = pd.unique(df.loc[_row_kind(df) == 'pool', 'smiles'])
    t = ds.dataset(candidates).to_table(columns=['smiles', 'formula', 'mono_mass', 'n_sid', 'in_coconut', 'in_train'],
                                        filter=pc.field('smiles').isin(pa_array(pool_smiles)))
    c = t.to_pandas().drop_duplicates('smiles')
    fm = {f: formula_mass(f) for f in c['formula'].unique()}
    c['fm'] = c['formula'].map(fm).astype(float)
    c['origin'] = np.where(np.abs(c['mono_mass'] - c['fm']) < 1e-7, 'formula', 'pubchem')
    print(f'provenance: {len(c)} of {len(pool_smiles)} pool SMILES found in the candidate pool', flush=True)
    return c[['smiles', 'origin', 'in_train', 'in_coconut', 'n_sid', 'mono_mass', 'fm']].rename(
        columns={'in_coconut': 'pool_in_coconut'})


def pa_array(values):
    import pyarrow as pa
    return pa.array(list(values), type=pa.string())


# --------------------------------------------------------------------------------------------------- sanitize
def cmd_sanitize(a):
    src, out = Path(a.topn), Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    cands = pd.read_parquet(src / 'cands.parquet')
    df = cands.assign(variant='x')
    gid = formula_groups(df)
    new = sanitize_mass_err(cands['mass_err_ppm'].to_numpy(float), gid)
    old = cands['mass_err_ppm'].to_numpy(float)
    changed = int((~np.isclose(new, old, rtol=0, atol=0, equal_nan=True)).sum())
    cands['mass_err_ppm'] = new
    out.mkdir(parents=True)
    cands.to_parquet(out / 'cands.parquet', index=False)
    pd.read_parquet(src / 'molecules.parquet').to_parquet(out / 'molecules.parquet', index=False)
    meta = {'source': str(src), 'quantum': QUANTUM, 'rows': int(len(cands)), 'changed_rows': changed,
            'rule': 'mass_err_ppm := round(median over (seed, molecule_id, formula), 0.01); no formula: rounded; NaN kept'}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(json.dumps(meta), flush=True)


# ------------------------------------------------------------------------------------------------ characterise
DETECTORS = ['dev_nonzero', 'abs_dev', 'signed_dev', 'minority', 'abs_err_lt_0.001', 'neg_abs_err', 'resid_0.01']


def detector_scores(e: np.ndarray, gid: np.ndarray) -> dict:
    d = group_deviation(e, gid)
    return {'dev_nonzero': (np.abs(d) > 1e-9).astype(float), 'abs_dev': np.abs(d), 'signed_dev': d,
            'minority': minority(e, gid), 'abs_err_lt_0.001': (np.abs(e) < 0.001).astype(float),
            'neg_abs_err': -np.abs(e), 'resid_0.01': np.abs(e - np.round(e, 2))}


def cmd_characterise(a):
    df = _load(a.topn)
    feats = [f for f in json.loads(Path(a.model_features).read_text())['features'] if f in df.columns]
    df['kind'] = _row_kind(df)
    prov = _provenance(df, a.candidates) if a.candidates else None
    if prov is not None:
        df = df.merge(prov, on='smiles', how='left', sort=False)
        k = df['kind'].to_numpy(object)
        o, tr, co = df['origin'].fillna('?').to_numpy(), df['in_train'].fillna(False).to_numpy(bool), \
            df['pool_in_coconut'].fillna(False).to_numpy(bool)
        df['prov'] = np.where(k != 'pool', k, np.where(o == 'pubchem', 'pool_pubchem_mass',
                              np.where(tr, 'pool_formula_mass_train', np.where(co, 'pool_formula_mass_coconut_only',
                                                                               'pool_formula_mass_other'))))
    else:
        df['prov'] = df['kind']
    gid = formula_groups(df)
    size = pd.Series(gid).map(pd.Series(gid[gid >= 0]).value_counts()).fillna(0).to_numpy()
    in_grp = (gid >= 0) & (size >= 2)
    e = df['mass_err_ppm'].to_numpy(float)
    y = df['is_truth'].to_numpy(bool)
    det = detector_scores(e, gid)
    d = det['signed_dev']
    res = {'topn': a.topn, 'rows': int(len(df)), 'by_class': {}}
    for c, idx in df.groupby('cname', sort=True).indices.items():
        sel = idx[in_grp[idx]]
        yt = y[sel]
        r = {'molecules': int(df.iloc[idx][MOL].drop_duplicates().shape[0]),
             'truth_rows': int(y[idx].sum()), 'truth_rows_in_same_formula_groups': int(yt.sum()),
             'rows_in_same_formula_groups': int(len(sel))}
        ad = np.abs(d[sel])
        for role, m in (('truth', yt), ('other', ~yt)):
            r[f'{role}_share_dev_exact_zero'] = float(np.mean(ad[m] == 0)) if m.any() else None
            r[f'{role}_share_dev_nonzero'] = float(np.mean(ad[m] > 1e-9)) if m.any() else None
            r[f'{role}_abs_dev_nonzero_q'] = _q(ad[m][ad[m] > 1e-9])
            r[f'{role}_minority_share'] = float(np.nanmean(det['minority'][sel][m])) if m.any() else None
        r['auc'] = {k: auc(v[sel], yt) for k, v in det.items()}
        # absolute mass error of the truth (all truth rows with a finite error) vs the other rows of its molecule
        ti = idx[y[idx] & np.isfinite(e[idx])]
        r['truth_abs_err_q'] = _q(np.abs(e[ti]), (0.05, 0.25, 0.5, 0.75, 0.95))
        r['truth_share_abs_err_lt'] = {str(t): float(np.mean(np.abs(e[ti]) < t)) for t in (0.001, 0.01, 0.1, 1.0)} \
            if len(ti) else {}
        oi = idx[~y[idx] & np.isfinite(e[idx])]
        r['other_share_abs_err_lt'] = {str(t): float(np.mean(np.abs(e[oi]) < t)) for t in (0.001, 0.01, 0.1, 1.0)}
        # provenance: truth / other rows by kind, and the share with a non-zero within-formula deviation
        sub = pd.DataFrame({'prov': df['prov'].to_numpy()[sel], 'truth': yt, 'nz': ad > 1e-9})
        r['provenance'] = {p: {'truth': int(g['truth'].sum()), 'other': int((~g['truth']).sum()),
                               'truth_dev_nonzero': float(g.loc[g['truth'], 'nz'].mean()) if g['truth'].any() else None,
                               'other_dev_nonzero': float(g.loc[~g['truth'], 'nz'].mean()) if (~g['truth']).any() else None}
                           for p, g in sub.groupby('prov')}
        r['truth_prov_all_rows'] = {k: int(v) for k, v in df['prov'].iloc[idx][y[idx]].value_counts().items()}
        res['by_class'][c] = r
        print(f'{c:<10} truth in groups {int(yt.sum()):>5}  dev!=0 truth {r["truth_share_dev_nonzero"]} other '
              f'{r["other_share_dev_nonzero"]}  AUC ' + ' '.join(f'{k} {v:.3f}' for k, v in r['auc'].items()),
              flush=True)
    # generic float-precision test for every numeric model feature
    gen = {}
    for f in feats:
        x = df[f].to_numpy(float)
        tiny = tiny_deviation(x, gid)
        nz = (np.abs(group_deviation(x, gid)) > 0).astype(float)
        nz[~np.isfinite(x)] = np.nan
        gen[f] = {}
        for c, idx in df.groupby('cname', sort=True).indices.items():
            sel = idx[in_grp[idx]]
            yt = y[sel]
            gen[f][c] = {'auc_tiny_dev': auc(tiny[sel], yt), 'auc_dev_nonzero': auc(nz[sel], yt),
                         'truth_tiny_share': float(np.nanmean(tiny[sel][yt])) if yt.any() else None,
                         'other_tiny_share': float(np.nanmean(tiny[sel][~yt]))}
        worst = max((abs(v['auc_tiny_dev'] - 0.5) for v in gen[f].values() if np.isfinite(v['auc_tiny_dev'])),
                    default=float('nan'))
        print(f'generic {f:<20} max |AUC_tiny - 0.5| {worst:.3f}', flush=True)
    res['generic'] = gen
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, default=float))


# --------------------------------------------------------------------------------------------------- importance
def model_splits(model_dir: str, feature: str = 'mass_err_ppm'):
    import lightgbm as lgb
    b = lgb.Booster(model_file=str(Path(model_dir) / 'model.txt'))
    names = b.feature_name()
    gain = dict(zip(names, b.feature_importance('gain')))
    split = dict(zip(names, b.feature_importance('split')))
    tg, ts = sum(gain.values()), sum(split.values())
    rank = sorted(names, key=lambda n: -gain[n])
    t = b.trees_to_dataframe()
    s = t[t['split_feature'] == feature]
    return b, {'features': len(names), 'gain_share': float(gain.get(feature, 0) / tg), 'split_share':
               float(split.get(feature, 0) / ts), 'n_splits': int(split.get(feature, 0)),
               'gain_rank': rank.index(feature) + 1 if feature in rank else None,
               'top10_gain': [[n, float(gain[n] / tg)] for n in rank[:10]]}, s


def cmd_importance(a):
    df = _load(a.topn) if a.topn else None
    res = {}
    if df is not None:
        gid = formula_groups(df)
        e = df['mass_err_ppm'].to_numpy(float)
        g = pd.DataFrame({'g': gid[gid >= 0], 'e': e[gid >= 0]}).groupby('g')['e'].agg(['min', 'max', 'size'])
        g = g[g['size'] >= 2]
        tiny = g[(g['max'] > g['min']) & (g['max'] - g['min'] < QUANTUM)]
        res['formula_groups'] = {'n_ge2': int(len(g)), 'n_mixed_values': int((g['max'] > g['min']).sum()),
                                 'n_mixed_range_lt_0.01': int(len(tiny)), 'range_q': _q((g['max'] - g['min'])[g['max'] > g['min']])}
    for spec in a.models:
        name, _, d = spec.partition('=')
        _, info, s = model_splits(d)
        thr, gain = s['threshold'].to_numpy(float), s['split_gain'].to_numpy(float)
        info['threshold_bins'] = threshold_bins(thr, gain)
        info['close_pairs_lt_0.01'] = close_pairs(thr, gain)
        near = s[np.abs(thr) < QUANTUM].sort_values('split_gain', ascending=False)
        info['near_zero_splits'] = near[['tree_index', 'threshold', 'split_gain', 'count']].head(40).to_dict('records')
        info['threshold_q'] = _q(thr, (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99))
        info['total_gain_mass_err'] = float(gain.sum())
        if df is not None:
            sc = straddle_counts(thr, tiny['min'].to_numpy(), tiny['max'].to_numpy())
            info['straddle_tiny_groups'] = {'splits_straddling_any': int((sc > 0).sum()),
                                            'gain_of_straddling': float(gain[sc > 0].sum()),
                                            'mean_groups_per_split': float(sc.mean()) if len(sc) else 0.0,
                                            'max_groups': int(sc.max()) if len(sc) else 0}
        res[name] = info
        print(f'{name}: mass_err_ppm gain share {info["gain_share"]:.4f} (rank {info["gain_rank"]}), split share '
              f'{info["split_share"]:.4f}, {info["n_splits"]} splits; bins {info["threshold_bins"]}; close pairs '
              f'{info["close_pairs_lt_0.01"]["n_pairs"]}', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, default=float))


# ---------------------------------------------------------------------------------------------------------- oof
def per_molecule_rr(df: pd.DataFrame, cols) -> pd.DataFrame:
    from ltr_offline_cv import list_rr
    rows = []
    for (fam, seed, mid), g in df.groupby(MOL, sort=False):
        ids, truth = g['ident'].tolist(), g['truth'].iat[0]
        r = {'key': f'{fam}:{seed}:{mid}', 'cname': g['cname'].iat[0], 'truth': truth}
        for c in cols:
            r[c] = list_rr([], ids, g[c].to_numpy(float), truth)
        rows.append(r)
    return pd.DataFrame(rows)


def compare(per: pd.DataFrame, ref: str, cols, weights=W_V32) -> dict:
    from casmi.lbstats import class_weighted_bootstrap, weighted_score
    from casmi.validation import paired_bootstrap
    keys = per['key'].tolist()
    cls_of = dict(zip(keys, per['cname']))
    cluster = {k: (t if isinstance(t, str) else k) for k, t in zip(keys, per['truth'])}
    out = {'mrr': {}, 'vs_' + ref: {}}
    for c in [ref] + list(cols):
        out['mrr'][c] = {cn: float(g[c].mean()) for cn, g in per.groupby('cname')}
        out['mrr'][c]['all'] = float(per[c].mean())
        if weights:
            out['mrr'][c]['v32'] = weighted_score(dict(zip(keys, per[c])), cls_of, weights)
    for c in cols:
        a, b = dict(zip(keys, per[ref])), dict(zip(keys, per[c]))
        r = {}
        for cn, g in per.groupby('cname'):
            ks = set(g['key'])
            r[cn] = paired_bootstrap({k: a[k] for k in ks}, {k: b[k] for k in ks}, clusters=cluster)
        r['all'] = paired_bootstrap(a, b, clusters=cluster)
        if weights:
            r['v32'] = class_weighted_bootstrap(a, b, cls_of, weights, clusters=cluster)
        out['vs_' + ref][c] = r
    return out


def cmd_oof(a):
    from casmi.ltr import LTR_PARAMS, group_kfold, train_lambdarank
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    df = _load(a.topn)
    feats = [f for f in json.loads(Path(a.model_features).read_text())['features'] if f in df.columns]
    jm = feats.index('mass_err_ppm')
    truth_key = df['truth'].fillna('?').to_numpy()
    fold = group_kfold(truth_key, 5, 0)
    gid = formula_groups(df)
    clean = _load(a.clean_topn)
    if not ((clean['smiles'].to_numpy() == df['smiles'].to_numpy()).all()
            and (clean['molecule_id'].to_numpy() == df['molecule_id'].to_numpy()).all()):
        sys.exit('clean exports are not row-aligned with the raw ones')
    e_raw = df['mass_err_ppm'].to_numpy(float)
    e_clean = clean['mass_err_ppm'].to_numpy(float)
    chk = sanitize_mass_err(e_raw, gid)
    res = {'features': len(feats), 'rounds': a.rounds, 'params': {k: str(v) for k, v in LTR_PARAMS.items()},
           'clean_rows_changed': int((~np.isclose(e_clean, e_raw, rtol=0, atol=0, equal_nan=True)).sum()),
           'clean_matches_concat_sanitize': bool(np.allclose(chk, e_clean, rtol=0, atol=1e-12, equal_nan=True))}
    print(res, flush=True)
    rng = np.random.default_rng(12345)
    np2 = _load([f'np2={a.np2}']) if a.np2 else None
    np2c = _load([f'np2={a.np2_clean}']) if a.np2_clean else None
    if np2 is not None:
        tfold = dict(zip(truth_key, fold))
        nk = np2['truth'].fillna('?').to_numpy()
        nfold = np.array([tfold.get(t, -1) for t in nk])
        res['np2_truth_in_training_identities'] = float(np.mean(nfold >= 0))
        ngid = formula_groups(np2)
        nraw = np2[feats].to_numpy(float)
        ncl = np2c[feats].to_numpy(float)
        for c in ['np_raw', 'np_perm', 'np_san', 'np_clean']:
            np2[c] = 0.0
        acc = {c: np.zeros(len(np2)) for c in ['np_raw', 'np_perm', 'np_san', 'np_clean']}
    for c in ['raw', 'perm1', 'perm2', 'perm3', 'san', 'clean']:
        df[c] = np.nan
    for f in range(5):
        tr, te = fold != f, fold == f
        xte = df.loc[te, feats].to_numpy(float)
        bp = train_lambdarank(df[tr], feats, params=LTR_PARAMS, seed=0, num_threads=a.threads, es_key=truth_key[tr],
                              num_rounds=a.rounds)
        df.loc[te, 'raw'] = bp.predict(xte, num_threads=a.threads)
        for i in (1, 2, 3):
            xp = xte.copy()
            xp[:, jm] = permute_in_groups(xte[:, jm], gid[te], rng)
            df.loc[te, f'perm{i}'] = bp.predict(xp, num_threads=a.threads)
        xs = xte.copy()
        xs[:, jm] = e_clean[te]
        df.loc[te, 'san'] = bp.predict(xs, num_threads=a.threads)
        bc = train_lambdarank(clean[tr], feats, params=LTR_PARAMS, seed=0, num_threads=a.threads,
                              es_key=truth_key[tr], num_rounds=a.rounds)
        df.loc[te, 'clean'] = bc.predict(clean.loc[te, feats].to_numpy(float), num_threads=a.threads)
        if np2 is not None:
            use = (nfold == f) | ((nfold < 0) & (f == 0))      # unseen identities: the fold-0 models
            if use.any():
                xr = nraw[use]
                acc['np_raw'][use] = bp.predict(xr, num_threads=a.threads)
                xp = xr.copy()
                xp[:, jm] = permute_in_groups(xr[:, jm], ngid[use], rng)
                acc['np_perm'][use] = bp.predict(xp, num_threads=a.threads)
                xs = xr.copy()
                xs[:, jm] = ncl[use][:, jm]
                acc['np_san'][use] = bp.predict(xs, num_threads=a.threads)
                acc['np_clean'][use] = bc.predict(ncl[use], num_threads=a.threads)
        print(f'  fold {f}: {int(tr.sum())} train rows', flush=True)
    if a.oof_ref:
        ref = pd.read_parquet(a.oof_ref, columns=['variant', 'molecule_id', 'smiles', 'cv'])
        aligned = (ref['smiles'].to_numpy() == df['smiles'].to_numpy()).all()
        res['reproduction'] = {'aligned': bool(aligned), 'max_abs_diff_cv': float(np.nanmax(np.abs(
            ref['cv'].to_numpy(float) - df['raw'].to_numpy(float)))) if aligned else None}
        print('reproduction', res['reproduction'], flush=True)
    cols = ['perm1', 'perm2', 'perm3', 'san', 'clean']
    per = per_molecule_rr(df, ['raw'] + cols)
    per['perm'] = per[['perm1', 'perm2', 'perm3']].mean(1)
    res['harness'] = compare(per, 'raw', ['perm', 'san', 'clean'])
    lc = leader_changes(df.assign(k=df['variant'] + ':' + df['seed'].astype(str) + ':' + df['molecule_id']),
                        'k', 'raw', 'clean')
    per['leader_changed'] = per['key'].map(lc)
    res['harness']['leader_changes_clean_vs_raw'] = {cn: int(g['leader_changed'].sum())
                                                     for cn, g in per.groupby('cname')}
    if np2 is not None:
        for c, v in acc.items():
            np2[c] = v
        pn = per_molecule_rr(np2, list(acc))
        res['np2'] = compare(pn, 'np_raw', ['np_perm', 'np_san', 'np_clean'], weights={})
        res['np2']['n'] = int(len(pn))
        res['np2']['leader_changes_clean_vs_raw'] = int(sum(leader_changes(
            np2.assign(k=np2['seed'].astype(str) + ':' + np2['molecule_id']), 'k', 'np_raw', 'np_clean').values()))
        pn.to_parquet(out.with_name(out.stem + '_np2_per_molecule.parquet'), index=False)
    per.to_parquet(out.with_name(out.stem + '_per_molecule.parquet'), index=False)
    if a.dump_scores:
        df[MOL + ['cname', 'ident', 'smiles', 'is_truth', 'truth', 'raw', 'clean', 'san', 'mass_err_ppm']].to_parquet(
            a.dump_scores, index=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, default=float))
    h = res['harness']
    for c in ['perm', 'san', 'clean']:
        print(f'== {c} vs raw', flush=True)
        for cn, r in h['vs_raw'][c].items():
            print(f'  {cn:<10} raw {h["mrr"]["raw"].get(cn, float("nan")):.4f} {c} {h["mrr"][c].get(cn, float("nan")):.4f}'
                  f'  {r["diff"]:+.4f} [{r["lo"]:+.4f}, {r["hi"]:+.4f}]', flush=True)
    if np2 is not None:
        for c in ['np_perm', 'np_san', 'np_clean']:
            print(f'np2 {c}: {res["np2"]["vs_np_raw"][c]}', flush=True)


# ------------------------------------------------------------------------------------------------------ visible
def cmd_visible(a):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.candidates import CandidateIndex
    from casmi.chem import formula_mass
    from casmi.metric import std_ik14
    from casmi.ranker import _pool, molecule_mass
    lab = pd.read_parquet(a.labels).drop_duplicates('molecule_id').set_index('molecule_id')['smiles']
    test = pd.read_parquet(a.test)
    idx = CandidateIndex(a.candidates)
    imp = json.loads(Path(a.importance).read_text()) if a.importance else {}
    fm_cache = {}

    def fmass(f):
        if f not in fm_cache:
            fm_cache[f] = formula_mass(f)
        return fm_cache[f]

    rows, groups = [], []
    for mid, g in test.groupby('molecule_id', sort=False):
        if mid not in lab.index:
            continue
        mass = molecule_mass(g)
        pool = _pool(idx, mass, None)
        e = (pool['mono_mass'].to_numpy(float) - mass) / mass * 1e6
        fm = pool['formula'].map(fmass).astype(float).to_numpy()
        origin = np.where(np.abs(pool['mono_mass'].to_numpy(float) - fm) < 1e-7, 'formula', 'pubchem')
        mol = Chem.MolFromSmiles(lab[mid])
        tf = CalcMolFormula(mol) if mol is not None else None
        tfm = fmass(tf) if tf else None
        tik = std_ik14(lab[mid])
        in_pool = bool((pool['ik14'] == tik).any())
        p = pd.DataFrame({'f': pool['formula'].to_numpy(), 'e': e, 'o': origin, 'tr': pool['in_train'].to_numpy(bool)})
        for f, gg in p.groupby('f'):
            if len(gg) >= 2:
                groups.append({'mid': mid, 'size': len(gg), 'lo': gg['e'].min(), 'hi': gg['e'].max(),
                               'mixed': gg['o'].nunique() > 1, 'truth_formula': f == tf})
        tpos = np.flatnonzero(pool['ik14'].to_numpy() == tik)
        rows.append({'mid': mid, 'mass': mass, 'n_pool': len(pool), 'truth_in_pool': in_pool,
                     'truth_formula_err_ppm': (tfm - mass) / mass * 1e6 if tfm else np.nan,
                     'truth_origin': origin[tpos[0]] if len(tpos) else None,
                     'truth_in_train': bool(pool['in_train'].iat[tpos[0]]) if len(tpos) else None,
                     'n_same_formula_as_truth': int((pool['formula'] == tf).sum()),
                     'same_formula_mixed_origin': bool(len(set(origin[pool['formula'].to_numpy() == tf])) > 1)})
    r = pd.DataFrame(rows)
    gr = pd.DataFrame(groups)
    res = {'molecules': int(len(r)), 'truth_in_pool': int(r['truth_in_pool'].sum()),
           'truth_abs_err_q': _q(np.abs(r['truth_formula_err_ppm'])),
           'truth_share_abs_err_lt': {str(t): float(np.mean(np.abs(r['truth_formula_err_ppm']) < t))
                                      for t in (0.001, 0.01, 0.1, 1.0, 3.0, 5.0)},
           'truth_signed_err_q': _q(r['truth_formula_err_ppm']),
           'truth_origin': {str(k): int(v) for k, v in r['truth_origin'].value_counts(dropna=False).items()},
           'truth_in_train': {str(k): int(v) for k, v in r['truth_in_train'].value_counts(dropna=False).items()},
           'same_formula_groups': int(len(gr)), 'same_formula_groups_mixed_origin': int(gr['mixed'].sum()) if len(gr) else 0,
           'truth_formula_groups_mixed_origin': int(r['same_formula_mixed_origin'].sum())}
    if len(gr) and imp:
        mixed = gr[gr['mixed'] & (gr['hi'] > gr['lo'])]
        res['split_firing'] = {}
        for name in ('final', 'topn'):
            if name not in imp:
                continue
            near = [s['threshold'] for s in imp[name].get('near_zero_splits', [])]
            res['split_firing'][name] = {
                'near_zero_thresholds': len(near),
                'mixed_groups_straddled_by_any_near_zero': int(sum(
                    ((mixed['lo'] <= t) & (t < mixed['hi'])).any() for t in near)) if near else 0,
                'mixed_groups_with_range_containing_0': int(((mixed['lo'] <= 0) & (0 < mixed['hi'])).sum())}
    print(json.dumps(res, indent=1, default=float), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, default=float))
    r.to_parquet(Path(a.out).with_suffix('.parquet'), index=False)


def cmd_seednoise(a):
    """Retrain-noise reference: the production OOF ranker on the RAW exports with only the LightGBM seed changed
    (same folds, rounds, features), paired against the raw / clean columns of an `oof` per-molecule parquet."""
    from casmi.ltr import LTR_PARAMS, group_kfold, train_lambdarank
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    df = _load(a.topn)
    feats = [f for f in json.loads(Path(a.model_features).read_text())['features'] if f in df.columns]
    truth_key = df['truth'].fillna('?').to_numpy()
    fold = group_kfold(truth_key, 5, 0)
    params = dict(LTR_PARAMS, seed=a.model_seed)
    df['seedn'] = np.nan
    for f in range(5):
        tr, te = fold != f, fold == f
        b = train_lambdarank(df[tr], feats, params=params, seed=a.model_seed, num_threads=a.threads,
                             es_key=truth_key[tr], num_rounds=a.rounds)
        df.loc[te, 'seedn'] = b.predict(df.loc[te, feats].to_numpy(float), num_threads=a.threads)
        print(f'  fold {f}', flush=True)
    per = per_molecule_rr(df, ['seedn']).merge(pd.read_parquet(a.per_molecule)[['key', 'raw', 'clean']], on='key')
    lc = leader_changes(df.assign(k=df['variant'] + ':' + df['seed'].astype(str) + ':' + df['molecule_id'],
                                  raw=pd.read_parquet(a.scores, columns=['raw'])['raw'].to_numpy()), 'k', 'raw', 'seedn')
    per['leader_changed'] = per['key'].map(lc)
    res = {'model_seed': a.model_seed, 'seed_vs_raw': compare(per, 'raw', ['seedn']),
           'clean_vs_seed': compare(per, 'seedn', ['clean']),
           'leader_changes_seed_vs_raw': {cn: int(g['leader_changed'].sum()) for cn, g in per.groupby('cname')}}
    out.write_text(json.dumps(res, default=float))
    for name, ref, col in (('seed_vs_raw', 'raw', 'seedn'), ('clean_vs_seed', 'seedn', 'clean')):
        print(f'== {name}', flush=True)
        for cn, r in res[name]['vs_' + ref][col].items():
            print(f'  {cn:<10} {r["diff"]:+.4f} [{r["lo"]:+.4f}, {r["hi"]:+.4f}]', flush=True)
    print('leader changes seed vs raw', res['leader_changes_seed_vs_raw'], flush=True)


def cmd_rrcompare(a):
    """Two ltr_union_cv.py outputs (their per-molecule 'rr'): per-class and v3.2 paired bootstrap (b - a), clusters
    by truth identity taken from --oof (variant, seed, molecule_id, truth)."""
    ra = json.loads(Path(a.a).read_text())['rr']
    rb = json.loads(Path(a.b).read_text())['rr']
    o = pd.read_parquet(a.oof, columns=MOL + ['cname', 'truth']).drop_duplicates(MOL)
    o['key'] = o['variant'] + ':' + o['seed'].astype(str) + ':' + o['molecule_id']
    per = o[o['key'].isin(set(ra) & set(rb))][['key', 'cname', 'truth']].copy()
    per['a'], per['b'] = per['key'].map(ra), per['key'].map(rb)
    res = compare(per, 'a', ['b'])
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    out.write_text(json.dumps({'a': a.a, 'b': a.b, **res}, default=float))
    for cn, r in res['vs_a']['b'].items():
        print(f'  {cn:<10} a {res["mrr"]["a"].get(cn, float("nan")):.4f} b {res["mrr"]["b"].get(cn, float("nan")):.4f}'
              f'  {r["diff"]:+.4f} [{r["lo"]:+.4f}, {r["hi"]:+.4f}]', flush=True)


# ------------------------------------------------------------------------------------------------------ combine
def cmd_combine(a):
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    res = {'job': a.job}
    for spec in a.parts:
        name, _, p = spec.partition('=')
        res[name] = json.loads(Path(p).read_text()) if Path(p).is_file() else {'missing': p}
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f'wrote {out}', flush=True)


def cmd_schema(a):
    import pyarrow.parquet as pq
    for p in a.paths:
        f = pq.ParquetFile(p)
        print(f'== {p}: {f.metadata.num_rows} rows')
        print(f.schema_arrow)
        print(f.read_row_group(0).slice(0, 3).to_pandas().T.to_string()[:4000])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('schema')
    s.add_argument('--paths', nargs='+', required=True)
    s = sub.add_parser('sanitize')
    s.add_argument('--topn', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('characterise')
    s.add_argument('--topn', nargs='+', required=True)
    s.add_argument('--candidates', default=None)
    s.add_argument('--model-features', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('importance')
    s.add_argument('--models', nargs='+', required=True)
    s.add_argument('--topn', nargs='*', default=[])
    s.add_argument('--out', required=True)
    s = sub.add_parser('oof')
    s.add_argument('--topn', nargs='+', required=True)
    s.add_argument('--clean-topn', nargs='+', required=True)
    s.add_argument('--np2', default=None)
    s.add_argument('--np2-clean', default=None)
    s.add_argument('--model-features', required=True)
    s.add_argument('--rounds', type=int, default=500)
    s.add_argument('--threads', type=int, default=32)
    s.add_argument('--oof-ref', default=None)
    s.add_argument('--dump-scores', default=None)
    s.add_argument('--out', required=True)
    s = sub.add_parser('visible')
    s.add_argument('--labels', required=True)
    s.add_argument('--test', default='data/test.parquet')
    s.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    s.add_argument('--importance', default=None)
    s.add_argument('--out', required=True)
    s = sub.add_parser('seednoise')
    s.add_argument('--topn', nargs='+', required=True)
    s.add_argument('--model-features', required=True)
    s.add_argument('--model-seed', type=int, default=1)
    s.add_argument('--rounds', type=int, default=500)
    s.add_argument('--threads', type=int, default=32)
    s.add_argument('--per-molecule', required=True)
    s.add_argument('--scores', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('rrcompare')
    s.add_argument('--a', required=True)
    s.add_argument('--b', required=True)
    s.add_argument('--oof', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('combine')
    s.add_argument('--job', default='')
    s.add_argument('--parts', nargs='+', required=True)
    s.add_argument('--out', required=True)
    a = ap.parse_args()
    {'schema': cmd_schema, 'sanitize': cmd_sanitize, 'characterise': cmd_characterise, 'importance': cmd_importance,
     'oof': cmd_oof, 'visible': cmd_visible, 'seednoise': cmd_seednoise, 'rrcompare': cmd_rrcompare, 'combine': cmd_combine}[a.cmd](a)


if __name__ == '__main__':
    main()
