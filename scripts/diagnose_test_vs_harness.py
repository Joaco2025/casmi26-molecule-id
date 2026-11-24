"""Diagnose why the local harness (mrr_lb_est ~0.365, rule) overestimates the public LB (0.250).

Subcommands (all heavy; run through jobs/casmi_diagnose_test_vs_harness.slurm, never on the login node):
  describe  spectrum/molecule-level comparison of the visible test, the holdout classes and train (by ingest_lib):
            instrument, adduct/mode mix, precursor m/z, peaks, spectra per molecule, collision energies; byte-match
            of the visible test against train rows; precursor m/z error vs the theoretical mass of the truth.
  features  label-free per-molecule features (library cosine, analog neighbours, pool size, same-formula count, ...)
            from casmi.ranker.candidate_frame for the visible test or for holdouts (with their exclusions).
  prior     how the popularity prior and library neighbours behave for pool structures WITH public spectra
            (in train) vs WITHOUT (COCONUT / PubChem only): pop-only MRR@25 inside the 10 ppm window and nearest
            library-neighbour Tanimoto, on seeded samples.
  report    joins the three outputs, fits the LB-implied class mix from the submitted configs, trains a small
            class classifier / rr k-NN on holdout molecules and applies them to the visible test.

`in_train` is used here only to stratify an analysis, never as a ranking feature.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

K = 25
HIDDEN_TEST = {'mass_range': [157.0, 1159.0], 'mass_median': 348.0, 'spectra_per_molecule': [1, 16],
               'n_molecules': '~400', 'n_spectra': '~1500', 'instrument': 'timsTOF', 'n_adducts': 10,
               'source': 'data page via forum 741423, 756064; class 3 = absent from PubChem and COCONUT (742274)'}
FEATURES = ['lib_cos_max', 'n_hits_tau', 'nb_n', 'nb_mcos_max', 'nb_mcos_mean', 'nb_tani_top1_max', 'log_n_pool',
            'log_n_same_top', 'top_pop', 'score_gap', 'mass', 'n_spectra']
# configs submitted to the public LB: (label, validation report, weights spec, public score); per-class MRRs come
# from the report, so the fit is reproducible from files in reports/.
LB_POINTS = [('fase1', 'reports/validation_2026-11-20_reduced_val_job2246790.json', 'pop=1,coconut=1,lib=2,analog=0', 0.166),
             ('fase1.5', 'reports/validation_2026-11-20_reduced_val_job2246790.json', 'pop=1,coconut=0,lib=2,analog=10', 0.227),
             ('full-analog100', 'reports/validation_2026-11-21_full_grid_job2247012.json', 'pop=1,coconut=0,lib=2,analog=100', 0.250)]
RULE_RR = ('reports/validation_2026-11-21_full_grid_job2247012.json', 'pop=1,coconut=0,lib=2,analog=100')
LTR_OOF = {'M1': 'reports/ltr_oof_M1_job2247111.json', 'M2': 'reports/ltr_oof_M2_job2247113.json'}


# ----------------------------------------------------------------------------------------------- pure helpers
def expected_rr(window: np.ndarray, own: float, k: int = K) -> float:
    """Expected reciprocal rank of an item scoring `own` among `window` (which includes the item itself) when ties
    are broken at random; 0 beyond rank k."""
    window = np.asarray(window, float)
    above = int((window > own).sum())
    tied = max(int((window == own).sum()), 1)
    ranks = np.arange(above + 1, above + tied + 1, dtype=float)
    return float(np.where(ranks <= k, 1.0 / ranks, 0.0).mean())


def batch_peak_stats(mz: np.ndarray, it: np.ndarray, offsets: np.ndarray, prec: np.ndarray) -> dict:
    """Vectorised per-spectrum peak stats for flattened list columns (offsets has n + 1 entries)."""
    offsets = np.asarray(offsets, np.int64)
    n = len(offsets) - 1
    lengths = np.diff(offsets)
    row = np.repeat(np.arange(n), lengths)
    mz, it, prec = np.asarray(mz, float), np.asarray(it, float), np.asarray(prec, float)
    mx = np.zeros(n)
    ne = lengths > 0
    if ne.any():
        mx[ne] = np.maximum.reduceat(it, offsets[:-1][ne])
    rel = it / np.where(mx[row] > 0, mx[row], 1.0)
    return {'n_raw': lengths.astype(float),
            'n_1pct': np.bincount(row, weights=(rel >= 0.01), minlength=n),
            'n_01pct': np.bincount(row, weights=(rel >= 0.001), minlength=n),
            'has_prec': (np.bincount(row, weights=(np.abs(mz - prec[row]) <= 0.01), minlength=n) > 0).astype(float),
            'sum_mz': np.bincount(row, weights=mz, minlength=n)}


def peak_stats(mz, it, prec) -> dict:
    s = batch_peak_stats(np.asarray(mz, float), np.asarray(it, float), np.array([0, len(mz)]), np.array([prec]))
    return {k: float(v[0]) for k, v in s.items()}


def fit_mix(mrr: np.ndarray, lb: np.ndarray, step: float = 0.005):
    """Grid search of non-negative class weights w (sum <= 1; the rest scores 0) minimising the RMSE of
    mrr @ w against lb. mrr: (n_points, n_classes). Returns (w, rmse)."""
    mrr, lb = np.asarray(mrr, float), np.asarray(lb, float)
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    best, best_w = np.inf, None
    if mrr.shape[1] == 1:
        cands = grid[:, None]
    elif mrr.shape[1] == 2:
        a, b = np.meshgrid(grid, grid, indexing='ij')
        cands = np.stack([a.ravel(), b.ravel()], 1)
    else:
        a, b, c = np.meshgrid(grid, grid, grid, indexing='ij')
        cands = np.stack([a.ravel(), b.ravel(), c.ravel()], 1)
    cands = cands[cands.sum(1) <= 1.0 + 1e-9]
    err = np.sqrt((((cands @ mrr.T) - lb[None, :]) ** 2).mean(1))
    i = int(np.argmin(err))
    best, best_w = float(err[i]), cands[i]
    return best_w, best


def quant(x, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> dict:
    x = np.asarray(pd.Series(x, dtype=float).dropna())
    if not len(x):
        return {}
    return {'n': int(len(x)), 'mean': float(x.mean()), **{f'q{int(q * 100)}': float(np.quantile(x, q)) for q in qs}}


def top_counts(series, n=10) -> dict:
    vc = pd.Series(series).astype(str).value_counts(normalize=True).head(n)
    return {k: round(float(v), 4) for k, v in vc.items()}


# -------------------------------------------------------------------------------------------------- describe
def _ce_str(v):
    if v is None:
        return 'NA'
    try:
        return ','.join(f'{float(x):g}' for x in sorted(v))
    except TypeError:
        return str(v)


def spectra_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Per-spectrum stats (pandas rows with list columns)."""
    lens = df['ms2_mzs'].map(len).to_numpy()
    offsets = np.concatenate([[0], np.cumsum(lens)])
    mz = np.concatenate([np.asarray(a, float) for a in df['ms2_mzs']]) if lens.sum() else np.zeros(0)
    it = np.concatenate([np.asarray(a, float) for a in df['ms2_normalized_intensities']]) if lens.sum() else np.zeros(0)
    s = batch_peak_stats(mz, it, offsets, df['precursor_mz'].to_numpy(float))
    out = pd.DataFrame(s, index=df.index)
    for c in ('adduct', 'ionization_mode', 'instrument_type', 'precursor_mz'):
        out[c] = df[c].to_numpy() if c in df else None
    out['ce'] = df['collision_energy_ev'].map(_ce_str) if 'collision_energy_ev' in df else 'NA'
    return out


def summarize_spectra(s: pd.DataFrame) -> dict:
    return {'n_spectra': int(len(s)), 'instrument': top_counts(s['instrument_type']), 'adduct': top_counts(s['adduct']),
            'mode': top_counts(s['ionization_mode']), 'precursor_mz': quant(s['precursor_mz']),
            'n_raw': quant(s['n_raw']), 'n_1pct': quant(s['n_1pct']), 'n_01pct': quant(s['n_01pct']),
            'frac_has_prec': float(s['has_prec'].mean()) if len(s) else None, 'ce': top_counts(s['ce'], 8)}


def summarize_molecules(df: pd.DataFrame) -> dict:
    from casmi.chem import neutral_mass
    nm = [neutral_mass(p, a) for p, a in zip(df['precursor_mz'], df['adduct'])]
    d = df.assign(nm=nm)
    g = d.groupby('molecule_id')
    modes = g['ionization_mode'].nunique()
    return {'n_molecules': int(g.ngroups), 'spectra_per_molecule': quant(g.size()),
            'adducts_per_molecule': quant(g['adduct'].nunique()), 'frac_both_modes': float((modes > 1).mean()),
            'frac_only_pos': float((g['ionization_mode'].agg(lambda x: set(x) == {'positive'})).mean()),
            'neutral_mass': quant(g['nm'].median())}


def truth_mass_error(q: pd.DataFrame, formula_col=None) -> pd.DataFrame:
    """ppm error of each query precursor vs formula mass + adduct delta (truth formula from SMILES or a column)."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi.chem import ADDUCT_DELTA, formula_mass
    if formula_col is None:
        cache = {}
        for smi in q['truth_smiles'].unique():
            mol = Chem.MolFromSmiles(smi)
            cache[smi] = CalcMolFormula(mol) if mol is not None else None
        formula = q['truth_smiles'].map(cache)
    else:
        formula = q[formula_col]
    mass = formula.map(lambda f: formula_mass(f) if isinstance(f, str) else None).astype(float)
    theo = mass + q['adduct'].map(ADDUCT_DELTA).astype(float)
    return pd.DataFrame({'ppm': (q['precursor_mz'] - theo) / theo * 1e6, 'mda': (q['precursor_mz'] - theo) * 1e3,
                         'mode': q['ionization_mode'].to_numpy()})


def err_summary(e: pd.DataFrame) -> dict:
    out = {}
    for mode, g in e.dropna().groupby('mode'):
        out[mode] = {'ppm': quant(g['ppm']), 'mda': quant(g['mda']), 'frac_abs_ppm_le5': float((g['ppm'].abs() <= 5).mean())}
    return out


def cmd_describe(args) -> dict:
    t0 = time.time()
    out = {'hidden_test_known': HIDDEN_TEST}
    test = pd.read_parquet(args.test)
    out['test_columns'] = list(test.columns)
    ts = spectra_frame(test)
    out['visible_test'] = {**summarize_spectra(ts), **summarize_molecules(test)}
    # holdouts
    hs = []
    for p in args.holdouts:
        q = pd.read_parquet(Path(p) / 'queries.parquet')
        hs.append(q.assign(seed=p))
    hq = pd.concat(hs, ignore_index=True)
    hq['molecule_id'] = hq['seed'].astype(str) + ':' + hq['molecule_id']
    from casmi.validation import CLASS_KEYS
    hq['cname'] = hq['cls'].map(lambda c: CLASS_KEYS[int(c)])
    out['holdout'] = {}
    for c, g in hq.groupby('cname'):
        s = spectra_frame(g)
        out['holdout'][c] = {**summarize_spectra(s), **summarize_molecules(g),
                             'mass_error_vs_truth': err_summary(truth_mass_error(g))}
    print(f'describe: holdouts done {time.time() - t0:.0f}s', flush=True)

    # train, streamed raw (no enveda offset fix: we want byte-level comparison with the visible test)
    key_test = {}
    tsum = ts['sum_mz'].to_numpy()
    for i, (a, p, n, sm) in enumerate(zip(test['adduct'], test['precursor_mz'], ts['n_raw'], tsum)):
        key_test.setdefault((a, round(float(p), 4), int(n), round(float(sm), 2)), []).append(i)
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type',
            'ingest_lib', 'collision_energy_ev', 'precursor_error_ppm', 'inchikey14', 'molecular_formula',
            'normalized_smiles']
    pf = pq.ParquetFile(args.train)
    have = set(pf.schema_arrow.names)
    cols = [c for c in cols if c in have]
    parts, matches = [], {}
    for batch in pf.iter_batches(batch_size=50_000, columns=cols):
        mzl, itl = batch.column('ms2_mzs'), batch.column('ms2_normalized_intensities')
        offs = mzl.offsets.to_numpy().astype(np.int64)
        offs = offs - offs[0]
        mz = mzl.flatten().to_numpy(zero_copy_only=False)
        it = itl.flatten().to_numpy(zero_copy_only=False)
        prec = batch.column('precursor_mz').to_numpy(zero_copy_only=False).astype(float)
        s = batch_peak_stats(mz, it, offs, prec)
        meta = batch.drop_columns(['ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
        df = pd.DataFrame({k: v for k, v in s.items()})
        df['ingest_lib'] = meta['ingest_lib'].to_numpy()
        df['instrument_type'] = meta['instrument_type'].to_numpy()
        df['adduct'] = meta['adduct'].to_numpy()
        df['ionization_mode'] = meta['ionization_mode'].to_numpy()
        df['precursor_mz'] = prec
        df['ik14'] = meta['inchikey14'].to_numpy()
        df['perr'] = meta['precursor_error_ppm'].to_numpy(float) if 'precursor_error_ppm' in meta else np.nan
        df['ce'] = meta['collision_energy_ev'].map(_ce_str) if 'collision_energy_ev' in meta else 'NA'
        for j, (a, p, n, sm) in enumerate(zip(df['adduct'], prec, df['n_raw'], df['sum_mz'])):
            hit = key_test.get((a, round(float(p), 4), int(n), round(float(sm), 2)))
            if hit:
                for i in hit:
                    matches.setdefault(i, (meta['ingest_lib'].iat[j], meta['molecular_formula'].iat[j],
                                           meta['normalized_smiles'].iat[j]))
        parts.append(df.drop(columns=['sum_mz']))
    tr = pd.concat(parts, ignore_index=True)
    print(f'describe: train streamed rows={len(tr):,} {time.time() - t0:.0f}s', flush=True)
    out['train'] = {}
    for lib, g in tr.groupby('ingest_lib'):
        out['train'][lib] = {**summarize_spectra(g), 'n_structures': int(g['ik14'].nunique()),
                             'spectra_per_structure': quant(g.groupby('ik14').size()),
                             'precursor_error_ppm': quant(g['perr']), 'abs_precursor_error_ppm': quant(g['perr'].abs())}
    # visible test vs train
    m = pd.Series({i: v[0] for i, v in matches.items()})
    out['visible_test_match'] = {'n_spectra': int(len(test)), 'n_matched_to_train_row': int(len(matches)),
                                 'matched_ingest_lib': top_counts(m) if len(m) else {}}
    if matches:
        idx = sorted(matches)
        sub = test.iloc[idx].assign(molecular_formula=[matches[i][1] for i in idx])
        out['visible_test_match']['mass_error_vs_matched_formula_raw'] = err_summary(truth_mass_error(sub, 'molecular_formula'))
        smi = pd.Series([matches[i][2] for i in idx], index=test['molecule_id'].iloc[idx].to_numpy())
        out['visible_test_match']['n_molecules_matched'] = int(smi.index.nunique())
        out['visible_test_match']['n_distinct_structures'] = int(smi.nunique())
        lab = pd.DataFrame({'molecule_id': smi.index, 'smiles': smi.to_numpy()}).drop_duplicates('molecule_id')
        lab.to_parquet(Path(args.out_dir) / 'visible_test_labels.parquet', index=False)
    print(f'describe: done {time.time() - t0:.0f}s', flush=True)
    return out


# -------------------------------------------------------------------------------------------------- features
_G = {}


def _mol_features(mid):
    from casmi.metric import std_ik14
    from casmi.ranker import RankWeights, candidate_frame
    g = _G['groups'][mid]
    h = _G.get('holdout')
    kw = {}
    if h is not None:
        kw = dict(exclude_rows=h.exclude_rows.get(mid), exclude_ik14=h.exclude_ik14.get(mid),
                  exclude_lib_ik=h.exclude_lib_ik.get(mid))
    try:
        first, fr = candidate_frame(g, _G['lib'], _G['idx'], tau=0.8, weights=RankWeights.parse(_G['weights']),
                                    analogs=_G['analogs'], **kw)
    except Exception as exc:   # noqa: BLE001 - one bad molecule must not kill the diagnostic
        return {'molecule_id': mid, 'error': f'{type(exc).__name__}: {exc}'}
    pool = fr[fr['in_pool'] == 1]
    sc = fr['rule_score'].to_numpy()
    out = {'molecule_id': mid, 'lib_cos_max': float(fr['lib_cos'].max()) if len(fr) else 0.0,
           'n_hits_tau': int(len(first)), 'nb_n': float(fr['nb_n'].iat[0]) if len(fr) else 0.0,
           'nb_mcos_max': float(fr['nb_mcos_max'].iat[0]) if len(fr) else 0.0,
           'nb_mcos_mean': float(fr['nb_mcos_mean'].iat[0]) if len(fr) else 0.0,
           'nb_tani_top1_max': float(fr['nb_tani_top1'].max()) if len(fr) else 0.0,
           'nb_tani_max_max': float(fr['nb_tani_max'].max()) if len(fr) else 0.0,
           'n_pool': int(len(pool)), 'log_n_pool': math.log1p(len(pool)),
           'n_same_top': float(fr['n_same_formula'].iat[0]) if len(fr) else 0.0,
           'top_pop': float(fr['pop'].iat[0]) if len(fr) else 0.0,
           'frac_pool_pop0': float((pool['pop'] == 0).mean()) if len(pool) else 1.0,
           'score_gap': float(sc[0] - sc[1]) if len(sc) > 1 else 0.0,
           'n_spectra': int(len(g)), 'n_adducts': int(g['adduct'].nunique()),
           'both_modes': int(g['ionization_mode'].nunique() > 1)}
    out['log_n_same_top'] = math.log1p(out['n_same_top'])
    from casmi.ranker import molecule_mass
    out['mass'] = molecule_mass(g)
    if 'truth_smiles' in g:   # label-dependent diagnostics (holdouts only; never fed to the classifier)
        k = std_ik14(g['truth_smiles'].iat[0])
        hit = pool[pool['ik14'] == k]
        out['truth_in_pool'] = int(len(hit) > 0)
        if len(hit):
            p = float(hit['pop'].max())
            out['truth_pop'] = p
            out['truth_pop_pct'] = float((pool['pop'] < p).mean())
            out['truth_pop_rr'] = expected_rr(pool['pop'].to_numpy(float), p)
            out['truth_n_same'] = float(hit['n_same_formula'].iat[0])
        rows = fr.index[fr['ik14'] == k]
        out['truth_rule_pos'] = int(rows[0]) + 1 if len(rows) else -1
        out['truth_lib_cos'] = float(fr.loc[rows, 'lib_cos'].max()) if len(rows) else 0.0
    return out


def cmd_features(args) -> pd.DataFrame:
    import multiprocessing as mp

    from casmi.analogs import AnalogIndex
    from casmi.candidates import CandidateIndex
    from casmi.library import SpectralLibrary
    from casmi.validation import CLASS_KEYS, Holdout
    _G.update(lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
              weights=args.weights)
    frames = []
    if args.holdouts:
        _G['analogs'] = AnalogIndex.load(args.analogs_val, mmap=True)
        for p in args.holdouts:
            h = Holdout.load(p)
            q = h.queries
            if args.max_per_class:
                keep = q.drop_duplicates('molecule_id').groupby('cls').head(args.max_per_class)['molecule_id']
                q = q[q['molecule_id'].isin(set(keep))]
            _G.update(holdout=h, groups={m: g for m, g in q.groupby('molecule_id', sort=False)})
            t0 = time.time()
            with mp.get_context('fork').Pool(args.workers) as pool:
                rows = pool.map(_mol_features, list(_G['groups']), chunksize=2)
            f = pd.DataFrame(rows)
            cls = q.groupby('molecule_id')['cls'].first()
            f['group'] = f['molecule_id'].map(lambda m: CLASS_KEYS[int(cls[m])])
            f['seed'] = p
            f['truth_smiles'] = f['molecule_id'].map(q.groupby('molecule_id')['truth_smiles'].first())
            frames.append(f)
            print(f'features {p}: {len(f)} molecules {time.time() - t0:.0f}s', flush=True)
    else:
        _G['analogs'] = AnalogIndex.load(args.analogs_kaggle, mmap=True)
        test = pd.read_parquet(args.test)
        for label, lib_excl in (('test', False), ('test_loso', True)):
            _G['holdout'] = None
            if lib_excl:   # leave-structure-out using byte-matched train labels: the visible test as a c2b-like set
                labp = Path(args.out_dir) / 'visible_test_labels.parquet'
                if not labp.exists():
                    print('no visible_test_labels.parquet: skipping test_loso', flush=True)
                    continue
                lab = pd.read_parquet(labp)
                _G['holdout'] = _loso_holdout(test, lab, _G['lib'])
                test_l = test.merge(lab.rename(columns={'smiles': 'truth_smiles'}), on='molecule_id')
            else:
                test_l = test
            _G['groups'] = {m: g for m, g in test_l.groupby('molecule_id', sort=False)}
            t0 = time.time()
            with mp.get_context('fork').Pool(args.workers) as pool:
                rows = pool.map(_mol_features, list(_G['groups']), chunksize=2)
            f = pd.DataFrame(rows).assign(group=label, seed='test')
            frames.append(f)
            print(f'features {label}: {len(f)} molecules {time.time() - t0:.0f}s', flush=True)
    return pd.concat(frames, ignore_index=True)


def _loso_holdout(test, lab, lib):
    """Holdout-like exclusions hiding every library row of the matched structure (and its identity in the analog
    index); the structure stays in the pool, as in class 2b."""
    from casmi.metric import identity
    from casmi.validation import Holdout
    meta = lib.meta
    by_ik = meta.groupby('ik')['row'].apply(np.asarray)
    h = Holdout(queries=test)
    for mid, smi in zip(lab['molecule_id'], lab['smiles']):
        ik = identity(smi)
        h.exclude_rows[mid] = by_ik[ik].astype(np.int64) if ik in by_ik.index else np.zeros(0, np.int64)
        h.exclude_lib_ik[mid] = {str(ik)}
    return h


# ----------------------------------------------------------------------------------------------------- prior
def cmd_prior(args) -> dict:
    from casmi.fingerprints import morgan_packed, tanimoto_one_to_many
    t0 = time.time()
    pf = pq.ParquetFile(args.candidates)
    t = pq.read_table(args.candidates, columns=['mono_mass', 'pop', 'in_coconut', 'in_train', 'n_sid', 'n_pmid'])
    mass = t['mono_mass'].to_numpy()
    pop = t['pop'].to_numpy().astype(np.float32)
    coco = t['in_coconut'].to_numpy(zero_copy_only=False)
    train = t['in_train'].to_numpy(zero_copy_only=False)
    nsid = t['n_sid'].to_numpy()
    npmid = t['n_pmid'].to_numpy()
    del t
    print(f'prior: loaded {len(mass):,} rows {time.time() - t0:.0f}s', flush=True)
    inr = (mass >= HIDDEN_TEST['mass_range'][0]) & (mass <= HIDDEN_TEST['mass_range'][1])
    strata = {'coconut_with_spectra(train)': inr & coco & train,
              'coconut_without_spectra': inr & coco & ~train,
              'pubchem_only_without_spectra': inr & ~coco & ~train & (pop > 0)}
    rng = np.random.default_rng(args.seed)
    out = {'n_rows': int(len(mass)), 'strata': {}}
    samples, pct_of, rr_of, sample_rows = {}, {}, {}, []
    for name, mask in strata.items():
        ids = np.flatnonzero(mask)
        pick = np.sort(rng.choice(ids, size=min(args.n_prior, len(ids)), replace=False))
        samples[name] = pick
        rr, nwin, pct = [], [], []
        for i in pick:
            lo = np.searchsorted(mass, mass[i] * (1 - 10e-6), 'left')
            hi = np.searchsorted(mass, mass[i] * (1 + 10e-6), 'right')
            w = pop[lo:hi]
            rr.append(expected_rr(w, pop[i]))
            nwin.append(hi - lo)
            pct.append(float((w < pop[i]).mean()))
        out['strata'][name] = {'n_total': int(mask.sum()), 'n_sample': int(len(pick)),
                               'pop_only_mrr25': float(np.mean(rr)), 'pop_only_recall25': float(np.mean(np.array(rr) > 0)),
                               'pop_only_top1': float(np.mean(np.array(rr) == 1.0)),
                               'pop': quant(pop[pick]), 'frac_pop0': float((pop[pick] == 0).mean()),
                               'n_sid': quant(nsid[pick]), 'n_pmid': quant(npmid[pick]),
                               'window_size_10ppm': quant(nwin), 'pop_percentile_in_window': quant(pct)}
        pct_of[name], rr_of[name] = np.array(pct), np.array(rr)
        print(f'prior: {name} mrr={np.mean(rr):.4f} {time.time() - t0:.0f}s', flush=True)
    # nearest library neighbour (excluding self / FP-identical, Tanimoto >= 0.999)
    fps = np.load(Path(args.analogs_val) / 'fps.npy')
    starts = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])])
    for name, pick in samples.items():
        sub = pick[rng.permutation(len(pick))[:args.n_tani]]
        sub = np.sort(sub)
        smiles = []
        groups = np.searchsorted(starts, sub, 'right') - 1
        for gidx in np.unique(groups):
            col = pf.read_row_group(int(gidx), columns=['smiles'])['smiles']
            local = sub[groups == gidx] - starts[gidx]
            smiles += col.take(pa.array(local)).to_pylist()
        q = morgan_packed(smiles)
        best = []
        for v in q:
            s = tanimoto_one_to_many(v, fps)
            s = s[s < 0.999]
            best.append(float(s.max()) if len(s) else 0.0)
        best = np.array(best)
        out['strata'][name]['nearest_library_tanimoto'] = {**quant(best), 'frac_ge_0.7': float((best >= 0.7).mean()),
                                                           'frac_ge_0.85': float((best >= 0.85).mean()),
                                                           'frac_ge_0.5': float((best >= 0.5).mean())}
        print(f'prior: tanimoto {name} median={np.median(best):.3f} {time.time() - t0:.0f}s', flush=True)
        sample_rows.append(pd.DataFrame({'stratum': name, 'row': sub, 'pop_pct': pct_of[name][np.searchsorted(pick, sub)],
                                         'pop_rr': rr_of[name][np.searchsorted(pick, sub)], 'near_tani': best}))
    pd.concat(sample_rows, ignore_index=True).to_parquet(Path(args.out_dir) / f'prior_samples_{args.tag}.parquet', index=False)
    return out


# ---------------------------------------------------------------------------------------------------- report
def _softmax_fit(X, y, n_cls, l2=1e-2, iters=800, lr=0.5):
    W = np.zeros((X.shape[1], n_cls))
    b = np.zeros(n_cls)
    Y = np.eye(n_cls)[y]
    for _ in range(iters):
        z = X @ W + b
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        gW = X.T @ (p - Y) / len(X) + l2 * W
        gb = (p - Y).mean(0)
        W -= lr * gW
        b -= lr * gb
    return W, b


def _softmax_pred(X, W, b):
    z = X @ W + b
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def _knn_pred(Xtr, ytr, Xte, k=25):
    d = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    nn = np.argsort(d, 1)[:, :k]
    return ytr[nn].mean(1)


def _class_mrrs(report_path, spec):
    r = json.loads(Path(report_path).read_text())['results'][spec]['aggregate']
    return {c: r[f'mrr_{c}']['mean'] for c in ('c1', 'c2', 'c2b', 'c3')}


def cmd_report(args) -> dict:
    out = {}
    # 1) LB-implied class mix from the submitted configs
    pts = [(lab, _class_mrrs(p, s), lb) for lab, p, s, lb in LB_POINTS]
    out['lb_points'] = [{'label': lab, **m, 'lb': lb} for lab, m, lb in pts]
    lbs = np.array([lb for _, _, lb in pts])
    models = {'c1+c2': ['c1', 'c2'], 'c1+c2b': ['c1', 'c2b'], 'c1+c2+c2b': ['c1', 'c2', 'c2b']}
    lt = {}
    for name, path in LTR_OOF.items():
        r = json.loads(Path(path).read_text())['results']
        lt[name] = {v: r[v]['ltr'] for v in ('std', 'honest')}
        lt['rule'] = {v: r[v]['rule'] for v in ('std', 'honest')}
    out['mix_fits'] = {}
    for name, cl in models.items():
        M = np.array([[m[c] for c in cl] for _, m, _ in pts])
        w, rmse = fit_mix(M, lbs, step=0.005)
        fit = {'classes': cl, 'weights': dict(zip(cl, map(float, w))), 'zero_scoring_rest': float(1 - w.sum()),
               'rmse': rmse, 'pred': dict(zip([p[0] for p in pts], map(float, M @ w)))}
        fit['implied_lb'] = {f'{mod}_{v}': float(sum(w[j] * lt[mod][v][f'mrr_{c}'] for j, c in enumerate(cl)))
                             for mod in ('rule', 'M1', 'M2') for v in ('std', 'honest')}
        out['mix_fits'][name] = fit
    # leave-one-point-out stability for c1+c2
    M = np.array([[m['c1'], m['c2']] for _, m, _ in pts])
    out['mix_fit_c1c2_loo'] = {}
    for i in range(len(pts)):
        keep = [j for j in range(len(pts)) if j != i]
        w, rmse = fit_mix(M[keep], lbs[keep], step=0.005)
        out['mix_fit_c1c2_loo'][pts[i][0]] = {'w': list(map(float, w)), 'pred_left_out': float(M[i] @ w), 'lb': float(lbs[i])}

    # 2) per-molecule features
    f = pd.concat([pd.read_parquet(p) for p in args.features], ignore_index=True)
    if 'error' in f:
        out['feature_errors'] = int(f['error'].notna().sum())
        f = f[f['error'].isna()]
    rrj = json.loads(Path(RULE_RR[0]).read_text())
    rr_all = json.loads(Path(RULE_RR[0].replace('.json', '_rr.json')).read_text())[RULE_RR[1]]
    hold_list = rrj['holdouts']
    seed_idx = {Path(p).name: str(i) for i, p in enumerate(hold_list)}
    f['rr_rule'] = [rr_all.get(seed_idx.get(Path(str(s)).name, '?'), {}).get(m, np.nan)
                    for s, m in zip(f['seed'], f['molecule_id'])]
    summ = {}
    cols = FEATURES + ['nb_tani_max_max', 'frac_pool_pop0', 'n_adducts', 'both_modes', 'truth_pop_pct',
                       'truth_pop_rr', 'truth_in_pool', 'truth_lib_cos', 'rr_rule']
    for grp, g in f.groupby('group'):
        summ[grp] = {'n': int(len(g)), 'frac_hit_tau': float((g['n_hits_tau'] > 0).mean()),
                     **{c: quant(g[c]) for c in cols if c in g}}
    out['features_by_group'] = summ
    # 3) classifier + rr kNN, trained on holdout molecules, grouped CV by truth structure
    h = f[f['group'].isin(['c1', 'c2', 'c2b', 'c3'])].copy()
    classes = ['c1', 'c2', 'c2b', 'c3']
    y = h['group'].map({c: i for i, c in enumerate(classes)}).to_numpy()
    X = h[FEATURES].to_numpy(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    grp = pd.factorize(h['truth_smiles'])[0]
    fold = grp % 5
    pred = np.zeros((len(h), 4))
    rr_pred = np.zeros(len(h))
    rr = h['rr_rule'].to_numpy(float)
    ok = np.isfinite(rr)
    for k in range(5):
        tr, te = fold != k, fold == k
        W, b = _softmax_fit(Xs[tr], y[tr], 4)
        pred[te] = _softmax_pred(Xs[te], W, b)
        trk = tr & ok
        rr_pred[te] = _knn_pred(Xs[trk], rr[trk], Xs[te])
    conf = pd.crosstab(pd.Series(np.array(classes)[y], name='true'), pd.Series(np.array(classes)[pred.argmax(1)], name='pred'))
    out['classifier_cv'] = {'accuracy': float((pred.argmax(1) == y).mean()), 'confusion': conf.to_dict(),
                            'rr_knn_cv_corr': float(np.corrcoef(rr_pred[ok], rr[ok])[0, 1]),
                            'rr_knn_cv_mean_by_class': {c: float(rr_pred[y == i].mean()) for i, c in enumerate(classes)},
                            'rr_true_mean_by_class': {c: float(np.nanmean(rr[y == i])) for i, c in enumerate(classes)}}
    W, b = _softmax_fit(Xs, y, 4)
    out['applied'] = {}
    for grp_name in ('test', 'test_loso'):
        t = f[f['group'] == grp_name]
        if not len(t):
            continue
        Xt = (t[FEATURES].to_numpy(float) - mu) / sd
        p = _softmax_pred(Xt, W, b)
        rrp = _knn_pred(Xs[ok], rr[ok], Xt)
        out['applied'][grp_name] = {'class_mix_mean_prob': dict(zip(classes, map(float, p.mean(0)))),
                                    'class_mix_argmax': dict(zip(classes, map(float, np.bincount(p.argmax(1), minlength=4) / len(p)))),
                                    'expected_rule_mrr_knn': float(rrp.mean()),
                                    'implied_lb_from_mix': float(sum(p.mean(0)[i] * out['classifier_cv']['rr_true_mean_by_class'][c]
                                                                     for i, c in enumerate(classes)))}
    # 4) truth nearest-library Tanimoto (holdouts) + reweighting of the harness to "no public spectra" structures
    from casmi.fingerprints import morgan_packed, tanimoto_one_to_many
    fps = np.load(Path(args.analogs_val) / 'fps.npy')
    uniq = h['truth_smiles'].unique().tolist()
    near = {}
    for smi, v in zip(uniq, morgan_packed(uniq)):
        s = tanimoto_one_to_many(v, fps)
        s = s[s < 0.999]
        near[smi] = float(s.max()) if len(s) else 0.0
    f['truth_near_tani'] = f['truth_smiles'].map(near)
    for name, p in LTR_RR.items():
        d = json.loads(Path(p).read_text())
        if name == 'M1':
            f['rr_rule_oof'] = [d['rule']['std'].get(f'{_seed_num(s)}:{m}', np.nan) for s, m in zip(f['seed'], f['molecule_id'])]
        f[f'rr_{name}'] = [d['ltr']['std'].get(f'{_seed_num(s)}:{m}', np.nan) for s, m in zip(f['seed'], f['molecule_id'])]
    out['truth_near_tani_by_class'] = {c: {**quant(g['truth_near_tani']), 'frac_ge_0.7': float((g['truth_near_tani'] >= 0.7).mean())}
                                       for c, g in f[f['group'].isin(classes)].groupby('group')}
    prior_samples = Path(args.prior_samples) if args.prior_samples else None
    if prior_samples is not None and prior_samples.exists():
        ps = pd.read_parquet(prior_samples)
        out['reweighted'] = {}
        for target in ps['stratum'].unique():
            tgt = ps[ps['stratum'] == target]
            out['reweighted'][target] = {}
            for c in ('c2', 'c2b'):
                g = f[(f['group'] == c) & f['truth_pop_pct'].notna()]
                res = {'n_harness_in_pool': int(len(g)),
                       'frac_harness_in_pool': float(len(g) / max((f['group'] == c).sum(), 1))}
                for col in ('rr_rule', 'rr_M1', 'rr_M2', 'truth_pop_rr'):
                    if col in g:
                        res[col] = {'harness': float(g[col].mean()),
                                    'reweighted': reweight(g['truth_pop_pct'], g['truth_near_tani'], g[col],
                                                           tgt['pop_pct'], tgt['near_tani']),
                                    'reweighted_pop_only': reweight(g['truth_pop_pct'], None, g[col], tgt['pop_pct'], None)}
                out['reweighted'][target][c] = res
        # scenarios: LB 0.250 = f1*m1 + f2*m2_real + f3*0, m2_real = reweighted rule c2 (COCONUT without spectra)
        tg = out['reweighted'].get('coconut_without_spectra', {}).get('c2', {})
        if tg:
            m1 = lt['rule']['std']['mrr_c1']
            m2 = {k: tg[k]['reweighted'] for k in ('rr_rule', 'rr_M1', 'rr_M2') if k in tg}
            c1m = {'rr_rule': m1, 'rr_M1': lt['M1']['std']['mrr_c1'], 'rr_M2': lt['M2']['std']['mrr_c1']}
            sc = []
            for f3 in (0.2, 0.3, 0.4, 0.5, 0.6):
                f1 = (0.250 - (1 - f3) * m2['rr_rule']) / (m1 - m2['rr_rule'])
                f2 = 1 - f3 - f1
                sc.append({'f3_unreachable': f3, 'f1': float(f1), 'f2': float(f2),
                           **{f'lb_{k[3:]}': float(f1 * c1m[k] + f2 * m2[k]) for k in m2}})
            out['scenarios_lb0250'] = sc
    # 5) prior / describe passthrough
    for name, p in (('prior', args.prior), ('describe', args.describe)):
        if p and Path(p).exists():
            out[name] = json.loads(Path(p).read_text())
    f.drop(columns=['truth_smiles'], errors='ignore').to_parquet(Path(args.out_dir) / f'report_molecules_{args.tag}.parquet', index=False)
    return out


LTR_RR = {'M1': 'reports/ltr_oof_M1rr_job2247143_rr.json', 'M2': 'reports/ltr_oof_M2rr_job2247143_rr.json'}
PCT_EDGES = [0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0001]
TANI_EDGES = [0.0, 0.5, 0.7, 0.85, 1.01]


def _seed_num(path) -> str:
    import re
    m = re.search(r'_s(\d+)/?$', str(path))
    return m.group(1) if m else '?'


def reweight(h_pct, h_tani, h_val, t_pct, t_tani) -> float:
    """Post-stratified mean of h_val over (pop-percentile x nearest-library-Tanimoto) bins, with the bin mass of the
    target sample; a target bin without harness molecules falls back to the harness mean of its pop-percentile bin."""
    h_pct, h_val, t_pct = np.asarray(h_pct, float), np.asarray(h_val, float), np.asarray(t_pct, float)
    ok = np.isfinite(h_val)
    hp = np.digitize(h_pct, PCT_EDGES) - 1
    tp = np.digitize(t_pct, PCT_EDGES) - 1
    if h_tani is None:
        ht, tt = np.zeros(len(h_pct), int), np.zeros(len(t_pct), int)
    else:
        ht = np.digitize(np.asarray(h_tani, float), TANI_EDGES) - 1
        tt = np.digitize(np.asarray(t_tani, float), TANI_EDGES) - 1
    total = 0.0
    for b_p in np.unique(tp):
        for b_t in np.unique(tt):
            mass = np.mean((tp == b_p) & (tt == b_t))
            if mass == 0:
                continue
            sel = ok & (hp == b_p) & (ht == b_t)
            if not sel.any():
                sel = ok & (hp == b_p)
            if not sel.any():
                sel = ok
            total += mass * float(h_val[sel].mean())
    return float(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['describe', 'features', 'prior', 'report'])
    ap.add_argument('--test', default='data/test.parquet')
    ap.add_argument('--train', default='data/train.parquet')
    ap.add_argument('--holdouts', nargs='*', default=[])
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs-val', default='data/artifacts/analogs_val')
    ap.add_argument('--analogs-kaggle', default='data/artifacts/analogs_kaggle')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--max-per-class', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--n-prior', type=int, default=3000)
    ap.add_argument('--n-tani', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--features', nargs='*', default=[])
    ap.add_argument('--prior', default=None)
    ap.add_argument('--prior-samples', default=None)
    ap.add_argument('--describe', default=None)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='diag')
    args = ap.parse_args()
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    if args.cmd == 'features':
        f = cmd_features(args)
        p = od / f'features_{args.tag}.parquet'
        f.to_parquet(p, index=False)
    else:
        res = {'describe': cmd_describe, 'prior': cmd_prior, 'report': cmd_report}[args.cmd](args)
        p = od / f'{args.cmd}_{args.tag}.json'
        p.write_text(json.dumps(res, indent=1, default=str))
    print('wrote', p, flush=True)


if __name__ == '__main__':
    main()
