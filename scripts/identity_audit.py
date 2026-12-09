"""Identity audit (2026-11-29): does anything joined by standard InChIKey (std_ik14) instead of the metric identity
(casmi.metric.identity: tautomer-canonical, stereo-free) lose or leak information? Measure-only; production untouched.

Subcommands (each writes one JSON part; `combine` merges them into reports/lessons/identity_audit_<job>.json):

  exports   On the dumped top-N exports (export_topn_v31.py) + the out-of-fold scores of runs/2250563/oof.parquet:
            identity twins inside one molecule's list (same identity, several rows), their composition (pool /
            library-only / generated), whether their evidence differs, which twin survives the dedupe, truth twins
            whose library cosine sits on a library-only row (check 1, 2), truth identities left in class-3 lists
            (check 3), ties and short lists (check 5), truth mass error per class (check 6). Optionally writes
            identity-merged copies of the exports (--merged-dir) to retrain the out-of-fold ranker on them.
  pool      Class-3 pool windows rebuilt exactly as casmi.ranker._pool (tautomer twins of the truth left in the pool
            before the identity filter, rows hidden by the std-key exclusion); library rows of the truth identity
            left visible, library rows sharing the truth's std key under another identity; library-level twin
            statistics against the pool keys (check 2, 3); precursor-mass error of the train rows per library
            and mode, raw and electron-corrected (check 6).
  subs      Real Kaggle submission files: guesses per row, rows short of 25, metric-duplicate guesses (check 5).
  combine   Parts + ltr_union_cv outputs -> one JSON.
"""
import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

INFO_COLS = ['lib_cos', 'lib_matched', 'in_pool', 'pop', 'log_nsid', 'log_npmid', 'in_coconut']
REL_OF = {'pop': 'pop_rel', 'lib_cos': 'lib_cos_rel'}
MOL = ['seed', 'molecule_id']


# ----------------------------------------------------------------------------------------------------- helpers
def tie_rr(idents, scores, truth, k: int = 25):
    """(optimistic rr, pessimistic rr, truth tied with another identity) of the identity-deduplicated list ordered
    by descending score (each identity takes its best row; no prefix). None identities are skipped."""
    best = {}
    for i, s in zip(idents, scores):
        if i is None or (isinstance(i, float) and np.isnan(i)):
            continue
        s = float(s)
        if i not in best or s > best[i]:
            best[i] = s
    if truth is None or truth not in best:
        return 0.0, 0.0, False
    st = best.pop(truth)
    v = np.fromiter(best.values(), float, len(best))
    gt, eq = int((v > st).sum()), int((v == st).sum())
    opt = 1.0 / (gt + 1) if gt + 1 <= k else 0.0
    pes = 1.0 / (gt + eq + 1) if gt + eq + 1 <= k else 0.0
    return opt, pes, eq > 0


def shortlist_stats(first, idents, scores, shortlist: int = 60, k: int = 25) -> dict:
    """Distinct identities of the assemble() input (first + candidates by descending score, stable): within the
    first `shortlist` entries (what assemble looks at) and overall, and the duplicate entries inside the shortlist."""
    order = np.argsort(-np.asarray(scores, float), kind='stable')
    seq = [i for i in list(first) + [idents[j] for j in order] if i is not None]
    head = seq[:shortlist]
    n_head = len(dict.fromkeys(head))
    return {'n_distinct_shortlist': min(n_head, k), 'n_distinct_all': min(len(dict.fromkeys(seq)), k),
            'dup_in_shortlist': len(head) - n_head}


def merge_twins(df: pd.DataFrame, mask=None, cols=INFO_COLS) -> pd.DataFrame:
    """Copy of `df` where every row of an identity group (seed, molecule_id, ident) restricted to `mask` takes the
    group max of `cols` (NaN ignored). *_rel features are shifted by the same delta (the molecule max cannot rise:
    merged values come from rows of the same molecule) and rule_score by pop + 2 * lib_cos (production weights)."""
    out = df.copy()
    sel = out['ident'].notna().to_numpy(copy=True)
    if mask is not None:
        sel = sel & np.asarray(mask, bool)
    sub = out.loc[sel]
    keys = [sub['seed'], sub['molecule_id'], sub['ident']]
    for c in [c for c in cols if c in out.columns]:
        old = out.loc[sel, c].to_numpy(float)
        new = sub.groupby(keys, sort=False)[c].transform('max').to_numpy(float)
        new = np.where(np.isnan(new), old, new)
        delta = np.where(np.isnan(old), 0.0, new - np.nan_to_num(old))
        out.loc[sel, c] = new
        rel = REL_OF.get(c)
        if rel in out.columns:
            out.loc[sel, rel] = out.loc[sel, rel].to_numpy(float) + delta
        if 'rule_score' in out.columns and c in ('pop', 'lib_cos'):
            w = 1.0 if c == 'pop' else 2.0
            out.loc[sel, 'rule_score'] = out.loc[sel, 'rule_score'].to_numpy(float) + w * delta
    return out


def _kind(df):
    gen = df['is_generated'].fillna(0).to_numpy(float) > 0
    pool = (df['in_pool'].fillna(0).to_numpy(float) > 0) & ~gen
    return np.where(gen, 'g', np.where(pool, 'p', 'l'))


def _std_map(smiles, workers):
    from casmi.metric import std_ik14
    smiles = list(dict.fromkeys(s for s in smiles if isinstance(s, str)))
    if workers <= 1:
        return dict(zip(smiles, map(std_ik14, smiles)))
    with get_context('fork').Pool(workers) as p:
        return dict(zip(smiles, p.map(std_ik14, smiles, chunksize=500)))


def _ident_map(smiles, workers):
    from casmi.metric import identity
    smiles = list(dict.fromkeys(s for s in smiles if isinstance(s, str)))
    if workers <= 1:
        return dict(zip(smiles, map(identity, smiles)))
    with get_context('fork').Pool(workers) as p:
        return dict(zip(smiles, p.map(identity, smiles, chunksize=200)))


def _q(x, qs=(0.05, 0.5, 0.95)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {f'p{int(q * 100):02d}': float(np.quantile(x, q)) for q in qs} if len(x) else {}


# ----------------------------------------------------------------------------------------------------- exports
def family_frames(topn_specs, oof_path):
    """Yield (family, export dir, cands + molecules + out-of-fold cv) in the order ltr_union_cv concatenated them."""
    from casmi.validation import CLASS_KEYS_V31
    oof = pd.read_parquet(oof_path, columns=['variant', 'seed', 'molecule_id', 'smiles', 'cv'])
    off = 0
    for spec in topn_specs:
        fam, _, d = spec.partition('=')
        d = Path(d)
        cands = pd.read_parquet(d / 'cands.parquet')
        o = oof.iloc[off:off + len(cands)]
        off += len(cands)
        if not ((o['variant'].to_numpy() == fam).all() and (o['smiles'].to_numpy() == cands['smiles'].to_numpy()).all()
                and (o['molecule_id'].to_numpy() == cands['molecule_id'].to_numpy()).all()):
            raise SystemExit(f'{fam}: oof rows are not aligned with {d}/cands.parquet')
        mols = pd.read_parquet(d / 'molecules.parquet')
        yield fam, d, cands, o['cv'].to_numpy(float), mols, CLASS_KEYS_V31


def family_audit(fam, cands, cv, mols, class_keys, workers) -> dict:
    from ltr_offline_cv import list_rr
    df = cands.copy()
    df['cv'] = cv
    m = mols[['seed', 'molecule_id', 'cls', 'truth', 'first']]
    df = df.merge(m, on=MOL, how='left', sort=False)
    df['cname'] = df['cls'].map(lambda c: class_keys.get(int(c), str(c)))
    df['kind'] = _kind(df)
    res = {'rows': int(len(df)), 'molecules': int(len(mols))}

    # ---- per-molecule lists: rr, ties, short lists
    per = []
    for (seed, mid), g in df.groupby(MOL, sort=False):
        ids = [None if not isinstance(i, str) else i for i in g['ident']]
        truth, first = g['truth'].iat[0], json.loads(g['first'].iat[0])
        sc = g['cv'].to_numpy(float)
        opt, pes, tied = tie_rr(ids, sc, truth)
        sl = shortlist_stats(first, ids, sc)
        per.append(dict(seed=seed, molecule_id=mid, cname=g['cname'].iat[0], truth=truth,
                        rr_none=list_rr([], ids, sc, truth), rr_pfx=list_rr(first, ids, sc, truth),
                        rr_pfx_inf=list_rr(first, ids, sc, truth, shortlist=10 ** 9),
                        rr_opt=opt, rr_pes=pes, tied=tied, **sl))
    per = pd.DataFrame(per)
    # molecules present in molecules.parquet but without candidate rows (n_cands == 0)
    res['mol_without_rows'] = int(len(mols) - len(per))

    # ---- identity twins
    d = df[df['ident'].notna()].copy()
    gk = ['seed', 'molecule_id', 'ident']
    d['gsize'] = d.groupby(gk, sort=False)['smiles'].transform('size')
    dup = d[d['gsize'] > 1].copy()
    std = _std_map(dup['smiles'].tolist(), workers)
    dup['std'] = dup['smiles'].map(std)
    for k in 'plg':
        dup[f'k_{k}'] = (dup['kind'] == k).astype(int)
    aggs = dict(n=('smiles', 'size'), n_smiles=('smiles', 'nunique'), n_std=('std', 'nunique'),
                n_p=('k_p', 'sum'), n_l=('k_l', 'sum'), n_g=('k_g', 'sum'), cname=('cname', 'first'),
                is_truth=('is_truth', 'any'))
    for c in INFO_COLS:
        if c in dup.columns:
            aggs[f'{c}_max'] = (c, 'max')
            aggs[f'{c}_min'] = (c, 'min')
    grp = dup.groupby(gk, sort=False).agg(**aggs).reset_index()
    grp['comp'] = grp['n_p'].astype(str) + 'p' + grp['n_l'].astype(str) + 'l' + grp['n_g'].astype(str) + 'g'
    for c in INFO_COLS:
        if f'{c}_max' in grp:
            grp[f'{c}_differs'] = (grp[f'{c}_max'].fillna(-1e9) - grp[f'{c}_min'].fillna(-1e9)).abs() > 1e-9
    # split library evidence: a library-only row carries the cosine, a pool row of the same identity has none
    has_l = dup[(dup['kind'] == 'l') & (dup['lib_cos'] > 0)].groupby(gk)['lib_cos'].max().rename('l_cos')
    p0 = dup[(dup['kind'] == 'p')].groupby(gk)['lib_cos'].max().rename('p_cos')
    grp = grp.merge(has_l, on=gk, how='left').merge(p0, on=gk, how='left')
    grp['split_lib'] = grp['l_cos'].notna() & grp['p_cos'].notna() & (grp['p_cos'].fillna(0) <= 0)

    # survivor of each truth twin group = the row with the highest out-of-fold score (what list_rr / assemble keep)
    tdup = dup[dup['is_truth']]
    surv = tdup.loc[tdup.groupby(gk, sort=False)['cv'].idxmax()]
    gmax = tdup.groupby(gk, sort=False)[[c for c in INFO_COLS if c in tdup]].max()
    sv = surv.set_index(gk)[[c for c in INFO_COLS if c in tdup]]
    poorer = (sv.fillna(-1e9) < gmax.loc[sv.index].fillna(-1e9) - 1e-9)

    by = {}
    for cname, pc in per.groupby('cname'):
        gc = grp[grp['cname'] == cname]
        mols_dup = gc.groupby(['seed', 'molecule_id']).size()
        tg = gc[gc['is_truth']]
        keys_c = set(zip(pc['seed'], pc['molecule_id']))
        pr = poorer[[(s, mm) in keys_c for s, mm, _ in poorer.index]] if len(poorer) else poorer
        split_t = tg[tg['split_lib']]
        split_keys = set(zip(split_t['seed'], split_t['molecule_id']))
        pcs = pc.assign(split=[(s, mm) in split_keys for s, mm in zip(pc['seed'], pc['molecule_id'])])
        b = {
            'n': int(len(pc)), 'mrr_none': float(pc['rr_none'].mean()), 'mrr_pfx': float(pc['rr_pfx'].mean()),
            'mrr_opt_ties': float(pc['rr_opt'].mean()), 'mrr_pes_ties': float(pc['rr_pes'].mean()),
            'n_truth_tied': int(pc['tied'].sum()),
            'n_short_lt25_shortlist': int((pc['n_distinct_shortlist'] < 25).sum()),
            'n_short_lt25_all': int((pc['n_distinct_all'] < 25).sum()),
            'n_short_due_to_shortlist': int(((pc['n_distinct_shortlist'] < 25) & (pc['n_distinct_all'] >= 25)).sum()),
            'mean_dup_in_shortlist': float(pc['dup_in_shortlist'].mean()),
            'mrr_pfx_shortlist_inf': float(pc['rr_pfx_inf'].mean()),
            'n_lost_by_shortlist': int(((pc['rr_pfx'] == 0) & (pc['rr_pfx_inf'] > 0)).sum()),
            'twin_groups': int(len(gc)), 'mol_with_twins': int(len(mols_dup)),
            'twin_groups_per_mol_with': float(mols_dup.mean()) if len(mols_dup) else 0.0,
            'twin_comp': {k: int(v) for k, v in gc['comp'].value_counts().head(8).items()},
            'twin_groups_multi_std': int((gc['n_std'] > 1).sum()),
            'twin_groups_same_std_diff_smiles': int(((gc['n_std'] == 1) & (gc['n_smiles'] > 1)).sum()),
            'twin_differs': {c: int(gc[f'{c}_differs'].sum()) for c in INFO_COLS if f'{c}_differs' in gc},
            'twin_split_lib': int(gc['split_lib'].sum()),
            'truth_twin_groups': int(len(tg)),
            'truth_twin_comp': {k: int(v) for k, v in tg['comp'].value_counts().head(8).items()},
            'truth_twin_multi_std': int((tg['n_std'] > 1).sum()),
            'truth_survivor_poorer_any': int(pr.any(axis=1).sum()) if len(pr) else 0,
            'truth_survivor_poorer': {c: int(pr[c].sum()) for c in pr.columns} if len(pr) else {},
            'truth_split_lib': int(len(split_t)),
            'truth_split_lib_cos_ge_tau': int((split_t['l_cos'] >= 0.8).sum()),
            'truth_split_lib_not_rank1_none': int((pcs['split'] & (pcs['rr_none'] < 1)).sum()),
            'truth_split_lib_not_rank1_pfx': int((pcs['split'] & (pcs['rr_pfx'] < 1)).sum()),
            'truth_split_lib_mrr_none': float(pcs.loc[pcs['split'], 'rr_none'].mean()) if pcs['split'].any() else None,
        }
        # check 3: truth identity rows left in the list, excluded rows
        rows_c = df[df['cname'] == cname]
        tr = rows_c[rows_c['is_truth']]
        b['truth_rows_by_kind'] = {k: int(v) for k, v in tr['kind'].value_counts().items()}
        b['mol_truth_in_list_by_kind'] = {k: int(tr.loc[tr['kind'] == k, ['seed', 'molecule_id']].drop_duplicates().shape[0])
                                          for k in 'plg'}
        ex = rows_c[rows_c['excluded'].astype(bool)]
        b['excluded_rows_by_kind'] = {k: int(v) for k, v in ex['kind'].value_counts().items()}
        # check 6: mass error of the truth's pool rows (ppm, pool mono mass vs the window centre)
        b['truth_mass_err_ppm'] = _q(tr.loc[tr['kind'] == 'p', 'mass_err_ppm']) if 'mass_err_ppm' in tr else {}
        by[cname] = b
    res['by_class'] = by
    examples = grp[grp['is_truth'] & grp['split_lib']].head(10)
    res['examples_truth_split_lib'] = examples[gk + ['comp', 'l_cos', 'p_cos', 'n_std']].astype(str).to_dict('records')
    ex_multi = dup[dup.set_index(gk).index.isin(grp.loc[grp['n_std'] > 1].set_index(gk).index[:5])]
    res['examples_multi_std'] = ex_multi[gk + ['smiles', 'std', 'kind', 'lib_cos', 'pop', 'in_coconut']].astype(str).to_dict('records')[:20]
    return res, per


def cmd_exports(a):
    out = {'topn': a.topn, 'oof': a.oof}
    pers = []
    for fam, d, cands, cv, mols, ck in family_frames(a.topn, a.oof):
        print(f'{fam}: {len(cands)} rows', flush=True)
        res, per = family_audit(fam, cands, cv, mols, ck, a.workers)
        out[fam] = res
        pers.append(per.assign(variant=fam))
        if a.merged_dir:
            for tag, mask in (('M1', cands['is_generated'].fillna(0).to_numpy(float) == 0), ('M2', None)):
                od = Path(a.merged_dir) / f'{tag}_{fam}'
                if od.exists():
                    raise SystemExit(f'{od} exists; refusing to overwrite')
                od.mkdir(parents=True)
                mg = merge_twins(cands, mask)
                changed = {c: int((~np.isclose(mg[c].to_numpy(float), cands[c].to_numpy(float), equal_nan=True)).sum())
                           for c in INFO_COLS if c in cands}
                mg.to_parquet(od / 'cands.parquet', index=False)
                mols.to_parquet(od / 'molecules.parquet', index=False)
                out.setdefault('merged', {})[f'{tag}_{fam}'] = {'dir': str(od), 'changed_rows': changed}
                print(f'  {tag}: {changed}', flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    if a.per_molecule:
        pd.concat(pers, ignore_index=True).to_parquet(a.per_molecule, index=False)
    print(f'-> {a.out}', flush=True)


# -------------------------------------------------------------------------------------------------------- pool
G = {}


def _c3_task(key):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.metric import identity, std_ik14
    from casmi.ranker import PPM_LADDER, molecule_mass
    group, ex14, t_smi = G['tasks'][key]
    idx = G['idx']
    t_id = identity(t_smi)
    mol = Chem.MolFromSmiles(t_smi)
    formula = CalcMolFormula(mol) if mol is not None else None
    mass = molecule_mass(group)
    tol, pool, raw = None, None, None
    for tol in PPM_LADDER:
        raw = idx.query(mass, tol)
        pool = raw[~raw['ik14'].isin(ex14)]
        if len(pool):
            break
    same = pool[pool['formula'] == formula]
    twins = [(ik, s) for ik, s in zip(same['ik14'], same['smiles']) if identity(s) == t_id]
    hidden = raw[raw['ik14'].isin(ex14)]
    hid_ids = [identity(s) for s in hidden['smiles']]
    rule = (pool['pop'].to_numpy(float))   # rule score of pool rows without library/analog evidence
    twin_rank = [int((rule > float(pool.loc[pool['ik14'] == ik, 'pop'].iat[0])).sum()) for ik, _ in twins]
    return {'key': key, 'tol': tol, 'n_pool': int(len(pool)), 'n_same_formula': int(len(same)),
            'n_twins': len(twins), 'twin_pop_rank': twin_rank, 'twins': twins[:3],
            'truth_std': std_ik14(t_smi), 'ex14': sorted(ex14), 'n_hidden': int(len(hidden)),
            'n_hidden_other_identity': int(sum(i != t_id for i in hid_ids)),
            'truth_std_in_window': bool(len(hidden))}


def cmd_pool(a):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from casmi.candidates import CandidateIndex
    from casmi.chem import ADDUCT_DELTA, formula_mass
    from casmi.data import ELECTRON, iter_spectra
    from casmi.metric import std_ik14
    from casmi.validation import CLASS_KEYS_V31, Holdout
    out = {}
    meta = pd.read_parquet(Path(a.library) / 'meta.parquet', columns=['row', 'ik', 'smiles', 'ingest_lib'])
    std = _std_map(meta['smiles'].unique().tolist(), a.workers)
    meta['std'] = meta['smiles'].map(std)
    print(f'library: {len(meta)} rows, {meta["smiles"].nunique()} smiles, {meta["ik"].nunique()} identities', flush=True)
    keys = pq.read_table(a.candidates, columns=['ik14'])['ik14']
    lib_std = pd.unique(meta['std'].dropna())
    import pyarrow as pa
    in_pool = set(pc.unique(keys.filter(pc.is_in(keys, value_set=pa.array(lib_std)))).to_pylist())
    del keys
    meta['std_in_pool'] = meta['std'].isin(in_pool)
    ik_has_pool = meta.groupby('ik')['std_in_pool'].transform('any')
    n_std = meta.groupby('ik')['std'].transform('nunique')
    split_rows = meta['ik'].notna() & ik_has_pool & ~meta['std_in_pool']
    out['library'] = {
        'rows': int(len(meta)), 'identities': int(meta['ik'].nunique()),
        'identities_multi_std': int(meta.loc[n_std > 1, 'ik'].nunique()),
        'rows_of_multi_std_identities': int((n_std > 1).sum()),
        'identities_with_std_in_pool': int(meta.loc[ik_has_pool, 'ik'].nunique()),
        'identities_no_std_in_pool': int(meta.loc[~ik_has_pool, 'ik'].nunique()),
        'rows_std_not_in_pool_but_identity_is': int(split_rows.sum()),
        'identities_with_such_rows': int(meta.loc[split_rows, 'ik'].nunique()),
        'rows_std_not_in_pool_but_identity_is_by_lib': {k: int(v) for k, v in
                                                        meta.loc[split_rows, 'ingest_lib'].value_counts().items()},
        'examples': meta.loc[split_rows, ['ik', 'smiles', 'std', 'ingest_lib']].drop_duplicates('ik').head(10)
        .astype(str).to_dict('records')}
    print(json.dumps(out['library'])[:800], flush=True)

    # holdout exclusions
    by_ik = meta.groupby('ik')['row'].apply(np.asarray)
    by_std = meta.groupby('std')['row'].apply(np.asarray)
    row_ik = meta.set_index('row')['ik']
    tasks, lib_check = {}, {}
    for spec in a.holdouts:
        fam, _, paths = spec.partition('=')
        for p in paths.split(','):
            h = Holdout.load(p)
            q = h.queries
            truth = q.groupby('molecule_id').agg(cls=('cls', 'first'), smi=('truth_smiles', 'first'))
            ids = _ident_map(truth['smi'].tolist(), a.workers)
            for mid, cls, smi in truth.itertuples():
                cname = f'{fam}:' + CLASS_KEYS_V31.get(int(cls), str(cls))
                t_id = ids.get(smi)
                ex_rows = set(np.asarray(h.exclude_rows.get(mid, []), np.int64).tolist())
                own = by_ik.get(t_id, np.zeros(0, np.int64))
                c = lib_check.setdefault(cname, {'n': 0, 'mol_truth_rows_visible': 0, 'truth_rows_visible': 0,
                                                 'mol_same_std_other_identity_visible': 0,
                                                 'same_std_other_identity_rows_visible': 0})
                c['n'] += 1
                if int(cls) != 1:
                    vis = [r for r in own.tolist() if r not in ex_rows]
                    c['truth_rows_visible'] += len(vis)
                    c['mol_truth_rows_visible'] += bool(vis)
                    s14 = std_ik14(smi)
                    other = [r for r in by_std.get(s14, np.zeros(0, np.int64)).tolist()
                             if r not in ex_rows and row_ik.get(r) != t_id]
                    c['same_std_other_identity_rows_visible'] += len(other)
                    c['mol_same_std_other_identity_visible'] += bool(other)
                if int(cls) == 3:
                    g = q[q['molecule_id'] == mid]
                    tasks[f'{fam}|{p}|{mid}'] = (g, set(h.exclude_ik14.get(mid, set())), smi)
    out['library_exclusion'] = lib_check
    print(json.dumps(lib_check), flush=True)

    G['tasks'] = tasks
    G['idx'] = CandidateIndex(a.candidates)
    with get_context('fork').Pool(a.workers) as p:
        res = p.map(_c3_task, sorted(tasks), chunksize=4)
    c3 = {}
    for r in res:
        fam = r['key'].split('|')[0]
        c = c3.setdefault(fam, {'n': 0, 'mol_with_pool_twin': 0, 'pool_twins': 0, 'mol_truth_std_in_window': 0,
                                'mol_hidden_other_identity': 0, 'hidden_rows': 0, 'hidden_other_identity_rows': 0,
                                'twin_pop_rank': [], 'examples': []})
        c['n'] += 1
        c['mol_with_pool_twin'] += r['n_twins'] > 0
        c['pool_twins'] += r['n_twins']
        c['mol_truth_std_in_window'] += r['truth_std_in_window']
        c['hidden_rows'] += r['n_hidden']
        c['hidden_other_identity_rows'] += r['n_hidden_other_identity']
        c['mol_hidden_other_identity'] += r['n_hidden_other_identity'] > 0
        c['twin_pop_rank'] += r['twin_pop_rank']
        if r['n_twins'] and len(c['examples']) < 8:
            c['examples'].append({k: r[k] for k in ('key', 'truth_std', 'twins', 'n_pool')})
    for c in c3.values():
        rk = np.asarray(c.pop('twin_pop_rank'), float)
        c['twin_pop_rank_quantiles'] = _q(rk) if len(rk) else {}
        c['twins_within_rule_top800'] = int((rk < 800).sum())
    out['c3_pool'] = c3
    print(json.dumps(c3, default=str)[:1500], flush=True)

    # precursor mass error of the train rows
    cols = ['precursor_mz', 'adduct', 'ionization_mode', 'molecular_formula', 'ingest_lib', 'instrument_type']
    fm_cache, parts = {}, []
    for b in iter_spectra(a.train, cols, offset_libs=()):
        for f in b['molecular_formula'].unique():
            if f not in fm_cache:
                fm_cache[f] = formula_mass(f)
        fm = b['molecular_formula'].map(fm_cache).astype(float)
        delta = b['adduct'].map(ADDUCT_DELTA)
        ok = fm.notna() & delta.notna()
        b = b[ok]
        neutral = b['precursor_mz'].to_numpy(float) - delta[ok].to_numpy(float)
        fmv = fm[ok].to_numpy(float)
        parts.append(pd.DataFrame({'lib': b['ingest_lib'].to_numpy(), 'mode': b['ionization_mode'].to_numpy(),
                                   'inst': b['instrument_type'].astype(str).to_numpy(),
                                   'ppm': (neutral - fmv) / fmv * 1e6,
                                   'ppm_ecorr': (neutral - ELECTRON - fmv) / fmv * 1e6}))
    me = pd.concat(parts, ignore_index=True)
    rows = {}
    for (lib, mode), g in me.groupby(['lib', 'mode']):
        if len(g) < 50:
            continue
        x = g['ppm'].to_numpy()
        rows[f'{lib}|{mode}'] = {'n': int(len(g)), **{k: round(v, 3) for k, v in _q(x).items()},
                                 'median_ecorr': round(float(np.median(g['ppm_ecorr'])), 3),
                                 'frac_abs_gt10': round(float((np.abs(x) > 10).mean()), 4),
                                 'frac_abs_gt20': round(float((np.abs(x) > 20).mean()), 4),
                                 'frac_abs_gt50': round(float((np.abs(x) > 50).mean()), 4)}
    out['train_precursor_ppm'] = rows
    tims = me[me['inst'].str.contains('tims|TIMS|timsTOF', regex=True)]
    out['train_precursor_ppm_timstof'] = {f'{lib}|{mode}': {'n': int(len(g)), **_q(g['ppm']),
                                                             'median_ecorr': float(np.median(g['ppm_ecorr']))}
                                          for (lib, mode), g in tims.groupby(['lib', 'mode']) if len(g) >= 20}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(f'-> {a.out}', flush=True)


# -------------------------------------------------------------------------------------------------------- subs
def cmd_subs(a):
    out = {}
    files = sorted({str(p) for g in a.csv for p in Path('/').glob(g.lstrip('/'))})
    allsmi = []
    frames = {}
    for f in files:
        s = pd.read_csv(f)
        frames[f] = s
        for field in s['smiles'].astype(str):
            allsmi += field.split(';')
    ids = _ident_map(allsmi, a.workers)
    for f, s in frames.items():
        n_g, n_dup, n_bad = [], 0, 0
        for field in s['smiles'].astype(str):
            gs = field.split(';')
            n_g.append(len(gs))
            keys = [ids.get(x) for x in gs]
            n_bad += sum(k is None for k in keys)
            v = [k for k in keys if k is not None]
            n_dup += len(v) - len(set(v))
        n_g = np.asarray(n_g)
        out[f] = {'rows': int(len(s)), 'mean_guesses': float(n_g.mean()), 'rows_lt25': int((n_g < 25).sum()),
                  'rows_eq1': int((n_g == 1).sum()), 'guess_hist_lt25': {int(k): int(v) for k, v in
                                                                          zip(*np.unique(n_g[n_g < 25], return_counts=True))},
                  'dup_identity_guesses': int(n_dup), 'unparseable_guesses': int(n_bad),
                  'rows_fallback_C': int((s['smiles'] == 'C').sum())}
        print(f, out[f], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------------------------------- combine
def cmd_combine(a):
    out = {'job': a.job}
    for p in a.parts:
        name, _, path = p.partition('=')
        out[name] = json.loads(Path(path).read_text()) if Path(path).exists() else 'missing'
    for p in a.ltr:
        name, _, path = p.partition('=')
        if not Path(path).exists():
            out.setdefault('ltr', {})[name] = 'missing'
            continue
        r = json.loads(Path(path).read_text())
        out.setdefault('ltr', {})[name] = {c: {k: v for k, v in b.items() if k in ('n', 'cv', 'cv_none', 'cv_none_vs_ref')}
                                           for c, b in r['by_class'].items()}
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(f'-> {a.out}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    e = sp.add_parser('exports')
    e.add_argument('--topn', nargs='+', required=True)
    e.add_argument('--oof', required=True)
    e.add_argument('--merged-dir', default=None)
    e.add_argument('--per-molecule', default=None)
    e.add_argument('--workers', type=int, default=16)
    e.add_argument('--out', required=True)
    p = sp.add_parser('pool')
    p.add_argument('--holdouts', nargs='+', required=True, help='fam=path1,path2,...')
    p.add_argument('--library', default='data/artifacts/library')
    p.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    p.add_argument('--train', default='data/train.parquet')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--out', required=True)
    s = sp.add_parser('subs')
    s.add_argument('--csv', nargs='+', required=True, help='absolute glob patterns')
    s.add_argument('--workers', type=int, default=16)
    s.add_argument('--out', required=True)
    c = sp.add_parser('combine')
    c.add_argument('--job', required=True)
    c.add_argument('--parts', nargs='+', required=True)
    c.add_argument('--ltr', nargs='*', default=[])
    c.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd != 'combine' and Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    {'exports': cmd_exports, 'pool': cmd_pool, 'subs': cmd_subs, 'combine': cmd_combine}[a.cmd](a)


if __name__ == '__main__':
    main()
