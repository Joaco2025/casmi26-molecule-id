"""Virtual natural-product tier: every one-step derivative of every known natural product, built once offline.

Parents: COCONUT members of the candidate pool and LOTUS structures (deduplicated by standard InChIKey first
block, parents above --max-mass skipped). Each parent goes through casmi.generate.one_step_products (methyl / OH /
oxo / H2 / glycoside / acetyl attach and detach, one edit), capped per parent.

Subcommands (run through sbatch, never on the login node):
  inspect    schemas and value counts of the inputs (OOF, holdout queries, pool metadata)
  parents    -> <out>/parents.parquet
  enumerate  -> <out>/raw/part-*.parquet (one row per route: product x parent) + <out>/stats/part-*.parquet
  finalize   -> <out>/tier.parquet: one row per product ik14, sorted by mono_mass, with n_routes, n_parents and
                in_pool (the product's ik14 is already a pool row: not novel)
  recall     harness truths (class 3 and class 2) against the raw routes -> JSON report

Nothing is ever overwritten: every output path must not exist yet.
"""
import argparse
import json
import os
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from casmi.chem import formula_mass
from casmi.generate import TIER_V2_EDITS, formula_counts, one_step_products
from casmi.metric import identity, std_ik14

RDLogger.DisableLog('rdApp.*')

RAW_COLUMNS = ['smiles', 'ik14', 'mono_mass', 'formula', 'edit', 'parent_ik14']
EDIT_SETS = {'v1': None, 'v2': TIER_V2_EDITS}   # None = one_step_products' default (the v1 tier)
RAW_SCHEMA = pa.schema([('smiles', pa.string()), ('ik14', pa.string()), ('mono_mass', pa.float64()),
                        ('formula', pa.string()), ('edit', pa.string()), ('parent_ik14', pa.string())])


# ------------------------------------------------------------------------------------------------ pure functions

def product_rows(parent_smiles, parent_ik14, cap: int = 300, edits=None) -> list:
    """One-step products of a parent as RAW_COLUMNS tuples; charged / isotopic / unparseable products skipped."""
    rows = []
    for smi, edit, mol in one_step_products(parent_smiles, max_products=cap, edits=edits):
        formula = rdMolDescriptors.CalcMolFormula(mol)
        if formula_counts(formula) is None:
            continue
        mass = formula_mass(formula)
        if mass is None:
            continue
        try:
            ik = Chem.MolToInchiKey(mol)[:14]
        except (ValueError, RuntimeError):
            continue
        if len(ik) != 14:
            continue
        rows.append((smi, ik, float(mass), formula, edit, parent_ik14))
    return rows


def merge_parents(frames, max_mass: float = 1500.0) -> pd.DataFrame:
    """[(src, frame with smiles/ik14/mono_mass)] -> one row per ik14 (earlier sources win), mass <= max_mass."""
    parts = [f[['smiles', 'ik14', 'mono_mass']].assign(src=src) for src, f in frames]
    df = pd.concat(parts, ignore_index=True)
    df = df[df['ik14'].notna() & (df['ik14'].str.len() == 14) & df['smiles'].notna()]
    df = df.drop_duplicates('ik14', keep='first')
    df = df[df['mono_mass'].notna() & (df['mono_mass'] <= max_mass)]
    return df.reset_index(drop=True)


def skeleton_key(smiles):
    """Heavy-atom graph without bond orders, aromaticity, charges or H (tautomers share it); None if unparseable."""
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    rw = Chem.RWMol(m)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in rw.GetAtoms():
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    try:
        return Chem.MolToSmiles(rw, canonical=True)
    except (ValueError, RuntimeError):
        return None


def truth_hits(rows: pd.DataFrame, truth_ident, truth_ik14, parent_tani: dict, thr: float = 0.85) -> dict:
    """rows: routes (ident, parent_ik14) of products with the truth's formula. any = some route gives the truth;
    not_self = from a parent other than the truth; strict = from a parent with Tanimoto < thr to the truth."""
    hit = rows[rows['ident'] == truth_ident]
    not_self = hit[hit['parent_ik14'] != truth_ik14]
    tani = not_self['parent_ik14'].map(lambda p: parent_tani.get(p, 1.0)).to_numpy(float)
    strict = not_self[tani < thr]
    return {'any': bool(len(hit)), 'not_self': bool(len(not_self)), 'strict': bool(len(strict)),
            'n_routes': int(len(hit)), 'n_strict_routes': int(len(strict))}


def window_count(masses_sorted, mass: float, ppm: float = 10.0) -> int:
    lo = np.searchsorted(masses_sorted, mass * (1 - ppm * 1e-6), 'left')
    hi = np.searchsorted(masses_sorted, mass * (1 + ppm * 1e-6), 'right')
    return int(hi - lo)


def parse_holdout_name(path):
    m = re.match(r'holdout_(.+)_s(\d+)$', Path(path).name)
    if m is None:
        raise ValueError(f'not a holdout dir: {path}')
    return m.group(1), int(m.group(2))


def _fresh(path) -> Path:
    path = Path(path)
    if path.exists():
        raise SystemExit(f'refusing to overwrite {path}')
    return path


# ------------------------------------------------------------------------------------------------ inspect

def cmd_inspect(args):
    for p in args.paths:
        print(f'==== {p}')
        if Path(p).is_dir():
            p = str(Path(p) / 'queries.parquet')
        if p.endswith('.parquet'):
            pf = pq.ParquetFile(p)
            print(pf.schema_arrow)
            print('rows', pf.metadata.num_rows, 'row_groups', pf.num_row_groups)
            small = pf.read_row_group(0).to_pandas().head(5)
            print(small.to_string()[:3000])
            if pf.metadata.num_rows < 5_000_000:
                df = pf.read().to_pandas()
                for c in df.columns:
                    if df[c].dtype == object and isinstance(df[c].iat[0], str) and df[c].nunique() < 40:
                        print(c, df[c].value_counts().to_dict())
                    elif c == 'cls':
                        print(c, df.drop_duplicates('molecule_id')[c].value_counts().to_dict()
                              if 'molecule_id' in df else df[c].value_counts().to_dict())
                if {'variant', 'cname', 'molecule_id', 'is_truth'} <= set(df.columns):
                    g = df.groupby(['variant', 'cname', 'seed', 'molecule_id'])['is_truth'].max()
                    print('in-list rate', g.groupby(level=[0, 1]).agg(['mean', 'size']).to_string())


# ------------------------------------------------------------------------------------------------ parents

def cmd_parents(args):
    out = _fresh(args.out)
    t0 = time.time()
    coco = pq.read_table(args.candidates, columns=['smiles', 'ik14', 'mono_mass', 'in_coconut'],
                         filters=[('in_coconut', '==', True)]).to_pandas()
    lot = pd.read_csv(args.lotus, usecols=['structure_inchikey', 'structure_smiles_2D',
                                           'structure_molecular_formula'])
    n_lotus_rows = len(lot)
    lot = lot.drop_duplicates('structure_inchikey')
    lot = pd.DataFrame({'smiles': lot['structure_smiles_2D'], 'ik14': lot['structure_inchikey'].str[:14],
                        'mono_mass': lot['structure_molecular_formula'].map(formula_mass)})
    par = merge_parents([('coconut', coco), ('lotus', lot)], max_mass=args.max_mass)
    out.parent.mkdir(parents=True, exist_ok=True)
    par.to_parquet(out, index=False)
    info = {'n_coconut_pool': int(len(coco)), 'n_lotus_rows': int(n_lotus_rows),
            'n_lotus_structures': int(lot['ik14'].nunique()),
            'n_lotus_not_in_coconut': int((par['src'] == 'lotus').sum()), 'n_parents': int(len(par)),
            'max_mass': args.max_mass, 'seconds': round(time.time() - t0, 1)}
    print(json.dumps(info, indent=1))
    (out.parent / 'parents_info.json').write_text(json.dumps(info, indent=1))


# ------------------------------------------------------------------------------------------------ enumerate

def _enum_chunk(task):
    k, smiles, iks, cap, raw_dir, stats_dir, edits = task
    rows, stats = [], []
    for smi, ik in zip(smiles, iks):
        t = time.perf_counter()
        try:
            r = product_rows(smi, ik, cap, EDIT_SETS[edits])
        except Exception:   # noqa: BLE001 - one pathological parent must not sink the run
            r = []
        stats.append((ik, len(r), time.perf_counter() - t))
        rows.extend(r)
    df = pd.DataFrame(rows, columns=RAW_COLUMNS)
    pq.write_table(pa.Table.from_pandas(df, schema=RAW_SCHEMA, preserve_index=False),
                   f'{raw_dir}/part-{k:05d}.parquet', compression='zstd')
    st = pd.DataFrame(stats, columns=['parent_ik14', 'n_products', 'seconds'])
    st.to_parquet(f'{stats_dir}/part-{k:05d}.parquet', index=False)
    return k, len(df), float(st['seconds'].sum())


def cmd_enumerate(args):
    out = Path(args.out)
    raw, stats = _fresh(out / 'raw'), _fresh(out / 'stats')
    par = pd.read_parquet(args.parents)
    n_all = len(par)
    if args.sample_frac < 1.0:
        par = par.sample(frac=args.sample_frac, random_state=args.seed)
    # large parents spread over chunks so no worker gets all the slow ones at the end
    par = par.sample(frac=1.0, random_state=args.seed + 1).reset_index(drop=True)
    raw.mkdir(parents=True)
    stats.mkdir(parents=True)
    tasks = [(k, par['smiles'].iloc[i:i + args.chunk].tolist(), par['ik14'].iloc[i:i + args.chunk].tolist(),
              args.cap, str(raw), str(stats), args.edits) for k, i in enumerate(range(0, len(par), args.chunk))]
    t0 = time.time()
    n_rows, cpu = 0, 0.0
    with get_context('fork').Pool(args.workers) as pool:
        for j, (k, n, s) in enumerate(pool.imap_unordered(_enum_chunk, tasks)):
            n_rows += n
            cpu += s
            if j % max(1, len(tasks) // 50) == 0:
                print(f'[{time.time() - t0:7.0f}s] chunks {j + 1}/{len(tasks)} rows {n_rows:,}', flush=True)
    wall = time.time() - t0
    st = pd.read_parquet(stats)
    raw_bytes = sum(f.stat().st_size for f in raw.glob('*.parquet'))
    scale = n_all / max(1, len(par))
    info = {'edits': args.edits, 'n_parents_total': n_all, 'n_parents_run': int(len(par)), 'sample_frac': args.sample_frac,
            'cap': args.cap, 'workers': args.workers, 'wall_s': round(wall, 1), 'cpu_s': round(cpu, 1),
            'rows': int(n_rows), 'products_per_parent_mean': float(st['n_products'].mean()),
            'products_per_parent_median': float(st['n_products'].median()),
            'frac_parents_at_cap': float((st['n_products'] >= args.cap).mean()),
            'frac_parents_zero': float((st['n_products'] == 0).mean()),
            'sec_per_parent_mean': float(st['seconds'].mean()),
            'sec_per_parent_p99': float(st['seconds'].quantile(0.99)),
            'sec_per_parent_max': float(st['seconds'].max()),
            'raw_bytes': int(raw_bytes), 'bytes_per_row': raw_bytes / max(1, n_rows),
            'extrapolated_rows': int(n_rows * scale), 'extrapolated_raw_gb': raw_bytes * scale / 1e9,
            'extrapolated_cpu_h': cpu * scale / 3600,
            'extrapolated_wall_h_at_workers': cpu * scale / 3600 / args.workers}
    print(json.dumps(info, indent=1))
    (out / 'enumerate_info.json').write_text(json.dumps(info, indent=1))


# ------------------------------------------------------------------------------------------------ finalize

def _duck(args):
    import duckdb
    con = duckdb.connect()
    con.execute(f"SET threads={args.workers}")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{os.environ.get('TMPDIR', '/tmp')}/duck_vt'")
    con.execute("SET preserve_insertion_order=false")
    return con


def cmd_finalize(args):
    out = _fresh(Path(args.out) / 'tier.parquet')
    con = _duck(args)
    t0 = time.time()
    raw = f"{args.out}/raw/*.parquet"
    con.execute(f"""
    COPY (
      WITH g AS (
        SELECT ik14, arg_min(smiles, parent_ik14 || edit) AS smiles, arg_min(mono_mass, parent_ik14 || edit) AS
               mono_mass, arg_min(formula, parent_ik14 || edit) AS formula, arg_min(edit, parent_ik14 || edit) AS
               edit, min(parent_ik14) AS parent_ik14, count(*)::INTEGER AS n_routes,
               count(DISTINCT parent_ik14)::INTEGER AS n_parents
        FROM read_parquet('{raw}') GROUP BY ik14
      ), p AS (SELECT DISTINCT ik14 FROM read_parquet('{args.candidates}'))
      SELECT g.smiles, g.ik14, g.mono_mass, g.formula, g.edit, g.parent_ik14, g.n_routes, g.n_parents,
             (p.ik14 IS NOT NULL) AS in_pool
      FROM g LEFT JOIN p ON g.ik14 = p.ik14 ORDER BY g.mono_mass
    ) TO '{out}' (FORMAT parquet, ROW_GROUP_SIZE 1000000, COMPRESSION zstd)
    """)
    r = con.execute(f"""SELECT count(*), sum(in_pool::INT), sum(n_routes), count(DISTINCT formula)
                        FROM read_parquet('{out}')""").fetchone()
    by_edit = con.execute(f"""SELECT edit, count(*), sum(in_pool::INT) FROM read_parquet('{out}')
                              GROUP BY edit ORDER BY 2 DESC""").fetchall()
    info = {'n_unique': int(r[0]), 'n_in_pool': int(r[1]), 'n_novel': int(r[0] - r[1]), 'n_routes': int(r[2]),
            'n_formulas': int(r[3]), 'tier_bytes': out.stat().st_size, 'seconds': round(time.time() - t0, 1),
            'by_edit': {e: {'n': int(n), 'in_pool': int(p)} for e, n, p in by_edit}}
    print(json.dumps(info, indent=1))
    (Path(args.out) / 'finalize_info.json').write_text(json.dumps(info, indent=1))


# ------------------------------------------------------------------------------------------------ recall

def _skel_many(smiles):
    return [skeleton_key(s) for s in smiles]


def _ident_many(smiles):
    return [identity(s) for s in smiles]


def _pmap(fn, items, workers, chunk=2000):
    items = list(items)
    parts = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    if not parts:
        return []
    with get_context('fork').Pool(workers) as pool:
        res = pool.map(fn, parts)
    return [x for r in res for x in r]


def load_truths(holdout_dirs, classes=(2, 3, 5, 6), any_class=()) -> pd.DataFrame:
    rows = []
    for d in holdout_dirs:
        variant, seed = parse_holdout_name(d)
        q = pd.read_parquet(Path(d) / 'queries.parquet', columns=['molecule_id', 'cls', 'truth_smiles'])
        g = q.groupby('molecule_id', as_index=False).first()
        g = g if variant in any_class else g[g['cls'].isin(classes)]
        g = g.assign(variant=variant, seed=seed)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def _clean_mol(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return m


def _summ(df, col):
    return {'n': int(len(df)), 'rate': float(df[col].mean()) if len(df) else None, 'hits': int(df[col].sum())}


def cmd_recall(args):
    from casmi.fingerprints import morgan_packed, tanimoto_one_to_many
    out_json = _fresh(args.report)
    t0 = time.time()
    tr = load_truths(args.holdouts, any_class=tuple(v for v in args.any_class.split(',') if v))
    uniq = pd.DataFrame({'truth_smiles': tr['truth_smiles'].unique()})
    mols = [_clean_mol(s) for s in uniq['truth_smiles']]
    uniq['formula'] = [rdMolDescriptors.CalcMolFormula(m) if m is not None else None for m in mols]
    uniq['mass'] = uniq['formula'].map(formula_mass)
    uniq['tik'] = uniq['truth_smiles'].map(std_ik14)
    uniq['tid'] = _pmap(_ident_many, uniq['truth_smiles'], args.workers, 50)
    uniq['skel'] = uniq['truth_smiles'].map(skeleton_key)
    print(f'{len(tr)} truth rows, {len(uniq)} unique truths [{time.time() - t0:.0f}s]', flush=True)

    con = _duck(args)
    con.register('tf', pd.DataFrame({'formula': uniq['formula'].dropna().unique()}))
    routes = con.execute(f"""SELECT r.smiles, r.ik14, r.formula, r.edit, r.parent_ik14
                             FROM read_parquet('{args.out}/raw/*.parquet') r JOIN tf USING (formula)""").df()
    print(f'{len(routes):,} routes with a truth formula [{time.time() - t0:.0f}s]', flush=True)
    psmi = routes.drop_duplicates('smiles')[['smiles', 'formula']].reset_index(drop=True)
    psmi['skel'] = _pmap(_skel_many, psmi['smiles'], args.workers)
    keys = set(zip(uniq['formula'], uniq['skel']))
    cand = psmi[[k in keys for k in zip(psmi['formula'], psmi['skel'])]].reset_index(drop=True)
    cand['ident'] = _pmap(_ident_many, cand['smiles'], args.workers, 200)
    print(f'{len(psmi):,} distinct products, {len(cand):,} share formula+skeleton with a truth '
          f'[{time.time() - t0:.0f}s]', flush=True)
    routes = routes.merge(cand[['smiles', 'ident']], on='smiles', how='inner')
    by_ident = {k: g for k, g in routes.groupby('ident')}

    parents = pd.read_parquet(args.parents, columns=['smiles', 'ik14'])
    p_smi = dict(zip(parents['ik14'], parents['smiles']))
    tier = pq.read_table(f'{args.out}/tier.parquet', columns=['mono_mass', 'in_pool', 'formula'])
    masses = tier['mono_mass'].to_numpy()
    novel_masses = masses[~tier['in_pool'].to_numpy(zero_copy_only=False)]
    tier_formula_counts = pd.Series(tier['formula'].to_numpy(zero_copy_only=False)).value_counts()
    del tier

    recs = []
    for r in uniq.itertuples():
        rows = by_ident.get(r.tid, pd.DataFrame(columns=['ident', 'parent_ik14', 'edit']))
        tani = {}
        if len(rows):
            pk = [p for p in rows['parent_ik14'].unique() if p in p_smi]
            if pk:
                t = tanimoto_one_to_many(morgan_packed([r.truth_smiles])[0], morgan_packed([p_smi[p] for p in pk]))
                tani = dict(zip(pk, t.astype(float)))
        h = truth_hits(rows, r.tid, r.tik, tani, args.tani)
        h['edits'] = ';'.join(sorted(set(rows['edit']))) if len(rows) else ''
        h['max_parent_tani'] = max(tani.values()) if tani else np.nan
        h['win_all'] = window_count(masses, r.mass, args.ppm) if r.mass else 0
        h['win_novel'] = window_count(novel_masses, r.mass, args.ppm) if r.mass else 0
        h['n_tier_same_formula'] = int(tier_formula_counts.get(r.formula, 0))
        recs.append({'truth_smiles': r.truth_smiles, **h})
    res = tr.merge(pd.DataFrame(recs), on='truth_smiles', how='left')

    inlist = None
    if args.oof:
        oof = pd.read_parquet(args.oof, columns=['variant', 'seed', 'molecule_id', 'cname', 'is_truth'])
        inlist = oof.groupby(['variant', 'seed', 'molecule_id'], as_index=False)['is_truth'].max() \
            .rename(columns={'is_truth': 'in_list'})
        res = res.merge(inlist, on=['variant', 'seed', 'molecule_id'], how='left')
        res['in_list'] = res['in_list'].astype(float)
    res.to_parquet(Path(args.report).with_suffix('.parquet'), index=False)

    summary = {}
    for (v, c), g in res.groupby(['variant', 'cls']):
        s = {k: _summ(g, k) for k in ('any', 'not_self', 'strict')}
        s['n_unique_truths'] = int(g['truth_smiles'].nunique())
        for col in ('win_all', 'win_novel'):
            s[col] = {'median': float(g[col].median()), 'p95': float(g[col].quantile(0.95)),
                      'mean': float(g[col].mean())}
        s['edits_of_strict_hits'] = g.loc[g['strict'], 'edits'].str.split(';').explode().value_counts().to_dict()
        if 'in_list' in g and g['in_list'].notna().any():
            gl = g[g['in_list'].notna()]
            s['oof'] = {'n': int(len(gl)), 'in_list_rate': float(gl['in_list'].mean()),
                        'strict_and_not_in_list': float((gl['strict'] & (gl['in_list'] == 0)).mean()),
                        'any_and_not_in_list': float((gl['any'] & (gl['in_list'] == 0)).mean()),
                        'union_in_list_or_strict': float(((gl['in_list'] == 1) | gl['strict']).mean()),
                        'strict_given_in_list': float(gl.loc[gl['in_list'] == 1, 'strict'].mean())
                        if (gl['in_list'] == 1).any() else None}
        summary[f'{v}_c{c}'] = s
    info = {'job': os.environ.get('SLURM_JOB_ID'), 'tier_dir': args.out, 'ppm': args.ppm, 'tani_thr': args.tani,
            'n_routes_truth_formula': int(len(psmi)), 'n_tier': int(len(masses)),
            'n_tier_novel': int(len(novel_masses)), 'seconds': round(time.time() - t0, 1), 'summary': summary}
    for f in ('parents_info.json', 'enumerate_info.json', 'finalize_info.json'):
        p = Path(args.out) / f
        if p.exists():
            info[f.replace('.json', '')] = json.loads(p.read_text())
    out_json.write_text(json.dumps(info, indent=1))
    print(json.dumps(summary, indent=1))


def cmd_breakdown(args):
    """Extra cuts of a recall per-molecule parquet (seed spread, same-formula tier counts, parent similarity)."""
    res = pd.read_parquet(args.recall)
    q = [0.5, 0.9, 0.95, 0.99, 1.0]
    out = {}
    for (v, c), g in res.groupby(['variant', 'cls']):
        s = {'strict_by_seed': g.groupby('seed')['strict'].mean().round(3).to_dict(),
             'win_all_q': g['win_all'].quantile(q).round(0).to_dict(),
             'same_formula_q_all': g['n_tier_same_formula'].quantile(q).round(0).to_dict(),
             'same_formula_q_strict': g.loc[g['strict'], 'n_tier_same_formula'].quantile(q).round(0).to_dict(),
             'max_parent_tani_strict_q': g.loc[g['strict'], 'max_parent_tani'].quantile([0.1, 0.5, 0.9]).round(3)
             .to_dict(),
             'n_strict_routes_median': float(g.loc[g['strict'], 'n_strict_routes'].median())
             if g['strict'].any() else None}
        if 'in_list' in g:
            s['strict_rate_in_list'] = float(g.loc[g['in_list'] == 1, 'strict'].mean())
            s['strict_rate_not_in_list'] = float(g.loc[g['in_list'] == 0, 'strict'].mean())
        out[f'{v}_c{c}'] = s
    print(json.dumps(out, indent=1, default=str))
    _fresh(args.report).write_text(json.dumps(out, indent=1, default=str))


def cmd_routes(args):
    """<out>/routes_by_mass.parquet: every route (product x parent) with the product's in_pool flag, sorted by
    mono_mass, so a mass window gives all parents of each product (honest harness filtering)."""
    out = _fresh(Path(args.out) / 'routes_by_mass.parquet')
    con = _duck(args)
    con.execute(f"""
    COPY (SELECT r.smiles, r.ik14, r.mono_mass, r.formula, r.edit, r.parent_ik14, t.in_pool
          FROM read_parquet('{args.out}/raw/*.parquet') r JOIN read_parquet('{args.out}/tier.parquet') t USING (ik14)
          ORDER BY r.mono_mass, r.ik14, r.parent_ik14)
    TO '{out}' (FORMAT parquet, ROW_GROUP_SIZE 1000000, COMPRESSION zstd)""")
    print(json.dumps({'routes_bytes': out.stat().st_size}))


def cmd_timing(args):
    """Kaggle-like cost of the tier at inference: mass-window read (CandidateIndex over tier.parquet) and Morgan
    fingerprints of the window, per molecule, single process; peak RSS."""
    import resource
    from casmi.candidates import CandidateIndex
    from casmi.fingerprints import morgan_packed
    t0 = time.time()
    idx = CandidateIndex(f'{args.out}/tier.parquet')
    t_load = time.time() - t0
    res = pd.read_parquet(args.recall, columns=['cls', 'truth_smiles'])
    smi = res.loc[res['cls'] == 3, 'truth_smiles'].drop_duplicates().sample(args.n, random_state=0)
    masses = [formula_mass(rdMolDescriptors.CalcMolFormula(_clean_mol(s))) for s in smi]
    rows = []
    for m in masses:
        t1 = time.time()
        w = idx.query(m, args.ppm)
        t2 = time.time()
        morgan_packed(w['smiles'].tolist())
        rows.append((len(w), t2 - t1, time.time() - t2))
    df = pd.DataFrame(rows, columns=['n', 'read_s', 'fp_s'])
    info = {'load_index_s': round(t_load, 2), 'n_molecules': len(df),
            'window_median': float(df['n'].median()), 'read_s_mean': float(df['read_s'].mean()),
            'fp_s_mean': float(df['fp_s'].mean()), 'fp_s_p95': float(df['fp_s'].quantile(0.95)),
            'us_per_fp': float(df['fp_s'].sum() / max(1, df['n'].sum()) * 1e6),
            'peak_rss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    print(json.dumps(info, indent=1))
    _fresh(args.report).write_text(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('timing')
    a.add_argument('--out', required=True)
    a.add_argument('--recall', required=True)
    a.add_argument('--report', required=True)
    a.add_argument('--n', type=int, default=100)
    a.add_argument('--ppm', type=float, default=10.0)
    a = sub.add_parser('breakdown')
    a.add_argument('--recall', required=True)
    a.add_argument('--report', required=True)
    a = sub.add_parser('inspect')
    a.add_argument('paths', nargs='+')
    a = sub.add_parser('parents')
    a.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    a.add_argument('--lotus', default='data/external/lotus/260413_frozen_metadata.csv.gz')
    a.add_argument('--max-mass', type=float, default=1500.0)
    a.add_argument('--out', required=True)
    a = sub.add_parser('enumerate')
    a.add_argument('--parents', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--sample-frac', type=float, default=1.0)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--cap', type=int, default=300)
    a.add_argument('--edits', choices=['v1', 'v2'], default='v1', help='v1: ONE_STEP_EDITS; v2: + TIER_EDITS')
    a.add_argument('--chunk', type=int, default=500)
    a.add_argument('--workers', type=int, default=os.cpu_count())
    for name in ('finalize', 'recall', 'routes'):
        a = sub.add_parser(name)
        a.add_argument('--out', required=True, help='tier directory')
        a.add_argument('--candidates', default='data/artifacts/candidates.parquet')
        a.add_argument('--workers', type=int, default=os.cpu_count())
        a.add_argument('--memory-limit', default='100GB')
        if name == 'recall':
            a.add_argument('--parents', required=True)
            a.add_argument('--holdouts', nargs='+', required=True)
            a.add_argument('--oof', default=None)
            a.add_argument('--report', required=True)
            a.add_argument('--ppm', type=float, default=10.0)
            a.add_argument('--tani', type=float, default=0.85)
            a.add_argument('--any-class', default='v31np', help='holdout variants whose molecules count whatever their class')
    args = ap.parse_args()
    {'routes': cmd_routes, 'timing': cmd_timing, 'breakdown': cmd_breakdown, 'inspect': cmd_inspect,
     'parents': cmd_parents, 'enumerate': cmd_enumerate, 'finalize': cmd_finalize, 'recall': cmd_recall}[args.cmd](args)


if __name__ == '__main__':
    main()
