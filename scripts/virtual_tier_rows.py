"""Honest virtual-tier candidate rows for every harness molecule, featured like today's generated candidates.

For each molecule of the feature exports (export_topn_v31.py: runs/2248346/topn = v31, runs/2248731/topn = v2h):

1. tier routes (scripts/virtual_tier.py routes: product x parent, sorted by mass) inside +-ppm of the molecule mass;
2. HONEST: hidden parents = the truth (every class) and, for class 3, every parent with Morgan-r2 Tanimoto >= 0.85
   to the truth. A product survives if at least one parent is not hidden. For non-c3 classes the products whose only
   parent is the truth are kept but flagged (hidden_only = 1) for a sensitivity check; for c3 they are dropped;
3. products already in the pool are dropped (they are pool candidates), except the identities the harness removed
   from this molecule's pool (exclude_ik14: the c3 truth); products whose metric identity is already in the
   molecule's exported list are dropped (identity is computed only for products sharing formula + skeleton with a
   list row or the truth; tautomers share both);
4. features exactly as casmi.gen_rank.finish_rows / casmi.generate.score_rows build generated rows: enc_cos /
   enc_tani (encoder bit probabilities), analog_score / nb_tani_max / nb_tani_top1 (spectral neighbours),
   gen_score = enc_tani + analog_score, gen_rank (0-based by gen_score among the molecule's tier rows), molecule
   columns from the export rows, pool-only features NaN, mass_err_ppm, n_same_formula / frac_same_formula.
   Tier-specific: gen_depth = 1, gen_parent_tani = max Tanimoto to a non-hidden parent, gen_parent_rank = -1 and
   gen_parent_kind = 2 (the parent is a known structure outside the ranked list, like a spectral-analog parent;
   tier_kind = 3 is stored for a sensitivity variant), rule_rank = 800 + 200 + gen_rank (after every pool and
   edit row, as de novo rows);
5. capped to the best --cap rows by gen_score (the cheap pre-score);
6. fragment features (FragScorer) only for the tier rows that enter the top 100 of the production first-stage ranker
   (topn_ranker of the model dir) over export rows + tier rows, the cascade the export applied to its own rows.

Outputs (new dir --out): rows_<fam>.parquet (tier rows) and mols_<fam>.parquet (per-molecule recall chain:
window / honest / not in list / within cap, truth rank by the cheap scorers before the cap).
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.chem import formula_mass  # noqa: E402
from casmi.gen_rank import MOL_COLS, POOL_ONLY_NAN  # noqa: E402
from casmi.metric import identity, std_ik14  # noqa: E402
from virtual_tier import skeleton_key  # noqa: E402

KEYS = ['seed', 'molecule_id']
TIER_RULE_OFFSET = 1000.0      # k (800) + generated top_n (200)
TIER_KIND, TIER_RANK = 2.0, -1.0
CHEAP = ('enc_tani', 'analog_score', 'gen_score')
G = {}


# ---------------------------------------------------------------- pure functions (tests/test_virtual_tier_rows.py)

def honest_products(routes: pd.DataFrame, hidden: set, keep_hidden_only: bool) -> pd.DataFrame:
    """routes (smiles, ik14, mono_mass, formula, parent_ik14, ...) -> one row per product ik14 with `parents` (the
    non-hidden parents; all parents when every one is hidden) and hidden_only (every parent hidden). Products whose
    parents are all hidden are dropped unless keep_hidden_only."""
    if len(routes) == 0:
        return routes.assign(parents=[], hidden_only=[]).iloc[0:0]
    r = routes.assign(_h=routes['parent_ik14'].isin(hidden))
    vis = r[~r['_h']].groupby('ik14', sort=False)['parent_ik14'].agg(list).to_dict()
    allp = r.groupby('ik14', sort=False)['parent_ik14'].agg(list).to_dict()
    out = r.drop_duplicates('ik14').drop(columns=['parent_ik14', '_h']).set_index('ik14')
    out['hidden_only'] = [k not in vis for k in out.index]
    out['parents'] = [vis.get(k, allp[k]) for k in out.index]
    if not keep_hidden_only:
        out = out[~out['hidden_only']]
    return out.reset_index()


def fill_context(rows: pd.DataFrame, base: pd.DataFrame, mass: float) -> pd.DataFrame:
    """Molecule-level and pool-only columns of generated rows (as casmi.gen_rank.finish_rows): MOL_COLS from the
    export's first row, POOL_ONLY_NAN = NaN, lib_cos / lib_matched / in_pool = 0, is_generated = 1, mass_err_ppm from
    the formula, n_same_formula = max over the export's pool rows of that formula, frac = n / n_pool."""
    out = rows.copy()
    first = base.iloc[0]
    for c in MOL_COLS:
        out[c] = float(first[c])
    for c in POOL_ONLY_NAN:
        out[c] = np.nan
    out['lib_cos'], out['lib_matched'], out['in_pool'], out['is_generated'] = 0.0, 0.0, 0.0, 1
    fm = np.array([formula_mass(f) or np.nan for f in out['formula']], float)
    out['mass_err_ppm'] = (fm - mass) / mass * 1e6
    pool = base[base['in_pool'] == 1]
    nsf = pool.groupby('formula')['n_same_formula'].max().to_dict() if len(pool) else {}
    out['n_same_formula'] = [float(nsf.get(f, 0.0)) for f in out['formula']]
    out['frac_same_formula'] = out['n_same_formula'] / max(float(first['n_pool']), 1.0)
    return out


def rank_of(values, is_truth) -> float:
    """1-based rank of the first truth row by descending value (stable), NaN without a truth row."""
    t = np.flatnonzero(np.asarray(is_truth, bool))
    if not len(t):
        return np.nan
    order = np.argsort(-np.asarray(values, float), kind='stable')
    pos = np.empty(len(order), int)
    pos[order] = np.arange(1, len(order) + 1)
    return float(pos[t].min())


# ---------------------------------------------------------------- per molecule

def _window(mass, ppm):
    m = G['r_mass']
    lo = int(np.searchsorted(m, mass * (1 - ppm * 1e-6), 'left'))
    hi = int(np.searchsorted(m, mass * (1 + ppm * 1e-6), 'right'))
    return G['routes'].slice(lo, hi - lo).to_pandas()


def process(task):
    from casmi.fingerprints import morgan_packed, tanimoto_one_to_many
    from casmi.generate import score_rows
    from casmi.ltr import add_relative
    from casmi.ranker import analog_neighbours, molecule_mass
    fam, seed, mid = task
    t0 = time.time()
    h = G['hold'][fam][seed]
    g = G['groups'][fam][(seed, mid)]
    base = G['cands'][fam].get((seed, mid))
    cls = int(g['cls'].iat[0])
    tsmi = g['truth_smiles'].iat[0]
    tid, tik = identity(tsmi), std_ik14(tsmi)
    rec = {'variant': fam, 'seed': seed, 'molecule_id': mid, 'cls': cls}
    if base is None or len(base) == 0:
        rec['error'] = 'no export rows'
        return rec, None
    mass = molecule_mass(g)
    r = _window(mass, G['ppm'])
    rec['n_routes'] = len(r)
    # truth anywhere in the raw window (identity, via formula + skeleton)
    tform = G['truth_formula'](tsmi)
    tskel = skeleton_key(tsmi)
    raw_p = r.drop_duplicates('ik14')
    cand_t = raw_p[raw_p['formula'] == tform]
    rec['truth_in_window'] = any(skeleton_key(s) == tskel and identity(s) == tid for s in cand_t['smiles'])
    hidden = {tik}
    if cls == 3:
        tfp = morgan_packed([tsmi])[0]
        sim = tanimoto_one_to_many(tfp, G['pfps'])
        hidden |= set(G['piks'][sim >= G['tani']])
    rec['n_hidden_parents'] = len(hidden)
    ex_ik = h.exclude_ik14.get(mid) or set()
    r = r[(~r['in_pool']) | r['ik14'].isin(ex_ik)]
    p = honest_products(r, hidden, keep_hidden_only=(cls != 3))
    rec['n_honest'] = int((~p['hidden_only']).sum()) if len(p) else 0
    # identity only where it can collide with a list row or the truth
    bsk = G['base_skel'][fam][(seed, mid)]
    keys = set(bsk) | {(tform, tskel)}
    sk = [skeleton_key(s) for s in p['smiles']]
    ident = [identity(s) if (f, k) in keys else 'ik:' + ik for s, f, k, ik in zip(p['smiles'], p['formula'], sk, p['ik14'])]
    p = p.assign(ident=ident)
    list_ids = set(base['ident'].dropna())
    p = p[~p['ident'].isin(list_ids)].drop_duplicates('ident').reset_index(drop=True)
    p['is_truth'] = p['ident'] == tid
    rec['truth_honest_not_in_list'] = bool(p.loc[~p['hidden_only'], 'is_truth'].any()) if len(p) else False
    rec['truth_in_list'] = bool(base['is_truth'].any())
    rec['n_after_dedupe'] = int(len(p))
    if len(p) == 0:
        rec['t'] = time.time() - t0
        return rec, None
    probs = G['enc'][fam].get((seed, mid))
    neigh = analog_neighbours(g, G['analogs'], G['lib'], h.exclude_lib_ik.get(mid))
    fps = morgan_packed(p['smiles'].tolist())
    sc = score_rows(p[['smiles', 'formula']], fps, probs, neigh['smiles'].tolist(), neigh['mcos'].to_numpy(float))
    for c in ('enc_cos', 'enc_tani', 'analog_score', 'nb_tani_max', 'nb_tani_top1', 'gen_score'):
        p[c] = sc[c].to_numpy(float)
    honest = ~p['hidden_only'].to_numpy()
    for c in CHEAP:
        rec[f'truth_rank_{c}'] = rank_of(p.loc[honest, c], p.loc[honest, 'is_truth'])
    # cap by the cheap pre-score
    order = np.argsort(-p['gen_score'].to_numpy(float), kind='stable')[:G['cap']]
    p, fps = p.iloc[order].reset_index(drop=True), fps[order]
    rec['truth_in_cap'] = bool(p.loc[~p['hidden_only'], 'is_truth'].any())
    rec['n_rows'] = int(len(p))
    # parent similarity (max over the parents kept for the product)
    ex = p[['parents']].explode('parents').reset_index()
    pidx = ex['parents'].map(G['pidx']).to_numpy()
    ok = ~pd.isna(pidx)
    tani = np.zeros(len(ex))
    if ok.any():
        a, b = fps[ex['index'].to_numpy()[ok]], G['pfps'][pidx[ok].astype(int)]
        inter = np.bitwise_count(a & b).sum(-1, dtype=np.int64)
        union = np.bitwise_count(a | b).sum(-1, dtype=np.int64)
        tani[ok] = np.divide(inter, union, out=np.zeros(len(inter)), where=union > 0)
    p['gen_parent_tani'] = pd.Series(tani).groupby(ex['index'].to_numpy()).max().reindex(range(len(p))).fillna(0).to_numpy()
    p['n_parents'] = p['parents'].map(len)
    p['gen_depth'], p['gen_parent_rank'], p['gen_parent_kind'] = 1.0, TIER_RANK, TIER_KIND
    p['gen_rank'] = np.arange(len(p), dtype=float)
    p['rule_rank'] = TIER_RULE_OFFSET + p['gen_rank']
    p = fill_context(p, base, mass)
    # fragment features for the tier rows entering the first-stage top 100 over export + tier rows
    from casmi.fragscore import FRAG_BASE, FragScorer
    p[FRAG_BASE] = np.nan
    rk = G['topn_ranker']
    cols = rk.features
    union = pd.concat([base[cols].assign(_t=0), p.reindex(columns=cols).assign(_t=1)], ignore_index=True)
    union = add_relative(union.assign(_grp=0), ['_grp'])
    s0 = rk.predict(union)
    top = np.argsort(-s0, kind='stable')[:G['frag_topn']]
    sel = top[union['_t'].to_numpy()[top] == 1] - len(base)
    rec['n_frag'] = int(len(sel))
    if len(sel):
        fr = FragScorer(**G['scorer']).score(p['smiles'].to_numpy()[sel].tolist(), g)
        p.loc[sel, FRAG_BASE] = fr[FRAG_BASE].to_numpy(float)
    p['frag_selected'] = 0
    p.loc[sel, 'frag_selected'] = 1
    p['seed'], p['molecule_id'], p['variant'] = seed, mid, fam
    keep = ['variant', 'seed', 'molecule_id', 'smiles', 'ik14', 'ident', 'is_truth', 'formula', 'edit', 'n_parents',
            'hidden_only', 'frag_selected'] + [c for c in G['feats'] if c in p.columns and c not in ('variant',)]
    out = p[list(dict.fromkeys(keep))].copy()
    for c in out.columns:
        if out[c].dtype == np.float64:
            out[c] = out[c].astype(np.float32)
    rec['t'] = time.time() - t0
    return rec, out


def _safe(task):
    try:
        return process(task)
    except Exception as exc:   # noqa: BLE001
        import traceback
        return {'variant': task[0], 'seed': task[1], 'molecule_id': task[2],
                'error': f'{exc!r} {traceback.format_exc()[-800:]}'}, None


def _fp_chunk(smiles):
    from casmi.fingerprints import morgan_packed
    return morgan_packed(smiles)


def main():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.analogs import AnalogIndex
    from casmi.gen_rank import load_gen_model
    from casmi.library import SpectralLibrary
    from casmi.validation import Holdout, load_enc_pred
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', nargs='+', required=True, help='fam=export dir')
    ap.add_argument('--holdout-prefix', nargs='+', required=True, help='fam=data/artifacts/holdout_v31_s')
    ap.add_argument('--enc-pred', nargs='+', required=True, help='fam=dir with s<seed>.parquet')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--tier', default='data/artifacts/virtual_tier_v1')
    ap.add_argument('--parents', default=None, help='parents.parquet (default: <tier>/parents.parquet)')
    ap.add_argument('--model', default='data/artifacts/ltr_gen_sel_v1_pop_top100')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--ppm', type=float, default=10.0)
    ap.add_argument('--tani', type=float, default=0.85)
    ap.add_argument('--cap', type=int, default=2000)
    ap.add_argument('--frag-topn', type=int, default=100)
    ap.add_argument('--limit', type=int, default=0, help='first N molecules per family (smoke test)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = [int(s) for s in args.seeds.split(',')]
    topn = dict(s.split('=', 1) for s in args.topn)
    hpre = dict(s.split('=', 1) for s in args.holdout_prefix)
    epd = dict(s.split('=', 1) for s in args.enc_pred)
    feats = json.loads((Path(args.model) / 'features.json').read_text())['features']
    G.update(ppm=args.ppm, tani=args.tani, cap=args.cap, frag_topn=args.frag_topn, feats=feats,
             scorer=dict(max_cuts=3, ppm=15.0, abs_tol=0.002, cache_size=5000),
             topn_ranker=load_gen_model(args.model).topn,
             lib=SpectralLibrary.load(args.library, mmap=True), analogs=AnalogIndex.load(args.analogs, mmap=True),
             hold={}, groups={}, enc={}, cands={}, base_skel={})

    def tform(s):
        m = Chem.MolFromSmiles(s)
        return CalcMolFormula(m) if m is not None else None
    G['truth_formula'] = tform
    # parents: fingerprints and index
    par = pd.read_parquet(args.parents or Path(args.tier) / 'parents.parquet', columns=['smiles', 'ik14'])
    chunks = [par['smiles'].iloc[i:i + 5000].tolist() for i in range(0, len(par), 5000)]
    with mp.get_context('fork').Pool(args.workers) as pool:
        G['pfps'] = np.concatenate(pool.map(_fp_chunk, chunks))
    G['piks'] = par['ik14'].to_numpy().astype(str)
    G['pidx'] = {k: i for i, k in enumerate(G['piks'])}
    print(f'{len(par)} parent fingerprints [{time.time() - t0:.0f}s]', flush=True)
    G['routes'] = pq.read_table(Path(args.tier) / 'routes_by_mass.parquet')
    G['r_mass'] = G['routes']['mono_mass'].to_numpy()
    print(f'{len(G["r_mass"]):,} routes [{time.time() - t0:.0f}s]', flush=True)
    tasks = []
    for fam in topn:
        G['hold'][fam] = {s: Holdout.load(f'{hpre[fam]}{s}') for s in seeds}
        G['groups'][fam] = {(s, m): q for s, h in G['hold'][fam].items() for m, q in h.queries.groupby('molecule_id', sort=False)}
        G['enc'][fam] = load_enc_pred([f'{epd[fam]}/s{s}.parquet' for s in seeds])
        need = list(dict.fromkeys(['seed', 'molecule_id', 'smiles', 'ident', 'is_truth', 'formula', 'in_pool',
                                   'n_same_formula'] + MOL_COLS + G['topn_ranker'].features))
        cands = pd.read_parquet(Path(topn[fam]) / 'cands.parquet', columns=need)
        cands = cands[cands['seed'].isin(seeds)]
        G['cands'][fam] = {k: v.reset_index(drop=True) for k, v in cands.groupby(KEYS, sort=False)}
        G['base_skel'][fam] = {}
        mols = pd.read_parquet(Path(topn[fam]) / 'molecules.parquet', columns=KEYS)
        mols = mols[mols['seed'].isin(seeds)]
        if args.limit:
            mols = mols.groupby('seed').head(max(1, args.limit // len(seeds)))
        tasks += [(fam, int(s), m) for s, m in zip(mols['seed'], mols['molecule_id'])]
        print(f'{fam}: {len(mols)} molecules, {len(cands):,} export rows [{time.time() - t0:.0f}s]', flush=True)
    # skeletons of the export rows (identity collisions), parallel
    tset = set(tasks)
    allk = [(fam, k) for fam in topn for k in G['cands'][fam] if (fam, int(k[0]), k[1]) in tset]
    with mp.get_context('fork').Pool(args.workers) as pool:
        res = pool.map(_skels, [G['cands'][fam][k]['smiles'].tolist() for fam, k in allk], chunksize=20)
    for (fam, k), sk in zip(allk, res):
        G['base_skel'][fam][k] = set(zip(G['cands'][fam][k]['formula'], sk))
    print(f'export skeletons [{time.time() - t0:.0f}s]; {len(tasks)} molecules', flush=True)
    recs, rows = [], {fam: [] for fam in topn}
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, (rec, df) in enumerate(pool.imap_unordered(_safe, tasks, chunksize=2), 1):
            recs.append(rec)
            if df is not None:
                rows[rec['variant']].append(df)
            if i % 500 == 0:
                print(f'  {i}/{len(tasks)} [{time.time() - t0:.0f}s]', flush=True)
    m = pd.DataFrame(recs)
    if 'error' in m and m['error'].notna().any():
        print(f'ERRORS {int(m["error"].notna().sum())}:', m.loc[m['error'].notna(), 'error'].head(3).tolist(), flush=True)
    for fam in topn:
        m[m['variant'] == fam].to_parquet(out / f'mols_{fam}.parquet', index=False)
        if rows[fam]:
            pd.concat(rows[fam], ignore_index=True).to_parquet(out / f'rows_{fam}.parquet', index=False)
    info = {'args': vars(args), 'molecules': len(m), 'errors': int(m['error'].notna().sum()) if 'error' in m else 0,
            'rows': {f: int(sum(len(x) for x in rows[f])) for f in topn}, 'seconds': time.time() - t0,
            'mean_t': float(m['t'].mean()) if 't' in m else None,
            'bytes': {p.name: p.stat().st_size for p in out.glob('*.parquet')}}
    (out / 'meta.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1), flush=True)


def _skels(smiles):
    return [skeleton_key(s) for s in smiles]


if __name__ == '__main__':
    main()
