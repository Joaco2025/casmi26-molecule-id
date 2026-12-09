"""Second-stage re-ranker of the HEAD of the production list (the first K identities), with every side signal at once.

Why: the "rank 1 only" leaderboard diagnostic (59132439) kept 0.275 of the 0.353, so ranks 2-25 are worth 0.078 on the
public test (22 %): many right answers already sit at ranks 2-5. Earlier attempts tried one signal at a time with a
fixed fusion weight (ICEBERG free leader, GLACIER, judge, curated flags, top-10 rerankers). Here a dedicated model is
trained on the head rows with ALL of them, out of fold by identity (the production folds), and the leader is changed
only above a confidence threshold chosen on harness seeds 0-2 and confirmed on seeds 3-4.

  build: head rows of the production OOF order (runs/2250563/oof.parquet), production features from the exports,
         ICEBERG / GLACIER scores, curated non-COCONUT flags, APRIOR log-likelihood, Tanimoto to the leader ...
    head_rerank.py build --scores runs/2250563/oof.parquet --topn v31=runs/2248346/topn v2h=runs/2248731/topn \
        --ice v31=a.parquet,b.parquet v2h=... --gla v31=... v2h=... --curated data/artifacts/curated_e4_v1 \
        --aprior data/artifacts/aprior_v2 --out runs/<job>/head
  eval:  describes the head (where the truth sits, MRR per band, ceilings), trains the second stage per K and
         feature set and evaluates full / locked / thresholded orders, paired against the production order
    head_rerank.py eval --head runs/<job>/head --out reports/lessons/head_rerank_<job>.json

The list is cut exactly as iceberg_fuse_oof.py / ranker.assemble cut it: first SHORTLIST rows by cv, identity
deduplicated (best row per identity), 25 guesses. Molecules whose truth is not in the head keep their base rr."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

KEYS = ['variant', 'seed', 'molecule_id']
SHORTLIST, MAX_OUT, KMAX = 60, 25, 10
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
GUARDS = ('v31:c1', 'v2h:c1', 'v2h:c2')
BANDS = ['1', '2', '3', '4-5', '6-10', '11-25', '26+ in list', 'absent']
CUR_FLAGS = ['in_lotus', 'in_pcl', 'in_chebi', 'in_lmsd']
# evidence columns compared against the leader (candidate minus leader; for the leader row: leader minus rank 2)
# in_coconut is deliberately absent: COCONUT membership is a harness leak for c2/c3 truths, so no NEW feature is
# derived from it (the production column itself stays, as in the production ranker; ablation no_coco drops it)
PAIR_COLS = ['cv', 'lib_cos', 'analog_score', 'nb_tani_max', 'nb_mcos_max', 'pop', 'log_nsid', 'log_npmid',
             'in_pool', 'enc_cos', 'enc_tani', 'fs_score', 'fs_int', 'fs_excess', 'fs_decoy',
             'mass_err_ppm', 'is_generated', 'gen_depth', 'ice', 'ice_z', 'gla', 'gla_z', 'cur4', 'in_lotus',
             'lotus_refs_log', 'ap_full']
Z_COLS = ['lib_cos', 'enc_cos', 'fs_score', 'pop', 'analog_score']
ICE_PREFIX = ('ice', 'gla', 'd_ice', 'd_gla')
CUR_COLS = set(CUR_FLAGS) | {'cur4', 'lotus_refs_log', 'd_cur4', 'd_in_lotus', 'd_lotus_refs_log'}
APR_COLS = {'ap_pos', 'ap_full', 'ap_full_z', 'd_ap_full'}
HEAD_COLS = ['hrank', 'is_leader', 'cv', 'gap_lead', 'gap_next', 'gap_prev', 'cv_z', 'cv_soft', 'n_head',
             'same_formula_lead', 'n_same_formula_head', 'n_same_formula_list', 'tani_ref'] + [f'{c}_hz' for c in Z_COLS]
SIGNAL_COLS = ['ice', 'ice_cov', 'ice_z', 'ice_hrank', 'ice_ncov', 'gla', 'gla_cov', 'gla_z', 'gla_hrank', 'gla_ncov']
CAPACITY = {'small': (dict(num_leaves=7, min_data_in_leaf=50, learning_rate=0.03, feature_fraction=0.7,
                           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0), 300),
            'tiny': (dict(num_leaves=3, min_data_in_leaf=100, learning_rate=0.05, feature_fraction=0.7,
                          bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0), 200)}
RATES = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]


# ------------------------------------------------------------------ the production list
def identity_list(df: pd.DataFrame, shortlist: int = SHORTLIST, max_out: int = MAX_OUT) -> pd.DataFrame:
    """Identity rows of every molecule as the kernel builds its answer: rows by cv (descending, stable), first
    `shortlist` rows, rows without identity skipped, best row per identity, at most `max_out`; column pos = 0.."""
    d = df.sort_values(KEYS + ['cv'], ascending=[True] * len(KEYS) + [False], kind='stable')
    d = d[d.groupby(KEYS, sort=False).cumcount() < shortlist]
    d = d[d['ident'].notna()].drop_duplicates(KEYS + ['ident'], keep='first')
    d = d.assign(pos=d.groupby(KEYS, sort=False).cumcount())
    return d[d['pos'] < max_out].reset_index(drop=True)


def molecule_table(full: pd.DataFrame, lst: pd.DataFrame) -> pd.DataFrame:
    """One row per molecule (sorted by KEYS, integer id m): truth_rank (1..25, 0 = not among the 25 answers),
    base rr, in_list (truth among any candidate row), leader margin cv(rank 1) - cv(rank 2) (NaN with one answer)."""
    first = full.drop_duplicates(KEYS)[KEYS + [c for c in ('cname', 'truth', 'fold') if c in full.columns]]
    mol = first.sort_values(KEYS, kind='stable').reset_index(drop=True)
    mol['m'] = np.arange(len(mol))
    hit = (full['ident'] == full['truth']).groupby([full[k] for k in KEYS]).any().rename('in_list')
    mol = mol.join(hit, on=KEYS)
    t = lst[lst['ident'] == lst['truth']].set_index(KEYS)['pos'].rename('tpos')
    mol = mol.join(t, on=KEYS)
    mol['truth_rank'] = (mol['tpos'].fillna(-1).astype(int) + 1)
    mol['rr'] = np.where(mol['truth_rank'] > 0, 1.0 / np.maximum(mol['truth_rank'], 1), 0.0)
    cv0 = lst[lst['pos'] == 0].set_index(KEYS)['cv'].rename('cv0')
    cv1 = lst[lst['pos'] == 1].set_index(KEYS)['cv'].rename('cv1')
    mol = mol.join(cv0, on=KEYS).join(cv1, on=KEYS)
    mol['margin'] = mol['cv0'] - mol['cv1']
    mol['in_list'] = mol['in_list'].fillna(False).astype(bool)
    return mol.drop(columns=['tpos', 'cv0', 'cv1'])


def band_of(rank, in_list) -> np.ndarray:
    rank, in_list = np.asarray(rank), np.asarray(in_list, bool)
    conds = [rank == 1, rank == 2, rank == 3, (rank >= 4) & (rank <= 5), (rank >= 6) & (rank <= 10),
             (rank >= 11) & (rank <= 25), (rank == 0) & in_list]
    return np.select(conds, BANDS[:-1], default=BANDS[-1])


def ceiling_rr(rank, base_rr, k: int) -> np.ndarray:
    """rr when the truth is promoted to rank 1 whenever it is among the first k answers."""
    rank = np.asarray(rank)
    return np.where((rank >= 1) & (rank <= k), 1.0, np.asarray(base_rr, float))


# ------------------------------------------------------------------ head features
def _grp(h):
    return h.groupby('m', sort=False)


def _z_within(x: pd.Series, m: pd.Series) -> pd.Series:
    """Within-molecule z-score over finite values (NaN stays NaN; a constant group gives 0)."""
    g = x.groupby(m)
    mu, sd = g.transform('mean'), g.transform('std', ddof=0)
    return ((x - mu) / sd.where(sd > 1e-12)).where(x.notna()).fillna(0.0).where(x.notna())


def head_features(h: pd.DataFrame, K: int) -> pd.DataFrame:
    """Head rows (pos < K, sorted by m, pos) plus the within-head features. Needs m, pos, cv; uses ice, gla,
    formula, lotus_refs, ap_full and the Z_COLS when present."""
    f = h[h['pos'] < K].sort_values(['m', 'pos'], kind='stable').reset_index(drop=True)
    g = _grp(f)
    f['hrank'] = f['pos'] + 1
    f['is_leader'] = (f['pos'] == 0).astype(int)
    f['n_head'] = g['pos'].transform('size')
    lead = g['cv'].transform('first')
    f['gap_lead'] = lead - f['cv']
    f['gap_next'] = f['cv'] - g['cv'].shift(-1)
    f['gap_prev'] = g['cv'].shift(1) - f['cv']
    f['cv_z'] = _z_within(f['cv'], f['m'])
    e = np.exp(f['cv'] - g['cv'].transform('max'))
    f['cv_soft'] = e / e.groupby(f['m']).transform('sum')
    for s in ('ice', 'gla'):
        if s not in f.columns:
            continue
        x = f[s].astype(float)
        f[f'{s}_cov'] = x.notna().astype(int)
        f[f'{s}_ncov'] = f[f'{s}_cov'].groupby(f['m']).transform('sum')
        f[f'{s}_z'] = _z_within(x, f['m'])
        f[f'{s}_hrank'] = x.groupby(f['m']).rank(ascending=False, method='min')
    for c in Z_COLS:
        if c in f.columns:
            f[f'{c}_hz'] = _z_within(f[c].astype(float), f['m'])
    if 'ap_full' in f.columns:
        f['ap_full_z'] = _z_within(f['ap_full'].astype(float), f['m'])
    if 'mass_err_ppm' in f.columns:
        # Same-formula rows differ by ~1e-3 ppm depending on where their mass came from (pool mono_mass of PubChem
        # or COCONUT, or the formula mass of a generated row): that is provenance, a harness leak (diag). The head
        # model sees one value per (molecule, formula), rounded to 0.01 ppm, so isomers are exactly equal.
        f['mass_err_raw'] = f['mass_err_ppm']
        if 'formula' in f.columns:
            key = f['formula'].fillna(f['smiles'] if 'smiles' in f.columns else '?')
            f['mass_err_ppm'] = f['mass_err_ppm'].groupby([f['m'], key]).transform('first')
        f['mass_err_ppm'] = f['mass_err_ppm'].round(2)
    if 'formula' in f.columns:
        lf = g['formula'].transform('first')
        f['same_formula_lead'] = (f['formula'] == lf).astype(int)
        f['n_same_formula_head'] = f.groupby(['m', 'formula'], sort=False)['pos'].transform('size')
    if 'is_generated' in f.columns:
        # identity tables recognise harness truths that the harness removed from the pool (c3 truths are generated
        # rows): curated flags exist only on pool / library rows, as scripts/augment_export.py --mask-where is_generated
        gen = f['is_generated'].fillna(0).to_numpy() > 0
        for c in CUR_FLAGS + ['cur4', 'lotus_refs']:
            if c in f.columns:
                f.loc[gen, c] = 0
    if 'lotus_refs' in f.columns:
        f['lotus_refs_log'] = np.log1p(f['lotus_refs'].astype(float))
    return f


def pair_diffs(f: pd.DataFrame, cols) -> pd.DataFrame:
    """d_<c> = candidate minus leader; for the leader, leader minus rank 2 (NaN when the head has one row)."""
    out = f.copy()
    g = out.groupby('m', sort=False)
    for c in cols:
        if c not in out.columns:
            continue
        x = out[c].astype(float)
        lead = x.groupby(out['m']).transform('first')
        second = x.where(out['pos'] == 1).groupby(out['m']).transform('max')
        has2 = g['pos'].transform('size') > 1
        out[f'd_{c}'] = np.where(out['pos'] == 0, np.where(has2, lead - second, np.nan), x - lead)
    return out


COCO_COLS = {'in_coconut', 'd_in_coconut'}
SETS = ('main', 'no_ice', 'no_gla', 'no_cur', 'no_pair', 'plus_apr', 'no_coco', 'no_coco_cur', 'prod_only', 'control_perm')


def feature_set(name: str, cols, prod) -> list:
    """Model columns of a named set: main = production + head + ICEBERG/GLACIER + curated + pairwise (no APRIOR);
    no_ice / no_cur / no_pair / plus_apr ablate or add one group; no_coco drops the production in_coconut column
    (harness leak for c2/c3), no_coco_cur also the curated flags; prod_only = production + head (cv) columns only."""
    if 'in_train' in cols or 'in_train' in prod:
        raise ValueError('in_train is never a feature')
    if name not in SETS:
        raise ValueError(name)
    allowed = set(prod) | set(HEAD_COLS) | set(SIGNAL_COLS) | CUR_COLS | APR_COLS | {c for c in cols if c.startswith('d_')}
    feats = [c for c in cols if c in allowed and c != 'd_in_coconut']
    if name != 'plus_apr':
        feats = [c for c in feats if c not in APR_COLS]
    if name == 'no_ice':
        feats = [c for c in feats if not c.startswith(ICE_PREFIX)]
    elif name == 'no_gla':   # what the GPU kernel has today: ICEBERG only
        feats = [c for c in feats if not c.startswith(('gla', 'd_gla'))]
    elif name == 'no_cur':
        feats = [c for c in feats if c not in CUR_COLS]
    elif name == 'no_pair':
        feats = [c for c in feats if not c.startswith('d_')]
    elif name == 'no_coco':
        feats = [c for c in feats if c not in COCO_COLS]
    elif name == 'no_coco_cur':
        feats = [c for c in feats if c not in COCO_COLS and c not in CUR_COLS]
    elif name == 'prod_only':
        feats = [c for c in feats if c in set(prod) | set(HEAD_COLS)]
    # control_perm: the main columns, trained on shuffled labels (run_one control=True)
    return feats


# ------------------------------------------------------------------ orders and outcomes
def new_ranks(gid, pos, key) -> np.ndarray:
    """1-based rank of every row inside its group ordered by key (descending; +inf first), ties by pos."""
    gid, pos = np.asarray(gid), np.asarray(pos)
    k = np.where(np.isnan(key), -np.inf, np.asarray(key, float))
    o = np.lexsort((pos, -k, gid))
    gs = gid[o]
    starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    first = np.repeat(starts, np.diff(np.r_[starts, len(o)]))
    r = np.empty(len(o), int)
    r[o] = np.arange(len(o)) - first + 1
    return r


def order_key(kind: str, gid, pos, s, pick=None, change=None) -> np.ndarray:
    """full: model order; lock: leader first, model order below; thr: where change[gid] the picked row goes first
    and the model orders the rest (the old leader included), else lock; thr_base: the same but the rest keeps the
    production order."""
    s, pos, gid = np.asarray(s, float).copy(), np.asarray(pos), np.asarray(gid)
    lead = pos == 0
    if kind == 'full':
        return s
    if kind == 'lock':
        s[lead] = np.inf
        return s
    key = s if kind == 'thr' else -pos.astype(float)
    ch = np.asarray(change, bool)[gid]
    key[ch & np.asarray(pick, bool)] = np.inf
    key[~ch & lead] = np.inf
    return key


def outcome(gid, pos, label, rank, base_rank, base_rr, n_mol: int):
    """Per molecule: rr after the head re-order (base rr where the truth is not in the head) and the leader change
    record: changed, rw (right leader lost), wr (wrong leader replaced by the truth)."""
    gid, label, rank = np.asarray(gid), np.asarray(label, bool), np.asarray(rank)
    rr = np.asarray(base_rr, float).copy()
    t = np.flatnonzero(label)
    rr[gid[t]] = 1.0 / rank[t]
    newlead = np.full(n_mol, -1)
    one = np.flatnonzero(rank == 1)
    newlead[gid[one]] = np.asarray(pos)[one]
    changed = newlead > 0
    new_right = np.zeros(n_mol, bool)
    new_right[gid[t]] = rank[t] == 1
    base_right = np.asarray(base_rank) == 1
    ch = pd.DataFrame({'changed': changed, 'rw': changed & base_right, 'wr': changed & new_right})
    return rr, ch


class Boot:
    """Paired cluster bootstrap of class-weighted deltas, identical to casmi.lbstats.class_weighted_bootstrap
    (same units, same draws) but with the resampling matrix built once and reused for every config."""

    def __init__(self, cls, unit, weights: dict, n: int = 1000, seed: int = 0, mask=None):
        cls, unit = np.asarray(cls), np.asarray(unit).astype(str)
        self.mask = np.ones(len(cls), bool) if mask is None else np.asarray(mask, bool)
        cls, unit = cls[self.mask], unit[self.mask]
        self.classes = sorted(set(cls))
        self.weights = weights
        _, self.inv = np.unique(unit, return_inverse=True)
        nu = int(self.inv.max()) + 1
        self.cidx = np.array([self.classes.index(c) for c in cls])
        idx = np.random.default_rng(seed).integers(0, nu, size=(n, nu))
        self.W = np.stack([np.bincount(r, minlength=nu) for r in idx]).astype(float)
        self.cnts = np.zeros((nu, len(self.classes)))
        np.add.at(self.cnts, (self.inv, self.cidx), 1.0)
        self.rep_cnt = self.W @ self.cnts
        self.wv = np.array([weights.get(c, 0.0) for c in self.classes])

    def deltas(self, d) -> dict:
        d = np.asarray(d, float)
        sums = np.zeros_like(self.cnts)
        np.add.at(sums, (self.inv, self.cidx), d)
        means = np.divide(self.W @ sums, self.rep_cnt, out=np.zeros_like(self.rep_cnt), where=self.rep_cnt > 0)
        tot = sums.sum(0) / np.maximum(self.cnts.sum(0), 1)

        def ci(point, reps):
            lo, hi = np.percentile(reps, [2.5, 97.5])
            return {'diff': float(point), 'lo': float(lo), 'hi': float(hi)}
        out = {'v32': ci(tot @ self.wv, means @ self.wv), 'class': {}}
        for j, c in enumerate(self.classes):
            out['class'][c] = ci(tot[j], means[:, j])
        return out


def choose(cands: dict, guards=GUARDS):
    """Name of the config with the largest v3.2 delta among those whose guard classes do not lose (point)."""
    best, val = None, -np.inf
    for name, r in cands.items():
        if any(r['class'].get(g, {'diff': 0.0})['diff'] < 0 for g in guards):
            continue
        if r['v32']['diff'] > val:
            best, val = name, r['v32']['diff']
    return best


# ------------------------------------------------------------------ build
def _pool_map(fn, items, workers: int, chunk: int = 500):
    if workers <= 1 or len(items) < 2 * chunk:
        return list(map(fn, items))
    from multiprocessing import get_context
    with get_context('fork').Pool(workers) as p:
        return p.map(fn, items, chunksize=chunk)


_GEN = None


def _fp(smi):
    global _GEN
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    if _GEN is None:
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if mol is None:
        return None
    return _GEN.GetFingerprint(mol).ToBitString()


def auc(y, s) -> float:
    """Rank AUC of score s for binary y (NaN when one class is missing)."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if y.all() or not y.any():
        return float('nan')
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def zby(v, g) -> np.ndarray:
    s = pd.Series(np.asarray(v, float))
    gg = s.groupby(np.asarray(g))
    return ((s - gg.transform('mean')) / (gg.transform('std', ddof=0) + 1e-9)).to_numpy()


def _signal(paths: dict, col: str) -> pd.DataFrame:
    from iceberg_oof_cands import merge_scores
    parts = []
    for v, spec in paths.items():
        s = merge_scores([pd.read_parquet(p, columns=['seed', 'molecule_id', 'smiles', col]).rename(columns={col: 'ice_ent'})
                          for p in spec.split(',')])
        s['variant'] = v
        parts.append(s.rename(columns={'ice_ent': col}))
    return pd.concat(parts, ignore_index=True)


def build(args):
    from casmi.ltr import group_kfold
    from casmi.metric import std_ik14
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    t0 = time.time()
    topn = dict(s.split('=', 1) for s in args.topn)
    prod = json.loads(Path(args.features).read_text())['features']
    assert 'in_train' not in prod
    full = pd.read_parquet(args.scores, columns=KEYS + ['cname', 'ident', 'smiles', 'truth', 'cv'])
    full = full[full['variant'].isin(topn)].reset_index(drop=True)
    full['fold'] = group_kfold(full['truth'].fillna('?').to_numpy(), args.folds, args.fold_seed)
    print(f'{len(full)} OOF rows; folds by truth identity (group_kfold, {args.folds}, seed {args.fold_seed}) '
          f'{np.bincount(full["fold"]).tolist()} rows', flush=True)
    lst = identity_list(full)
    mol = molecule_table(full, lst)
    head = lst[lst['pos'] < KMAX].merge(mol[KEYS + ['m']], on=KEYS, how='left')
    head['label'] = (head['ident'] == head['truth']).astype(int)
    print(f'{len(mol)} molecules, {len(head)} head rows (K={KMAX}); base rr mean {mol["rr"].mean():.4f} '
          f'({time.time() - t0:.0f} s)', flush=True)
    # production features + formula from the exports, and same-formula identities in the full candidate list
    feats, nsf, spectra = [], [], []
    for v, d in topn.items():
        c = pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles', 'ident', 'formula'] + prod)
        c = c.drop_duplicates(['seed', 'molecule_id', 'smiles'])
        n = c.groupby(['seed', 'molecule_id', 'formula'])['ident'].nunique().rename('n_same_formula_list').reset_index()
        n['variant'] = v
        nsf.append(n)
        want = head.loc[head['variant'] == v, ['seed', 'molecule_id', 'smiles']]
        c = c.drop(columns=['ident']).merge(want, on=['seed', 'molecule_id', 'smiles'], how='inner')
        c['variant'] = v
        feats.append(c)
        sp = pd.read_parquet(Path(d) / 'spectra.parquet', columns=['seed', 'molecule_id', 'adduct', 'ionization_mode'])
        sp['variant'] = v
        spectra.append(sp)
        print(f'  {v}: export joined ({time.time() - t0:.0f} s)', flush=True)
    n0 = len(head)
    head = head.merge(pd.concat(feats, ignore_index=True), on=KEYS + ['smiles'], how='left')
    head = head.merge(pd.concat(nsf, ignore_index=True), on=KEYS + ['formula'], how='left')
    assert len(head) == n0, 'the export join changed the number of head rows'
    print(f'production features missing on {int(head[prod[0]].isna().sum())} head rows', flush=True)
    # ICEBERG / GLACIER
    for col, spec, name in (('ice_ent', args.ice, 'ice'), ('gla_ent', args.gla, 'gla')):
        s = _signal(dict(x.split('=', 1) for x in spec), col).rename(columns={col: name})
        head = head.merge(s, on=KEYS + ['smiles'], how='left')
        assert len(head) == n0
        print(f'{name}: finite on {np.isfinite(head[name].to_numpy(float)).mean():.3f} of the head rows', flush=True)
    # curated (no COCONUT): std_ik14 or the identity in the set, as scripts/curated_channel.py
    smi = head['smiles'].drop_duplicates().tolist()
    ik = dict(zip(smi, _pool_map(std_ik14, smi, args.workers)))
    head['ik14_std'] = head['smiles'].map(ik)
    t = pd.read_parquet(Path(args.curated) / 'curated.parquet')
    want = set(head['ik14_std'].dropna()) | set(head['ident'].dropna())
    t = t[t['ik14'].isin(want)].set_index('ik14')
    for c in CUR_FLAGS:
        s = set(t.index[t[c].to_numpy(bool)])
        head[c] = (head['ik14_std'].isin(s) | head['ident'].isin(s)).astype(int)
    head['cur4'] = head[CUR_FLAGS].max(axis=1)
    refs = t['lotus_refs']
    head['lotus_refs'] = np.maximum(head['ik14_std'].map(refs).fillna(0).to_numpy(), head['ident'].map(refs).fillna(0).to_numpy())
    print(f'curated flags done ({time.time() - t0:.0f} s); cur4 share {head["cur4"].mean():.3f}', flush=True)
    # Tanimoto to the reference (leader; for the leader, rank 2)
    from rdkit import DataStructs
    bits = dict(zip(smi, _pool_map(_fp, smi, args.workers)))
    fps = {s: (DataStructs.CreateFromBitString(b) if b else None) for s, b in bits.items()}
    head = head.sort_values(['m', 'pos'], kind='stable').reset_index(drop=True)
    ref_smi = head.groupby('m')['smiles'].transform('first').where(head['pos'] > 0,
                                                                  head['smiles'].where(head['pos'] == 1).groupby(head['m']).transform('first'))
    head['tani_ref'] = [DataStructs.TanimotoSimilarity(fps[a], fps[b]) if isinstance(b, str) and fps.get(a) is not None and fps.get(b) is not None
                        else np.nan for a, b in zip(head['smiles'], ref_smi)]
    print(f'Tanimoto done ({time.time() - t0:.0f} s)', flush=True)
    # APRIOR
    build_info = {}
    if args.aprior:
        head, build_info['aprior'] = add_aprior(head, pd.concat(spectra, ignore_index=True), Path(args.aprior), args.workers)
        print(f'APRIOR done ({time.time() - t0:.0f} s): {build_info["aprior"]}', flush=True)
    out.mkdir(parents=True)
    head.drop(columns=['ik14_std']).to_parquet(out / 'head.parquet', index=False)
    mol.to_parquet(out / 'mol.parquet', index=False)
    build_info.update({'args': vars(args), 'rows': len(head), 'molecules': len(mol), 'production_features': prod,
                       'seconds': time.time() - t0})
    (out / 'build.json').write_text(json.dumps(build_info, indent=1))
    print(f'-> {out}', flush=True)


def add_aprior(head, spec, model: Path, workers: int):
    """ap_pos / ap_full per head row (scripts/aprior.py score, restricted to the head) and, as a leak check, the
    share of truth rows whose ik14 is in the prior's training exclusion list, per class."""
    import lightgbm as lgb
    from aprior import MODE_OF, MODE_TARGETS, featurize
    from casmi.aprior import pattern_loglik
    info = json.loads((model / 'meta.json').read_text())
    adducts = list(info['adducts'])
    boosters = [lgb.Booster(model_file=str(model / info['adducts'][a]['file'])) for a in adducts]
    uniq = head['smiles'].dropna().unique()
    x = featurize(uniq, workers)
    p = np.stack([b.predict(x, num_threads=workers) for b in boosters], 1)
    row_of = pd.Series(np.arange(len(uniq)), index=uniq)
    idx = head['smiles'].map(row_of).to_numpy(float)
    pattern = {k: (sorted(set(g['adduct'])), sorted(set(g['ionization_mode'])))
               for k, g in spec.groupby(KEYS, sort=False)}
    pos, full = np.full(len(head), np.nan), np.full(len(head), np.nan)
    for k, g in head.groupby(KEYS, sort=False):
        names, modes = pattern.get(k, ([], []))
        names = list(names) + [f'mode:{m}' for m in modes]
        obs = [adducts.index(a) for a in names if a in adducts]
        considered = [j for j, a in enumerate(adducts) if a in MODE_TARGETS or MODE_OF.get(a) in modes]
        rows = g.index.to_numpy()
        ok = np.isfinite(idx[rows])
        if obs and ok.any():
            a, b = pattern_loglik(p[idx[rows][ok].astype(int)], obs, considered)
            pos[rows[ok]], full[rows[ok]] = a, b
    head = head.assign(ap_pos=pos, ap_full=full)
    excl_path = ROOT / info.get('excl', '')
    check = {'finite': float(np.isfinite(full).mean())}
    if excl_path.is_file():
        ex = set(json.loads(excl_path.read_text()).get('ik', []))
        tr = head[head['label'] == 1]
        check['truth_in_exclusion'] = {c: float(g['ik14_std'].isin(ex).mean()) for c, g in tr.groupby('cname')}
    return head, check


# ------------------------------------------------------------------ eval
def lgb_params(cap: str, objective: str, K: int, threads: int):
    p, rounds = CAPACITY[cap]
    p = dict(p, objective=objective, verbose=-1, num_threads=threads, deterministic=True, seed=0)
    if objective == 'lambdarank':
        p.update(metric='ndcg', eval_at=[1, 3], lambdarank_truncation_level=K)
    return p, rounds


def fit(x, y, p, rounds, group=None):
    import lightgbm as lgb
    ds = lgb.Dataset(x, label=y, group=group, free_raw_data=False)
    return lgb.train(p, ds, num_boost_round=rounds)


def gate_frame(f: pd.DataFrame, feats: list) -> pd.DataFrame:
    """Molecule-level gate features: the leader's row, the production rank-2 row (head and pairwise columns) and
    aggregates of the non-leaders; index m."""
    lead = f[f['pos'] == 0].set_index('m')[feats].add_prefix('L_')
    r2cols = [c for c in feats if c.startswith('d_') or c in HEAD_COLS or c in SIGNAL_COLS]
    r2 = f[f['pos'] == 1].set_index('m')[r2cols].add_prefix('R2_')
    nl = f[f['pos'] > 0]
    agg = {}
    for c in ('ice_z', 'gla_z', 'cv_z', 'd_fs_score', 'd_enc_cos', 'd_lib_cos'):
        if c in feats:
            agg[f'NL_{c}_max'] = nl.groupby('m')[c].max()
    if 'cur4' in feats:
        agg['NL_cur4_sum'] = nl.groupby('m')['cur4'].sum()
    return lead.join(r2).join(pd.DataFrame(agg))


def softmax_within(x, gid) -> np.ndarray:
    s = pd.Series(x)
    e = np.exp(s - s.groupby(gid).transform('max'))
    return (e / e.groupby(gid).transform('sum')).to_numpy()


def pick_and_conf(gid, pos, s, n_mol):
    """Best non-leader row (by s) of every molecule and conf = s(best non-leader) - s(leader) (-inf with one row)."""
    s = np.asarray(s, float)
    nl = np.where(np.asarray(pos) > 0, s, -np.inf)
    best = pd.Series(nl).groupby(gid).transform('max').to_numpy()
    pick = (np.asarray(pos) > 0) & (nl == best)
    pick &= ~pd.Series(pick).groupby(gid).cumsum().gt(1).to_numpy()   # one pick per molecule (first by pos)
    conf = np.full(n_mol, -np.inf)
    lead = np.full(n_mol, np.nan)
    lead[gid[np.asarray(pos) == 0]] = s[np.asarray(pos) == 0]
    conf[gid[pick]] = s[pick] - lead[gid[pick]]
    return pick, conf


def run_one(f, mol, feats, K, cap, threads, boot, control: bool = False):
    """Out-of-fold second stage on head rows f (one K, one feature set, one capacity)."""
    gid = f['m'].to_numpy()
    pos = f['pos'].to_numpy()
    y = f['label'].to_numpy()
    fold_m = mol['fold'].to_numpy()
    fold = fold_m[gid]
    n_mol = len(mol)
    has_pos = pd.Series(y).groupby(gid).transform('max').to_numpy() > 0
    x = f[feats].to_numpy(float)
    sa, sb = np.full(len(f), np.nan), np.full(len(f), np.nan)
    ins_a, ins_n = np.zeros(len(f)), np.zeros(len(f))
    g = gate_frame(f, feats)
    gm = g.index.to_numpy()
    gx = g.to_numpy(float)
    tr_rank = mol['truth_rank'].to_numpy()
    in_head = (tr_rank >= 1) & (tr_rank <= K)
    gy = (tr_rank[gm] >= 2).astype(int)
    gok = in_head[gm]
    yt, gyt = y, gy
    if control:   # leak check: training labels shuffled inside each molecule (gate: across molecules)
        rng = np.random.default_rng(12345)
        yt = y[np.lexsort((rng.random(len(y)), gid))]        # f is sorted by m, so blocks line up
        gyt = rng.permutation(gy)
    pc = np.full(n_mol, np.nan)
    pc_in = np.full(n_mol, 0.0)
    pc_n = np.zeros(n_mol)
    imp = np.zeros(len(feats))
    pa, ra = lgb_params(cap, 'lambdarank', K, threads)
    pbin, rb = lgb_params(cap, 'binary', K, threads)
    pg, rg = lgb_params(cap, 'binary', K, threads)
    pg = dict(pg, min_data_in_leaf=max(20, pg['min_data_in_leaf'] // 2))
    for k in range(int(fold_m.max()) + 1):
        tr, te = fold != k, fold == k
        ta = tr & has_pos
        grp = pd.Series(gid[ta]).groupby(gid[ta], sort=False).size().to_numpy()
        ma = fit(x[ta], yt[ta], pa, ra, group=grp)
        imp += ma.feature_importance('gain')
        mb = fit(x[tr], yt[tr], pbin, rb)
        sa[te] = ma.predict(x[te])
        sb[te] = mb.predict(x[te], raw_score=True)
        ins_a[tr] += zby(ma.predict(x[tr]), gid[tr])
        ins_n[tr] += 1
        gtr = (fold_m[gm] != k) & gok
        mg = fit(gx[gtr], gyt[gtr], pg, rg)
        gte = fold_m[gm] == k
        pc[gm[gte]] = mg.predict(gx[gte])
        pc_in[gm[~gte]] += mg.predict(gx[~gte])
        pc_n[gm[~gte]] += 1
    pb = softmax_within(sb, gid)
    base_rank, base_rr = mol['truth_rank'].to_numpy(), mol['rr'].to_numpy()
    res = {'features': len(feats), 'configs': {}}
    imp = imp / max(int(fold_m.max()) + 1, 1)
    res['importance_a'] = dict(sorted(zip(feats, map(float, imp)), key=lambda kv: -kv[1])[:20])

    def score(name, key):
        rk = new_ranks(gid, pos, key)
        rr, ch = outcome(gid, pos, y, rk, base_rank, base_rr, n_mol)
        res['configs'][name] = evaluate(rr, ch, mol, boot)
        return rr

    score('full_a', order_key('full', gid, pos, sa))
    score('full_b', order_key('full', gid, pos, pb))
    score('lock_a', order_key('lock', gid, pos, sa))
    score('lock_b', order_key('lock', gid, pos, pb))
    # train vs OOF (full order of model a, in-sample = mean of the 4 training-fold models' z-scores)
    rk = new_ranks(gid, pos, order_key('full', gid, pos, ins_a / np.maximum(ins_n, 1)))
    rr_in, _ = outcome(gid, pos, y, rk, base_rank, base_rr, n_mol)
    res['train_vs_oof_full_a'] = {'train_v32': weighted(rr_in, mol), 'oof_v32': res['configs']['full_a']['all']['v32_abs'],
                                  'train_by_class': by_class(rr_in, mol)}
    ok = gok
    pin = pc_in[gm] / np.maximum(pc_n[gm], 1)
    res['gate_auc'] = {'oof': auc(gy[ok], pc[gm][ok]), 'train': auc(gy[ok], pin[ok])}
    pick_a, conf_a = pick_and_conf(gid, pos, sa, n_mol)
    pick_b, conf_b = pick_and_conf(gid, pos, pb, n_mol)
    conf_c = np.where(np.isfinite(conf_a), pc, -np.inf)       # gate probability; model a picks the row
    s02 = mol['seed'].isin([0, 1, 2]).to_numpy()
    sweeps = {}
    for mname, pick, conf, srest in (('a', pick_a, conf_a, sa), ('b', pick_b, conf_b, pb), ('c', pick_a, conf_c, sa)):
        fin = conf[s02 & np.isfinite(conf)]
        ts = [(f'r{r:.3f}', float(np.quantile(fin, 1 - r))) for r in RATES]   # target change rate on seeds 0-2
        ts.append(('t0', 0.0) if mname != 'c' else ('t0.5', 0.5))
        for lab, t in ts:
            change = conf > t
            for kind in ('thr', 'thr_base'):
                name = f'{kind}_{mname}_{lab}'
                score(name, order_key(kind, gid, pos, srest, pick=pick, change=change))
                res['configs'][name]['threshold'] = t
                res['configs'][name]['model'] = mname
                sweeps[name] = res['configs'][name]['s02']
    sel = choose(sweeps)
    res['selected'] = sel
    return res


def weighted(rr, mol, mask=None) -> float:
    m = np.ones(len(mol), bool) if mask is None else mask
    c = mol['cname'].to_numpy()
    return float(sum(w * rr[m & (c == k)].mean() for k, w in W_V32.items() if (m & (c == k)).any()))


def by_class(rr, mol, mask=None) -> dict:
    m = np.ones(len(mol), bool) if mask is None else mask
    c = mol['cname'].to_numpy()
    return {k: float(rr[m & (c == k)].mean()) for k in sorted(set(c[m]))}


def evaluate(rr, ch, mol, boot: dict) -> dict:
    base = mol['rr'].to_numpy()
    out = {}
    cn = mol['cname'].to_numpy()
    for sub, b in boot.items():
        m = b.mask
        d = b.deltas((rr - base)[m])
        cnt = {}
        for c in sorted(set(cn[m])):
            sel = m & (cn == c)
            cnt[c] = {'n': int(sel.sum()), 'changes': int(ch['changed'].to_numpy()[sel].sum()),
                      'rw': int(ch['rw'].to_numpy()[sel].sum()), 'wr': int(ch['wr'].to_numpy()[sel].sum())}
            cnt[c]['ww'] = cnt[c]['changes'] - cnt[c]['rw'] - cnt[c]['wr']
        out[sub] = {'v32': d['v32'], 'class': d['class'], 'v32_abs': weighted(rr, mol, m), 'leader_changes': cnt}
    return out


def describe(mol: pd.DataFrame, ks=(2, 3, 5, 10)) -> dict:
    rank, rr = mol['truth_rank'].to_numpy(), mol['rr'].to_numpy()
    band = band_of(rank, mol['in_list'].to_numpy())
    out = {'by_class': {}, 'v32': {'base': weighted(rr, mol)}}
    for k in ks:
        out['v32'][f'ceil{k}'] = weighted(ceiling_rr(rank, rr, k), mol)
    for c, g in mol.groupby('cname'):
        i = g.index.to_numpy()
        b = band[i]
        d = {'n': len(i), 'mrr': float(rr[i].mean()),
             'share': {x: float((b == x).mean()) for x in BANDS},
             'mrr_held': {x: float(rr[i][b == x].sum() / len(i)) for x in BANDS},
             'ceiling': {str(k): float(ceiling_rr(rank[i], rr[i], k).mean()) for k in ks}}
        right = rank[i] == 1
        mg = g['margin'].to_numpy(float)
        q = [0.1, 0.25, 0.5, 0.75, 0.9]
        for lab, sel in (('right', right), ('wrong', ~right)):
            v = mg[sel & np.isfinite(mg)]
            d[f'margin_{lab}'] = {str(x): float(np.quantile(v, x)) for x in q} if len(v) else {}
        ok = np.isfinite(mg)
        if right[ok].any() and (~right[ok]).any():
            d['margin_auc_leader_right'] = auc(right[ok], mg[ok])
        out['by_class'][c] = d
    return out


def evaluate_main(args):
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    t0 = time.time()
    d = Path(args.head)
    head = pd.read_parquet(d / 'head.parquet')
    mol = pd.read_parquet(d / 'mol.parquet')
    info = json.loads((d / 'build.json').read_text())
    prod = info['production_features']
    mol['seed'] = mol['seed'].astype(int)
    unit = np.where(mol['truth'].map(lambda t: isinstance(t, str)), mol['truth'].astype(str),
                    mol[KEYS].astype(str).agg(':'.join, axis=1))
    cls = mol['cname'].to_numpy()
    boot = {'all': Boot(cls, unit, W_V32, n=args.n_boot),
            's02': Boot(cls, unit, W_V32, n=args.n_boot, mask=mol['seed'].isin([0, 1, 2]).to_numpy()),
            's34': Boot(cls, unit, W_V32, n=args.n_boot, mask=mol['seed'].isin([3, 4]).to_numpy())}
    rep = {'args': vars(args), 'build': {k: v for k, v in info.items() if k != 'production_features'},
           'describe': describe(mol), 'runs': {}}
    print_describe(rep['describe'])
    runs = [(K, fs, cap) for K in args.ks for fs in args.sets for cap in args.caps
            if cap == args.caps[0] or fs == 'main']
    for K, fs, cap in runs:
        f = pair_diffs(head_features(head, K), PAIR_COLS)
        feats = feature_set(fs, list(f.columns), prod)
        name = f'K{K}|{fs}|{cap}'
        r = run_one(f, mol, feats, K, cap, args.threads, boot, control=fs == 'control_perm')
        rep['runs'][name] = r
        print_run(name, r, time.time() - t0)
    # per feature set: choice on seeds 0-2 only (K, capacity, model, rest order and threshold), confirmed on seeds 3-4
    rep['best'] = {}
    for fs in args.sets:
        cands = {f'{n}::{s}': rep['runs'][n]['configs'][s]['s02'] for n in rep['runs'] if f'|{fs}|' in n
                 for s in rep['runs'][n]['configs'] if s.startswith('thr')}
        best = choose(cands)
        rep['best'][fs] = best
        if not best:
            continue
        n, s = best.split('::')
        c = rep['runs'][n]['configs'][s]
        print(f'\nBEST {fs} on seeds 0-2: {best}\n  s02 v3.2 {fmt(c["s02"]["v32"])}  s34 v3.2 {fmt(c["s34"]["v32"])}  all {fmt(c["all"]["v32"])}')
        for sub in ('s02', 's34', 'all'):
            print(f'  {sub}: ' + ', '.join(f'{k} {fmt(v)}' for k, v in c[sub]['class'].items()))
            print(f'  {sub} changes: ' + ', '.join(f'{k} {v["changes"]} (rw {v["rw"]}, wr {v["wr"]}, ww {v["ww"]})'
                                                for k, v in c[sub]['leader_changes'].items()), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(f'-> {out} ({time.time() - t0:.0f} s)', flush=True)


def diag(args):
    """Where could a head feature encode the harness construction instead of chemistry? Per class, truth rows vs
    other non-leader rows vs leaders: missing / exact-zero / small mass error, provenance (pool, generated,
    library-only = NaN mass error), same formula as the leader and, among same-formula rows, a non-zero mass-error
    difference to the leader (which can only come from how the row was built)."""
    d = Path(args.head)
    h = pd.read_parquet(d / 'head.parquet')
    h = h[h['pos'] < args.k].sort_values(['m', 'pos']).reset_index(drop=True)
    h = pair_diffs(head_features(h, args.k), ['mass_err_ppm'])
    me = h['mass_err_ppm'].astype(float)
    h['me_nan'] = me.isna()
    h['me_abs_lt0.01'] = me.abs() < 0.01
    h['me_abs_lt1'] = me.abs() < 1.0
    h['dme_nonzero_same_formula'] = np.where(h['same_formula_lead'] == 1, (h['d_mass_err_ppm'].abs() > 1e-6) |
                                             (h['d_mass_err_ppm'].isna() & ~h['me_nan']), np.nan)
    h['role'] = np.where(h['pos'] == 0, 'leader', np.where(h['label'] == 1, 'truth(non-leader)', 'other'))
    h.loc[(h['pos'] == 0) & (h['label'] == 1), 'role'] = 'leader=truth'
    cols = ['me_nan', 'me_abs_lt0.01', 'me_abs_lt1', 'in_pool', 'is_generated', 'lib_matched', 'same_formula_lead',
            'dme_nonzero_same_formula', 'cur4', 'in_coconut']
    t = h.groupby(['cname', 'role'])[cols].mean()
    t['n'] = h.groupby(['cname', 'role']).size()
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(t.round(3).to_string())
    q = h.groupby(['cname', 'role'])['mass_err_ppm'].describe(percentiles=[0.1, 0.5, 0.9])
    print(q.round(3).to_string())
    # the pairwise mass-error difference among same-formula rows, truth vs other
    sf = h[(h['pos'] > 0) & (h['same_formula_lead'] == 1)]
    print('\nsame formula as the leader, d_mass_err_ppm quantiles:')
    print(sf.groupby(['cname', 'role'])['d_mass_err_ppm'].describe(percentiles=[0.05, 0.5, 0.95]).round(4).to_string())


def fmt(d):
    return f'{d["diff"]:+.4f} [{d["lo"]:+.4f}, {d["hi"]:+.4f}]'


def print_describe(dsc):
    print('\n| class | n | MRR | ' + ' | '.join(f'share {b}' for b in BANDS) + ' | ceil2 | ceil3 | ceil5 | ceil10 |')
    print('|---' * (len(BANDS) + 7) + '|')
    for c, d in dsc['by_class'].items():
        print(f'| {c} | {d["n"]} | {d["mrr"]:.4f} | ' + ' | '.join(f'{d["share"][b]:.3f} ({d["mrr_held"][b]:.3f})' for b in BANDS)
              + ' | ' + ' | '.join(f'{d["ceiling"][k]:.4f}' for k in ('2', '3', '5', '10')) + ' |')
    print('v3.2: ' + ', '.join(f'{k} {v:.4f}' for k, v in dsc['v32'].items()))
    for c, d in dsc['by_class'].items():
        print(f'  margin {c}: right {d.get("margin_right")} wrong {d.get("margin_wrong")} auc {d.get("margin_auc_leader_right")}')


def print_run(name, r, secs):
    print(f'\n## {name}: {r["features"]} features ({secs:.0f} s); gate AUC train {r["gate_auc"]["train"]:.3f} / '
          f'oof {r["gate_auc"]["oof"]:.3f}; full_a v3.2 train {r["train_vs_oof_full_a"]["train_v32"]:.4f} / '
          f'oof {r["train_vs_oof_full_a"]["oof_v32"]:.4f}')
    show = ['full_a', 'full_b', 'lock_a', 'lock_b'] + ([r['selected']] if r['selected'] else [])
    for s in show:
        c = r['configs'][s]
        cl = c['all']['class']
        print(f'| {s} | all {fmt(c["all"]["v32"])} | s02 {fmt(c["s02"]["v32"])} | s34 {fmt(c["s34"]["v32"])} | '
              + ' | '.join(f'{k} {fmt(cl[k])}' for k in ('v31:c1', 'v2h:c1', 'v2h:c2', 'v31:c2p', 'v31:c2q', 'v31:c3'))
              + ' |', flush=True)
    print('top features (model a gain): ' + ', '.join(list(r['importance_a'])[:12]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--scores', required=True)
    b.add_argument('--topn', nargs='+', required=True)
    b.add_argument('--features', default=str(ROOT / 'data/artifacts/ltr_gen_sel_v1_pop_top100/features.json'))
    b.add_argument('--ice', nargs='+', required=True)
    b.add_argument('--gla', nargs='+', required=True)
    b.add_argument('--curated', default=str(ROOT / 'data/artifacts/curated_e4_v1'))
    b.add_argument('--aprior', default=str(ROOT / 'data/artifacts/aprior_v2'))
    b.add_argument('--folds', type=int, default=5)
    b.add_argument('--fold-seed', type=int, default=0)
    b.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    b.add_argument('--out', required=True)
    e = sub.add_parser('eval')
    e.add_argument('--head', required=True)
    e.add_argument('--ks', nargs='+', type=int, default=[5, 10])
    e.add_argument('--sets', nargs='+', default=list(SETS))
    e.add_argument('--caps', nargs='+', default=['small', 'tiny'])
    e.add_argument('--n-boot', type=int, default=1000)
    e.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    e.add_argument('--out', required=True)
    g = sub.add_parser('diag')
    g.add_argument('--head', required=True)
    g.add_argument('--k', type=int, default=10)
    args = ap.parse_args()
    {'build': build, 'eval': evaluate_main, 'diag': diag}[args.cmd](args)


if __name__ == '__main__':
    main()
