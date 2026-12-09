"""ICEBERG as judge of the best virtual-tier rows (harness only; nothing here touches inference).

Question: the virtual tier (scripts/virtual_tier_rows.py, runs/2251072/tier_rows) reaches c3 truths that the list
misses, but the ranker cannot order its rows. Does ICEBERG, scored on the N best honest tier rows, turn that recall
into MRR over the 0.366 list (fused list + head stage v1, ice_only reorder r0.02)?

  prep   union of export rows + tier rows (honest, as virtual_tier_rank 'main'), scored out of fold by the saved fold
         models (runs/vtier_fold_models_p1, the production OOF re-fit); per molecule the best --keep tier rows by that
         union score (su), the su of the export shortlist (first 60 rows by cv), the recall of the tier truth at N,
         and one ICEBERG input dir per variant (cands.parquet with base_rank = tier rank - 1; spectra.parquet linked).
  eval   rebuilds the 0.366 lists (head_stage_oof code: fused order + ice_only head, reorder, rate 0.02 chosen on s0-2),
         checks them against runs/head_stage_oof/rr_v2.parquet, and pairs every rule against them:
           insert  best tier row (by z(su) + lam z(ice)) at rank p (2 or 3) when its ICEBERG z >= t
           lead    the same row takes rank 1 when its z(su) + lam z(ice) beats the leader's by a margin, only inside
                   the confirmed gate (no COCONUT in the top 5 and z12 < 1.5; virtual_tier_retrain report)
           model   LightGBM lambdarank (out of fold by the identity folds) over the 0.366 top 10 + the best M tier
                   rows, ranker + ICEBERG features; tier rows merged into the head by model score (leader only with a
                   margin set by a change rate on s0-2)
           oracle  the tier truth at rank 1 / rank 2 whenever it is among the N scored tier rows
         Rule and thresholds are chosen on seeds 0-2 only (largest v3.2 with no guard class below 0, point) and
         confirmed on seeds 3-4; cluster bootstrap by truth identity, v3.2 weights (head_rerank.Boot).

z of ICEBERG: (ice_ent - mean) / sd over the ICEBERG scores of the molecule's first 50 list rows (the rows the
kernel scores); z of su: over the su of the export shortlist. Nothing uses the truth, the class or in_train as input.
"""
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
MAX_OUT = 25
GUARDS = ('v31:c1', 'v2h:c1', 'v2h:c2')
LAMS = {'l0.5': 0.5, 'l1': 1.0, 'l2': 2.0, 'ice': None}
TIER_COLS = ['gen_score', 'enc_tani', 'analog_score', 'nb_tani_max', 'gen_parent_tani', 'n_parents', 'mass_err_ppm']


# ---------------------------------------------------------------- pure functions (tests/test_vtier_iceberg.py)

def top_by(df: pd.DataFrame, col: str, n: int, keys=KEYS) -> pd.DataFrame:
    """Rows of every molecule by descending `col` (stable), with trank = 1-based rank, cut at n."""
    d = df.sort_values(col, ascending=False, kind='stable')
    d = d.assign(trank=d.groupby(keys, sort=False).cumcount() + 1)
    return d[d['trank'] <= n]


def zstats(x) -> tuple:
    """(mean, sd) of the finite values; (0, 1) with fewer than 2, sd 1 without spread."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0, 1.0
    sd = float(x.std())
    return float(x.mean()), (sd if sd > 0 else 1.0)


def insert_at(lst: list, item, p: int, k: int = MAX_OUT) -> list:
    """item at 1-based position p (appended to a shorter list); unchanged when item is already in the list."""
    if item is None or item in lst:
        return list(lst)
    return (list(lst[:p - 1]) + [item] + list(lst[p - 1:]))[:k]


def rule_insert(lst, cand, p, zi, t) -> list:
    return insert_at(lst, cand, p) if cand is not None and np.isfinite(zi) and zi >= t else list(lst)


def rule_lead(lst, cand, f_cand, f_lead, margin) -> list:
    return insert_at(lst, cand, 1) if cand is not None and np.isfinite(f_cand) and f_cand > f_lead + margin else list(lst)


def leader_counts(new, old, truth) -> tuple:
    """(leader changed, a right leader lost, the truth raised to rank 1)."""
    ch = bool(new and old and new[0] != old[0])
    return ch, ch and old[0] == truth, ch and new[0] == truth


def rr_of(lst, truth) -> float:
    for i, k in enumerate(lst[:MAX_OUT]):
        if k == truth:
            return 1.0 / (i + 1)
    return 0.0


def merge_model(lst, s_head, tier_ids, tier_s, first_margin, margin, max_tier, k: int = MAX_OUT) -> list:
    """List order kept; inside its first len(s_head) rows each position takes the next tier row (best-first) when its
    model score beats the next list row's by the margin (first_margin at rank 1), at most max_tier tier rows; rows
    beyond the head stay below, in list order, and tier rows never pass them."""
    K = len(s_head)
    out, i, j = [], 0, 0
    while i < K and i < len(lst):
        m = first_margin if not out else margin
        if j < min(len(tier_ids), max_tier) and tier_s[j] > s_head[i] + m:
            out.append(tier_ids[j])
            j += 1
        else:
            out.append(lst[i])
            i += 1
    out += list(lst[i:])
    seen, res = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            res.append(x)
    return res[:k]


def recall_table(m: pd.DataFrame, ns) -> dict:
    """{class: {n, top<N>: share of molecules whose tier truth has trank <= N}} (NaN trank = no tier truth)."""
    out = {}
    for c, g in m.groupby('cname', sort=True):
        r = g['trank'].to_numpy(float)
        out[c] = {'n': int(len(g)), **{f'top{n}': float(np.mean(np.nan_to_num(r, nan=np.inf) <= n)) for n in ns}}
    return out


# ---------------------------------------------------------------- prep

def prep(a):
    import lightgbm as lgb
    from casmi.ltr import group_kfold
    from ltr_union_cv import load
    import virtual_tier_rank as vr
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    out.mkdir(parents=True)
    t0 = time.time()
    df = load(a.topn)
    feats = [f for f in json.loads(Path(a.model_features).read_text())['features'] if f in df.columns]
    truth_key = df['truth'].fillna('?').to_numpy()
    df['fold'] = group_kfold(truth_key, 5, 0)
    models = [lgb.Booster(model_file=str(Path(a.models_from) / f'fold{f}.txt')) for f in range(5)]
    df['cv'] = np.nan
    for f, m in enumerate(models):
        te = (df['fold'] == f).to_numpy()
        df.loc[te, 'cv'] = m.predict(df.loc[te, feats].to_numpy(float), num_threads=a.threads)
    oof = pd.read_parquet(a.oof, columns=KEYS + ['cv'])
    parity = {'same_len': len(oof) == len(df)}
    if parity['same_len']:
        parity['max_abs'] = float(np.nanmax(np.abs(oof['cv'].to_numpy() - df['cv'].to_numpy())))
    print(f'{len(df):,} export rows, {len(feats)} features, parity {parity} [{time.time() - t0:.0f}s]', flush=True)
    keyc = df['variant'].astype(str) + ':' + df['seed'].astype(str) + ':' + df['molecule_id'].astype(str)
    first = df.assign(key=keyc).drop_duplicates('key')
    fold_of = dict(zip(first['key'], first['fold']))
    cname_of = dict(zip(first['key'], first['cname']))
    d = Path(a.tier_rows)
    tier = pd.concat([pd.read_parquet(p) for p in sorted(d.glob('rows_*.parquet'))], ignore_index=True)
    tk = tier['variant'].astype(str) + ':' + tier['seed'].astype(str) + ':' + tier['molecule_id']
    tier['fold'] = tk.map(fold_of)
    tier = tier[tier['fold'].notna()].copy()
    tier['fold'] = tier['fold'].astype(int)
    u = vr.build_union(df, tier, feats, include_hidden_only=False)
    su = vr.predict_folds(models, u, feats, a.threads)
    print(f'union {len(u):,} rows scored [{time.time() - t0:.0f}s]', flush=True)
    nb = len(df)
    # export shortlist: first 60 rows by cv, with their union score
    ex = df[KEYS + ['smiles', 'ident', 'cv']].assign(su=su[:nb])
    ex = ex.sort_values(KEYS + ['cv'], ascending=[True, True, True, False], kind='stable')
    ex = ex[ex.groupby(KEYS, sort=False).cumcount() < 60]
    ex.to_parquet(out / 'list_su.parquet', index=False)
    # tier rows (honest: hidden_only dropped by build_union) by union score
    tt = u.iloc[nb:][KEYS + ['ident', 'is_truth']].copy()
    tt['su'] = su[nb:]
    extra = tier[~tier['hidden_only'].astype(bool)]
    extra = extra[KEYS + ['ident', 'smiles'] + [c for c in TIER_COLS if c in extra.columns]]
    n0 = len(tt)
    tt = tt.merge(extra.drop_duplicates(KEYS + ['ident']), on=KEYS + ['ident'], how='left', validate='many_to_one')
    assert len(tt) == n0 and tt['smiles'].notna().all()
    for c in TIER_COLS:
        tt[c] = tt[c].astype(float) if c in tt else np.nan
    top = top_by(tt, 'su', a.keep)
    top.to_parquet(out / 'tier_top.parquet', index=False)
    # truth rank among all honest tier rows by su
    tr = top_by(tt, 'su', 10 ** 9)
    tr = tr[tr['is_truth'].astype(bool)].groupby(KEYS, sort=False)['trank'].min()
    ms = first[KEYS + ['cname']].set_index(KEYS)
    ms['trank'] = tr.reindex(ms.index)
    ms['n_tier'] = tt.groupby(KEYS, sort=False).size().reindex(ms.index).fillna(0)
    ms = ms.reset_index()
    ms.to_parquet(out / 'mols.parquet', index=False)
    ns = (1, 5, 10, 20, 30, 40, 50, 100)
    rec = recall_table(ms, ns)
    # ICEBERG inputs: one topn dir per variant
    topn = dict(s.split('=', 1) for s in a.topn)
    for v, src in topn.items():
        dv = out / f'topn_{v}'
        dv.mkdir()
        c = top[top['variant'] == v][['seed', 'molecule_id', 'smiles', 'trank', 'su']]
        c.assign(base_rank=c['trank'] - 1).drop(columns='trank').to_parquet(dv / 'cands.parquet', index=False)
        (dv / 'spectra.parquet').symlink_to(Path(src).resolve() / 'spectra.parquet')
    info = {'args': vars(a), 'parity': parity, 'export_rows': nb, 'tier_rows_honest': int(len(tt)),
            'kept_rows': int(len(top)), 'recall_by_N': rec, 'rows_by_N': {
                str(n): int((top['trank'] <= n).sum()) for n in ns if n <= a.keep}, 'seconds': time.time() - t0,
            'cname_check': len(cname_of)}
    (out / 'prep.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1), flush=True)


# ---------------------------------------------------------------- eval

def lists_366(a, threads):
    """(mol frame, {m: 0.366 identity list}, {m: fused list}, head frame) rebuilt with head_stage_oof's code."""
    import head_stage_oof as hso
    from casmi import head_stage as hs
    f, mol, prod = hso.load(a.head)
    ice_paths = dict(x.split('=', 1) for x in a.ice)
    lists = hso.base_lists(a.scores, ice_paths, mol[KEYS + ['m']])
    feats = hso.feature_list('ice_only', list(f.columns), prod)
    s = hso.oof_scores(f, mol, feats, threads)
    pick, conf = hs.pick_and_conf(f['m'].to_numpy(), f['pos'].to_numpy(), s, len(mol))
    s02 = mol['seed'].isin([0, 1, 2]).to_numpy()
    thr = float(np.quantile(conf[s02 & np.isfinite(conf)], 1 - 0.02))
    gid, pos, ident = f['m'].to_numpy(), f['pos'].to_numpy(), f['ident'].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(gid)) + 1, len(f)]
    head_of = {int(gid[x]): (x, y) for x, y in zip(starts[:-1], starts[1:])}
    new, fused = {}, {}
    for m in range(len(mol)):
        _, fu = lists.get(m, ([], []))
        fused[m] = fu
        cur = fu
        if m in head_of and fu:
            x, y = head_of[m]
            order = hs.head_order(pos[x:y], s[x:y], bool(conf[m] > thr), pick[x:y])
            cur = hs.final_list(fu, list(ident[x:y]), order, float(conf[m]), thr, 'reorder')
        new[m] = cur
    return mol, new, fused, thr


def evaluate(a):
    import head_rerank as hr
    from iceberg_fuse_oof import load_ice
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    t0 = time.time()
    mol, L, fused, thr366 = lists_366(a, a.threads)
    truth = mol['truth'].to_numpy()
    rr0 = np.array([rr_of(L[m], truth[m]) for m in range(len(mol))])
    ref = pd.read_parquet(a.rr_ref)
    chk = mol[KEYS].merge(ref[KEYS + [a.rr_col]], on=KEYS, how='left')
    agree = float(np.mean(np.isclose(rr0, chk[a.rr_col].to_numpy(float))))
    print(f'0.366 lists rebuilt: thr {thr366:.4f}, rr agrees with {a.rr_ref} on {agree:.4f} [{time.time() - t0:.0f}s]',
          flush=True)
    mkey = [f'{v}:{s}:{i}' for v, s, i in mol[KEYS].itertuples(index=False)]
    # inputs
    d = Path(a.prep)
    lsu = pd.read_parquet(d / 'list_su.parquet')
    top = pd.read_parquet(d / 'tier_top.parquet')
    top = top[top['trank'] <= a.n]
    ms = pd.read_parquet(d / 'mols.parquet')
    ice_paths = dict(x.split('=', 1) for x in a.ice)
    ice_list = load_ice(ice_paths)
    tice = []
    for spec in a.tier_ice:
        v, _, p = spec.partition('=')
        tice.append(pd.read_parquet(p).assign(variant=v))
    tice = pd.concat(tice, ignore_index=True)
    top = top.merge(tice[KEYS + ['smiles', 'ice_ent', 'ice_cos', 'ice_n']], on=KEYS + ['smiles'], how='left')
    gates = pd.read_parquet(a.gates)
    gate_of = {k: (not bool(c)) and (z < 1.5) for k, c, z in zip(gates['key'], gates['coco_top5'], gates['z12'])}
    gfe = gates.set_index('key')[['z12', 'coco_top5', 'lib_max']]
    # per molecule inputs
    lg = {k: g for k, g in lsu.groupby(KEYS, sort=False)}
    tg = {k: g.sort_values('trank') for k, g in top.groupby(KEYS, sort=False)}
    msi = ms.set_index(KEYS)
    M = []
    for m, (v, s, i) in enumerate(mol[KEYS].itertuples(index=False)):
        k = (v, int(s), i)
        g = lg.get(k)
        rec = {'m': m}
        if g is None:
            M.append(rec)
            continue
        ice = ice_list.get(k, {})
        smi = g['smiles'].tolist()
        mu_s, sd_s = zstats(g['su'])
        mu_i, sd_i = zstats([ice.get(x, np.nan) for x in smi[:50]])
        rep = {}
        for x, idt, sv in zip(smi, g['ident'], g['su']):
            if isinstance(idt, str) and idt not in rep:
                rep[idt] = ((sv - mu_s) / sd_s, (ice.get(x, np.nan) - mu_i) / sd_i)
        rec.update(rep=rep, mu_s=mu_s, sd_s=sd_s, mu_i=mu_i, sd_i=sd_i)
        t = tg.get(k)
        if t is not None and len(t):
            rec['t_id'] = t['ident'].tolist()
            rec['t_truth'] = t['is_truth'].astype(bool).to_numpy()
            rec['t_zs'] = ((t['su'] - mu_s) / sd_s).to_numpy(float)
            rec['t_zi'] = ((t['ice_ent'] - mu_i) / sd_i).to_numpy(float)
            rec['t_rows'] = t
        M.append(rec)
    print(f'inputs ready [{time.time() - t0:.0f}s]', flush=True)
    # coverage
    cn = mol['cname'].to_numpy()
    cov = {}
    has_t = np.array(['t_id' in r for r in M])
    t_ice = np.array([bool(np.isfinite(r['t_zi']).any()) if 't_id' in r else False for r in M])
    tr_in = np.array([bool(r['t_truth'].any()) if 't_id' in r else False for r in M])
    tr_ice = np.array([bool(np.isfinite(r['t_zi'][r['t_truth']]).any()) if tr_in[j] else False for j, r in enumerate(M)])
    for c in sorted(set(cn)):
        sel = cn == c
        cov[c] = {'n': int(sel.sum()), 'with_tier_rows': float(has_t[sel].mean()), 'tier_iceberg_any': float(t_ice[sel].mean()),
                  'truth_in_topN': float(tr_in[sel].mean()), 'truth_in_topN_scored': float(tr_ice[sel].mean())}
    rows_scored = float(np.isfinite(top['ice_ent']).mean()) if len(top) else 0.0
    # ICEBERG power on the tier: rank of the truth among the N rows by each signal
    power = {}
    for c in sorted(set(cn)):
        rk = {'su': [], 'ice': [], 'su+ice': [], 'beats_leader_ice': []}
        for j in np.flatnonzero((cn == c) & tr_in):
            r = M[j]
            tt = r['t_truth']
            zi = np.nan_to_num(r['t_zi'], nan=-9.0)
            for name, val in (('su', r['t_zs']), ('ice', zi), ('su+ice', r['t_zs'] + zi)):
                o = np.argsort(-val, kind='stable')
                rk[name].append(int(np.flatnonzero(tt[o])[0]) + 1)
            lead = L[j][0] if L[j] else None
            lz = r['rep'].get(lead, (np.nan, np.nan))[1] if lead else np.nan
            rk['beats_leader_ice'].append(bool(np.isfinite(lz) and zi[tt].max() > lz))
        if rk['su']:
            power[c] = {'n': len(rk['su']), **{f'{k}_top1': float(np.mean(np.array(v) == 1)) for k, v in rk.items() if k != 'beats_leader_ice'},
                        **{f'{k}_top3': float(np.mean(np.array(v) <= 3)) for k, v in rk.items() if k != 'beats_leader_ice'},
                        **{f'{k}_median': float(np.median(v)) for k, v in rk.items() if k != 'beats_leader_ice'},
                        'truth_ice_beats_leader_ice': float(np.mean(rk['beats_leader_ice']))}
    print('coverage', json.dumps(cov), '\npower', json.dumps(power), flush=True)
    # bootstrap
    unit = np.where(mol['truth'].map(lambda x: isinstance(x, str)), mol['truth'].astype(str), np.array(mkey))
    boot = {'s02': hr.Boot(cn, unit, hr.W_V32, n=a.n_boot, mask=mol['seed'].isin([0, 1, 2]).to_numpy()),
            's34': hr.Boot(cn, unit, hr.W_V32, n=a.n_boot, mask=mol['seed'].isin([3, 4]).to_numpy()),
            'all': hr.Boot(cn, unit, hr.W_V32, n=a.n_boot)}
    gate = np.array([gate_of.get(k, False) for k in mkey])

    def summary(lists_new):
        rr = np.array([rr_of(lists_new[m], truth[m]) for m in range(len(mol))])
        cnt = np.array([leader_counts(lists_new[m], L[m], truth[m]) for m in range(len(mol))], bool)
        raised = np.array([(rr[m] > 0) and (rr0[m] == 0) for m in range(len(mol))])
        pushed = np.array([(rr0[m] > 0) and (rr[m] == 0) for m in range(len(mol))])
        down = rr < rr0
        res = {}
        for sub, b in boot.items():
            dd = b.deltas((rr - rr0)[b.mask])
            ct = {}
            for c in sorted(set(cn[b.mask])):
                sel = b.mask & (cn == c)
                ct[c] = {'changes': int(cnt[sel, 0].sum()), 'rw': int(cnt[sel, 1].sum()), 'wr': int(cnt[sel, 2].sum()),
                         'into_top25': int(raised[sel].sum()), 'out_of_top25': int(pushed[sel].sum()),
                         'moved_down': int(down[sel].sum()), 'lists_changed': int(sum(lists_new[m] != L[m] for m in np.flatnonzero(sel)))}
            res[sub] = {'v32': dd['v32'], 'class': dd['class'], 'counts': ct}
        return res, rr

    def best_tier(r, lam):
        """(identity, zs, zi, fused value) of the best tier row by zs + lam zi (lam None: by zi alone)."""
        if 't_id' not in r:
            return None, np.nan, np.nan, np.nan
        zs, zi = r['t_zs'], r['t_zi']
        val = np.where(np.isfinite(zi), zi, -np.inf) if lam is None else zs + lam * np.nan_to_num(zi, nan=0.0)
        if not np.isfinite(val).any():
            return None, np.nan, np.nan, np.nan
        j = int(np.argmax(val))
        return r['t_id'][j], zs[j], zi[j], val[j]

    def lead_val(r, lst, lam):
        if not lst or 'rep' not in r:
            return np.nan
        zs, zi = r['rep'].get(lst[0], (np.nan, np.nan))
        return zi if lam is None else zs + lam * (zi if np.isfinite(zi) else 0.0)

    results, rr_cols = {}, {'rr:366': rr0}
    # oracles
    for name, p in (('oracle_r1', 1), ('oracle_r2', 2)):
        nl = {m: (insert_at(L[m], truth[m], p) if tr_in[m] else L[m]) for m in range(len(mol))}
        results[name], rr_cols[f'rr:{name}'] = summary(nl)
    nl = {m: (insert_at(L[m], truth[m], 2) if (tr_in[m] and tr_ice[m]) else L[m]) for m in range(len(mol))}
    results['oracle_r2_scored'], rr_cols['rr:oracle_r2_scored'] = summary(nl)
    # (a) insert
    fam = {'insert': [], 'insert_gate': [], 'lead_gate': [], 'lead_gate_insert': []}
    for ln, lam in LAMS.items():
        bt = [best_tier(r, lam) for r in M]
        for p in (2, 3):
            for t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                for gname, gmask in (('insert', np.ones(len(mol), bool)), ('insert_gate', gate)):
                    nl = {m: (rule_insert(L[m], bt[m][0], p, bt[m][2], t) if gmask[m] else L[m]) for m in range(len(mol))}
                    key = f'{gname}|{ln}|p{p}|t{t}'
                    results[key], rr_cols[f'rr:{key}'] = summary(nl)
                    fam[gname].append(key)
        # (b) leader inside the gate
        for mg in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            nl = {m: (rule_lead(L[m], bt[m][0], bt[m][3], lead_val(M[m], L[m], lam), mg) if gate[m] else L[m])
                  for m in range(len(mol))}
            key = f'lead_gate|{ln}|m{mg}'
            results[key], rr_cols[f'rr:{key}'] = summary(nl)
            fam['lead_gate'].append(key)
            for t in (1.0, 2.0):   # leader when it wins, else rank 2 when its ICEBERG z >= t
                nl2 = {m: (nl[m] if nl[m] != L[m] else rule_insert(L[m], bt[m][0], 2, bt[m][2], t)) if gate[m] else L[m]
                       for m in range(len(mol))}
                key = f'lead_gate_insert|{ln}|m{mg}|t{t}'
                results[key], rr_cols[f'rr:{key}'] = summary(nl2)
                fam['lead_gate_insert'].append(key)
        print(f'rules for {ln} done [{time.time() - t0:.0f}s]', flush=True)
    # (c) model
    model_info = model_rule(a, mol, L, M, gfe, mkey, summary, results, rr_cols, fam, t0, gate)
    # choice on s0-2, confirmation on s3-4
    chosen = {}
    for name, keys in fam.items():
        k = hr.choose({x: results[x]['s02'] for x in keys}, guards=GUARDS)
        chosen[name] = k
        if k:
            r = results[k]
            print(f'chosen {name}: {k} | s02 {hr.fmt(r["s02"]["v32"])} | s34 {hr.fmt(r["s34"]["v32"])} | all '
                  f'{hr.fmt(r["all"]["v32"])}', flush=True)
            for c, x in r['s34']['class'].items():
                print(f'    s34 {c}: {hr.fmt(x)} {r["s34"]["counts"][c]}', flush=True)
    allk = [x for n, v in fam.items() if not n.endswith('_noice') for x in v]
    overall = hr.choose({x: results[x]['s02'] for x in allk}, guards=GUARDS)
    # what ICEBERG on the tier rows adds: the chosen config against the same config with the tier ICEBERG masked
    paired = {}
    for fb in ('model', 'model_gate'):
        for w in ('full', 'nomol'):
            k = chosen.get(f'{fb}:{w}')
            if not k:
                continue
            k0 = k.replace(f':{w}|', f':{w}_noice|')
            d = rr_cols[f'rr:{k}'] - rr_cols[f'rr:{k0}']
            paired[f'{k} - {k0}'] = {s: b.deltas(d[b.mask]) for s, b in boot.items()}
            print(f'ICEBERG on tier, {k} minus {k0}: s02 {hr.fmt(paired[f"{k} - {k0}"]["s02"]["v32"])} s34 '
                  f'{hr.fmt(paired[f"{k} - {k0}"]["s34"]["v32"])}', flush=True)
    for name in ('oracle_r1', 'oracle_r2', 'oracle_r2_scored'):
        print(f'{name}: s34 {hr.fmt(results[name]["s34"]["v32"])} all {hr.fmt(results[name]["all"]["v32"])}', flush=True)
    rep = {'args': vars(a), 'thr366': thr366, 'rr366_agree': agree, 'n_molecules': len(mol),
           'tier_rows_scored_share': rows_scored, 'coverage': cov, 'iceberg_power': power, 'chosen_s02': chosen,
           'chosen_overall_s02': overall, 'model': model_info, 'iceberg_on_tier_paired': paired, 'results': results,
           'gate_share': {c: float(gate[cn == c].mean()) for c in sorted(set(cn))}, 'seconds': time.time() - t0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=float))
    if a.rr_out:
        pd.concat([mol[KEYS + ['cname', 'truth']].reset_index(drop=True), pd.DataFrame(rr_cols)], axis=1).to_parquet(
            a.rr_out, index=False)
    print(f'-> {out} [{time.time() - t0:.0f}s]', flush=True)


MOL_FEATS = ['z12', 'coco_top5', 'lib_max']
MODEL_SETS = {'full': (True, False), 'full_noice': (True, True), 'nomol': (False, False), 'nomol_noice': (False, True)}


def model_rule(a, mol, L, M, gfe, mkey, summary, results, rr_cols, fam, t0, gate):
    """(c) for every feature set of MODEL_SETS (molecule features yes/no, ICEBERG of the tier rows masked yes/no);
    families model:<set> (everywhere) and model_gate:<set> (only inside the confirmed gate)."""
    f0 = model_rows(a, mol, L, M, gfe, mkey)
    info = {}
    for name, (with_mol, mask_ice) in MODEL_SETS.items():
        fam[f'model:{name}'], fam[f'model_gate:{name}'] = [], []
        info[name] = model_set(a, mol, L, f0, name, with_mol, mask_ice, summary, results, rr_cols, fam, t0, gate)
    return info


def model_rows(a, mol, L, M, gfe, mkey):
    K = 10
    truth = mol['truth'].to_numpy()
    rows = []
    for m, r in enumerate(M):
        if 'rep' not in r or not L[m]:
            continue
        g = gfe.loc[mkey[m]] if mkey[m] in gfe.index else None
        mf = {'z12': float(g['z12']) if g is not None else np.nan,
              'coco_top5': float(g['coco_top5']) if g is not None else np.nan,
              'lib_max': float(g['lib_max']) if g is not None else np.nan}
        for p, idt in enumerate(L[m][:K]):
            zs, zi = r['rep'].get(idt, (np.nan, np.nan))
            rows.append({'m': m, 'item': idt, 'is_tier': 0, 'lpos': p + 1, 'trank': np.nan, 'zs': zs, 'zi': zi, **mf,
                         'label': int(idt == truth[m])})
        if 't_id' in r:
            t = r['t_rows']
            for j in range(min(a.m_tier, len(r['t_id']))):
                rows.append({'m': m, 'item': r['t_id'][j], 'is_tier': 1, 'lpos': np.nan, 'trank': float(j + 1),
                             'zs': r['t_zs'][j], 'zi': r['t_zi'][j], **mf, 'label': int(bool(r['t_truth'][j])),
                             **{c: float(t[c].iat[j]) for c in TIER_COLS},
                             'ice_cos': float(t['ice_cos'].iat[j]), 'ice_n': float(t['ice_n'].iat[j])})
    f = pd.DataFrame(rows)
    for c in TIER_COLS + ['ice_cos', 'ice_n']:
        if c not in f:
            f[c] = np.nan
    return f


def model_set(a, mol, L, f, name, with_mol, mask_ice, summary, results, rr_cols, fam, t0, gate):
    import head_rerank as hr
    K = 10
    f = f.copy()
    if mask_ice:   # control: the tier rows without ICEBERG (the list rows keep theirs)
        t = f['is_tier'] == 1
        f.loc[t, ['zi', 'ice_cos', 'ice_n']] = np.nan
    lead = f[f['lpos'] == 1].set_index('m')[['zs', 'zi']]
    f['d_zs_lead'] = f['zs'] - f['m'].map(lead['zs'])
    f['d_zi_lead'] = f['zi'] - f['m'].map(lead['zi'])
    f['zf'] = f['zs'] + f['zi'].fillna(0.0)
    f['d_zf_lead'] = f['zf'] - f['m'].map(lead['zs'] + lead['zi'].fillna(0.0))
    f['zi_rank'] = f.groupby('m')['zi'].rank(ascending=False, method='first')
    f['zs_rank'] = f.groupby('m')['zs'].rank(ascending=False, method='first')
    f['zf_rank'] = f.groupby('m')['zf'].rank(ascending=False, method='first')
    f['ice_missing'] = f['zi'].isna().astype(float)
    feats = ['is_tier', 'lpos', 'trank', 'zs', 'zi', 'zf', 'd_zs_lead', 'd_zi_lead', 'd_zf_lead', 'zi_rank', 'zs_rank',
             'zf_rank', 'ice_missing'] + (MOL_FEATS if with_mol else []) + TIER_COLS + ['ice_cos', 'ice_n']
    gid = f['m'].to_numpy()
    fold = mol['fold'].to_numpy()[gid]
    y = f['label'].to_numpy()
    has_pos = pd.Series(y).groupby(gid).transform('max').to_numpy() > 0
    x = f[feats].to_numpy(float)
    p, rounds = hr.lgb_params('small', 'lambdarank', K, a.threads)
    s = np.full(len(f), np.nan)
    for k in range(int(fold.max()) + 1):
        tr = (fold != k) & has_pos
        grp = pd.Series(gid[tr]).groupby(gid[tr], sort=False).size().to_numpy()
        s[fold == k] = hr.fit(x[tr], y[tr], p, rounds, group=grp).predict(x[fold == k])
    f['s'] = s
    print(f'model {name}: {len(f):,} rows, {int(has_pos.sum()):,} in molecules with a positive '
          f'[{time.time() - t0:.0f}s]', flush=True)
    per = {}
    for m, g in f.groupby('m', sort=False):
        li = g[g['is_tier'] == 0].sort_values('lpos')
        ti = g[g['is_tier'] == 1].sort_values('s', ascending=False)
        per[m] = (li['s'].to_numpy(float), ti['item'].tolist(), ti['s'].to_numpy(float))
    conf = np.full(len(mol), -np.inf)
    for m, (ls, ti, ts) in per.items():
        if len(ti) and len(ls):
            conf[m] = ts[0] - ls[0]
    s02 = mol['seed'].isin([0, 1, 2]).to_numpy()
    fin = conf[s02 & np.isfinite(conf)]
    info = {'features': feats, 'rows': int(len(f)), 'train_rows': int(has_pos.sum()),
            'conf_q_s02': {str(q): float(np.quantile(fin, q)) for q in (0.5, 0.9, 0.95, 0.98, 0.99, 0.995)}}
    for rate in (0.0, 0.005, 0.01, 0.02, 0.05):
        thr = np.inf if rate == 0 else float(np.quantile(fin, 1 - rate))
        for mg in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
            for mt in (1, 2):
                nl = {m: (merge_model(L[m], per[m][0], per[m][1], per[m][2], thr, mg, mt) if m in per else L[m])
                      for m in range(len(mol))}
                for fn, gm in (('model', None), ('model_gate', gate)):
                    use = nl if gm is None else {m: (nl[m] if gm[m] else L[m]) for m in range(len(mol))}
                    key = f'{fn}:{name}|r{rate}|m{mg}|t{mt}'
                    results[key], rr_cols[f'rr:{key}'] = summary(use)
                    results[key]['threshold'] = thr
                    fam[f'{fn}:{name}'].append(key)
    imp = dict(zip(feats, map(float, hr.fit(x[has_pos], y[has_pos], p, rounds, group=pd.Series(gid[has_pos]).groupby(
        gid[has_pos], sort=False).size().to_numpy()).feature_importance('gain'))))
    info['importance_gain'] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    return info


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep')
    p.add_argument('--topn', nargs='+', required=True, help='v2h=dir v31=dir (the order of virtual_tier_rank)')
    p.add_argument('--model-features', required=True)
    p.add_argument('--models-from', required=True)
    p.add_argument('--tier-rows', required=True)
    p.add_argument('--oof', required=True)
    p.add_argument('--keep', type=int, default=100)
    p.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    p.add_argument('--out', required=True)
    e = sub.add_parser('eval')
    e.add_argument('--prep', required=True)
    e.add_argument('--head', required=True)
    e.add_argument('--scores', required=True)
    e.add_argument('--ice', nargs='+', required=True, help='ICEBERG of the list rows, as head_stage_oof')
    e.add_argument('--tier-ice', nargs='+', required=True, help='variant=scores.parquet of the tier rows')
    e.add_argument('--gates', required=True)
    e.add_argument('--rr-ref', required=True)
    e.add_argument('--rr-col', default='rr:ice_only|reorder_r0.020')
    e.add_argument('--n', type=int, default=30)
    e.add_argument('--m-tier', type=int, default=10)
    e.add_argument('--n-boot', type=int, default=1000)
    e.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    e.add_argument('--out', required=True)
    e.add_argument('--rr-out', default=None)
    a = ap.parse_args()
    {'prep': prep, 'eval': evaluate}[a.cmd](a)


if __name__ == '__main__':
    main()
