"""Out-of-fold measurement, final training and scale check of the inference head stage (casmi.head_stage).

Same head rows, folds, model (lambdarank, capacity 'small') and threshold rule as scripts/head_rerank.py, but with
the features computed by the library code of the stage (casmi.head_stage.build_features) and the lists built the way
the kernel builds them: the head stage runs AFTER the ICEBERG stage of the 0.353 kernel, whose list is the fused
order (casmi.iceberg_stage.fused_order: top 50 rows by z(ranker) + 0.5 z(ICEBERG), rank 1 locked), so every rule is
paired against that fused list (base353), and also against the raw ranker list (base0).

  rules (casmi.head_stage.final_list):
    lead          fused list kept, the picked identity moved to rank 1 when conf > threshold
    reorder       head re-ordered by the model (leader locked unless conf > threshold), the fused list below it
    reorder_raw   the same with the RAW ranker list below the head (no ICEBERG fusion at all: the stage instead of it)
  feature sets:
    ice_only      head_rerank 'no_gla' without curated flags and without n_same_formula_list (both unavailable in
                  the kernel): production features + head columns + ICEBERG + pairwise differences
    no_gla        head_rerank's own 'no_gla' set (reproduces reports/lessons/head_rerank_2251116.json)
    ice_only_rank ice_only without the scale-dependent score columns (cv, gap_*, d_cv, cv_soft): only cv_z / hrank

  head_stage_oof.py oof   --head runs/2251097/head --scores runs/2250563/oof.parquet --ice v31=a,b v2h=c,d --out X.json
  head_stage_oof.py train --head runs/2251097/head --set ice_only --threshold T --rule lead --out data/artifacts/head_v1
  head_stage_oof.py scale --head runs/2251097/head --dumps runs/2250687/kernel_output/iceberg_dump_7 --out Y.json"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import head_rerank as hr  # noqa: E402
from casmi import head_stage as hs  # noqa: E402

K = 10
SCALE_COLS = ['cv', 'gap_lead', 'gap_next', 'gap_prev', 'd_cv', 'cv_soft']
SETS = ('ice_only', 'no_gla', 'ice_only_rank', 'ice_gla')
# isomer-judge sets (measurement only, need --judge): ice_only plus every judge column, or only the scale-free ones
JUDGE_SETS = ('ice_judge', 'ice_judge_rank')
JUDGE_COLS = ['judge', 'judge_cov', 'judge_ncov', 'judge_z', 'judge_hrank', 'd_judge', 'd_judge_z']
JUDGE_RANK_COLS = ['judge_cov', 'judge_ncov', 'judge_z', 'judge_hrank', 'd_judge_z']
# FIORA entropy similarity in the judge slot (reports/lessons/fiora_head_2026-12-02.md, measurement only): ice_only
# plus raw score, difference to the leader, rank inside the head and coverage
FIO_SET, FIO_COLS = 'ice_fio', ['judge', 'd_judge', 'judge_hrank', 'judge_cov']
RATES = [0.005, 0.01, 0.02, 0.03, 0.05]
RULES = ('lead', 'reorder', 'reorder_raw')
MH = '[M+H]+'


def feature_list(name: str, cols, prod) -> list:
    """ice_gla (v2 stage): ice_only plus the GLACIER columns (raw, coverage, z / rank / count inside the head,
    differences to the leader), the ICEBERG-only columns in the same order. ice_judge / ice_judge_rank: ice_only plus
    the judge columns (all, or only the scale-free ones) appended at the end; no other set ever sees a judge column."""
    if name in JUDGE_SETS + (FIO_SET,):
        base = feature_list('ice_only', cols, prod)
        add = {'ice_judge': JUDGE_COLS, 'ice_judge_rank': JUDGE_RANK_COLS, FIO_SET: FIO_COLS}[name]
        return base + [c for c in add if c in cols]
    cols = [c for c in cols if c not in JUDGE_COLS]
    feats = hr.feature_set('main' if name == 'ice_gla' else 'no_gla', cols, prod)
    if name == 'no_gla':
        return feats
    feats = [c for c in feats if c not in hr.CUR_COLS and c != 'n_same_formula_list']
    if name == 'ice_only_rank':
        feats = [c for c in feats if c not in SCALE_COLS]
    elif name not in ('ice_only', 'ice_gla'):
        raise ValueError(name)
    if name != 'ice_gla':
        assert not any(c.startswith(('gla', 'd_gla')) for c in feats)
    assert not any(c.startswith('ap_') for c in feats) and 'in_train' not in feats
    return feats


def has_mh(keys: pd.DataFrame, spectra: dict, need_ce: bool = False) -> np.ndarray:
    """Per row of keys (variant, seed, molecule_id): the molecule has at least one [M+H]+ query spectrum (GLACIER,
    MassSpecGym weights, scores only those); with need_ce, one that also carries a positive collision energy (what
    glacier_score.py / iceberg_score.py need to predict). spectra: {variant: DataFrame seed, molecule_id, adduct
    [, collision_energy_ev]}."""
    from iceberg_score import ADDUCT_MAP
    yes = set()
    for v, sp in spectra.items():
        a = sp['adduct'].map(lambda x: ADDUCT_MAP.get(x, x))
        ok = (a == MH).to_numpy().copy()
        if need_ce:
            ok &= np.array([any(c is not None and np.isfinite(c) and c > 0 for c in (ces if ces is not None else []))
                            for ces in sp['collision_energy_ev']], bool)
        for s, mid in sp.loc[ok, ['seed', 'molecule_id']].itertuples(index=False):
            yes.add((v, int(s), str(mid)))
    return np.array([(v, int(s), str(m)) in yes for v, s, m in
                     keys[['variant', 'seed', 'molecule_id']].itertuples(index=False)], bool)


def glacier_coverage(f: pd.DataFrame, mol: pd.DataFrame, mh, col: str = 'gla') -> dict:
    """Per class: share of head rows with a GLACIER score (or `col`), share of molecules with at least one, number
    of [M+H]+ molecules and the row share inside them (None without [M+H]+ molecules)."""
    ok = np.isfinite(f[col].to_numpy(float))
    gid = f['m'].to_numpy()
    cn, mh = mol['cname'].to_numpy(), np.asarray(mh, bool)
    any_m = pd.Series(ok).groupby(gid).max().reindex(range(len(mol)), fill_value=False).to_numpy(bool)
    out = {}
    for c in sorted(set(cn)):
        rows = cn[gid] == c
        sel = cn == c
        rmh = rows & mh[gid]
        out[c] = {'rows': float(ok[rows].mean()) if rows.any() else None,
                  'molecules_any': float(any_m[sel].mean()), 'molecules': int(sel.sum()),
                  'mh_molecules': int((sel & mh).sum()),
                  'mh_share': float((sel & mh).sum() / max(sel.sum(), 1)),
                  'rows_in_mh': float(ok[rmh].mean()) if rmh.any() else None,
                  'molecules_any_in_mh': float(any_m[sel & mh].mean()) if (sel & mh).any() else None,
                  'rows_outside_mh': float(ok[rows & ~mh[gid]].mean()) if (rows & ~mh[gid]).any() else None}
    return out


def merge_judge(head: pd.DataFrame, scores: dict, col: str) -> pd.DataFrame:
    """head plus a `judge` column: the judge score `col` of each row, joined by (variant, seed, molecule_id, smiles);
    scores = {variant: DataFrame seed, molecule_id, smiles, col} (scripts/judge_score.py --rows); NaN when missing."""
    parts = []
    for v, s in scores.items():
        s = s[['seed', 'molecule_id', 'smiles', col]].drop_duplicates(['seed', 'molecule_id', 'smiles'])
        parts.append(s.assign(variant=v).rename(columns={col: 'judge'}))
    j = pd.concat(parts, ignore_index=True)
    j['seed'] = j['seed'].astype(head['seed'].dtype)
    j['molecule_id'] = j['molecule_id'].astype(str)
    out = head.assign(molecule_id=head['molecule_id'].astype(str)).merge(
        j, on=['variant', 'seed', 'molecule_id', 'smiles'], how='left', validate='many_to_one')
    assert len(out) == len(head)
    out['molecule_id'] = head['molecule_id'].to_numpy()
    return out


def ice_mask(f: pd.DataFrame, n_mol: int) -> np.ndarray:
    """Per molecule 0..n_mol-1: at least one head row with a finite ICEBERG score (molecules without head rows: False)."""
    ok = pd.Series(np.isfinite(f['ice'].to_numpy(float))).groupby(f['m'].to_numpy()).max()
    return ok.reindex(range(n_mol), fill_value=False).to_numpy(bool)


def boot_masks(seeds, report_seeds=None) -> dict:
    """Molecule masks of the bootstraps: all / s02 / s34. With report_seeds, only those seeds are bootstrapped at all
    ('all' = report_seeds, plus s02 or s34 when inside them): a blind run never prints the sealed seeds."""
    seeds = np.asarray(seeds)
    out = {'all': np.ones(len(seeds), bool), 's02': np.isin(seeds, [0, 1, 2]), 's34': np.isin(seeds, [3, 4])}
    if report_seeds is None:
        return out
    rep = set(int(s) for s in report_seeds)
    groups = {'s02': {0, 1, 2}, 's34': {3, 4}}
    return {'all': np.isin(seeds, sorted(rep)), **{k: out[k] for k, g in groups.items() if g <= rep}}


def _f(d, key) -> str:
    return hr.fmt(d[key]['v32']) if key in d else '-'


def load(head_dir, judge=None, judge_col='J512'):
    d = Path(head_dir)
    head = pd.read_parquet(d / 'head.parquet')
    if judge:   # {variant: scores parquet} of scripts/judge_score.py --rows
        head = merge_judge(head, {v: pd.read_parquet(p) for v, p in judge.items()}, judge_col)
        print(f'judge {judge_col}: finite on {np.isfinite(head["judge"].to_numpy(float)).mean():.4f} of the head rows',
              flush=True)
    mol = pd.read_parquet(d / 'mol.parquet')
    info = json.loads((d / 'build.json').read_text())
    mol['seed'] = mol['seed'].astype(int)
    # only for the 'no_gla' reproduction (ice_only never uses them): curated flags masked on generated rows and
    # their pairwise differences, exactly as head_rerank.head_features / PAIR_COLS
    gen = head['is_generated'].fillna(0).to_numpy() > 0
    for c in hr.CUR_FLAGS + ['cur4', 'lotus_refs']:
        if c in head.columns:
            head.loc[gen, c] = 0
    if 'lotus_refs' in head.columns:
        head['lotus_refs_log'] = np.log1p(head['lotus_refs'].astype(float))
    f = hr.pair_diffs(hs.build_features(head, K), ['cur4', 'in_lotus', 'lotus_refs_log'])
    return f, mol, info['production_features']


def frac_keep(mol: pd.DataFrame, frac: float, seed: int) -> np.ndarray:
    """Per molecule: kept for training at fraction `frac` of the truth IDENTITIES (learning curve). frac >= 1: all.
    One uniform draw per distinct string truth (sorted, rng seeded by `seed`), kept when < frac: every copy of an
    identity (variants, seeds) goes in or out together, and inside one seed the subsets are nested across fractions.
    Molecules without a string truth are never training rows anyway (no positive in the head); they are kept."""
    if frac >= 1.0:
        return np.ones(len(mol), bool)
    t = mol['truth'].to_numpy(object)
    is_id = np.array([isinstance(x, str) for x in t], bool)
    ids = np.array(sorted({x for x in t[is_id]}), dtype=object)
    u = dict(zip(ids, np.random.default_rng(seed).random(len(ids))))
    return np.array([u[x] < frac if ok else True for x, ok in zip(t, is_id)], bool)


def train_rows(fold, has_pos, gid, k, keep=None) -> np.ndarray:
    """Training rows of fold k: other folds, molecules with the truth in the head, and (keep, per molecule) kept."""
    tr = (fold != k) & has_pos
    return tr if keep is None else tr & np.asarray(keep, bool)[gid]


def frac_variants(name: str, fracs, seeds) -> list:
    """(set key, fraction, subsample seed) of a feature set: the full fraction once under the plain set name (so it
    is exactly the current head), every smaller fraction once per seed as 'name@f0.50s1'."""
    out = [(f'{name}@f{fr:.2f}s{sd}', fr, sd) for fr in fracs if fr < 1.0 for sd in seeds]
    if any(fr >= 1.0 for fr in fracs):
        out.append((name, 1.0, seeds[0]))
    return out


def seed_means(rrs: dict, name: str, fracs, seeds) -> dict:
    """Per fraction < 1 and config: per-molecule mean rr over the subsample seeds ('name@f0.50mean|config'), the
    expected list of a head trained on that fraction (paired later against the full head with head_rr_pair.py)."""
    out = {}
    for fr in fracs:
        if fr >= 1.0:
            continue
        pre = [f'{name}@f{fr:.2f}s{sd}|' for sd in seeds]
        for key in sorted({k.split('|', 1)[1] for k in rrs if k.startswith(pre[0])}):
            out[f'{name}@f{fr:.2f}mean|{key}'] = np.mean([rrs[p + key] for p in pre], axis=0)
    return out


def oof_scores(f, mol, feats, threads, keep=None):
    """Out-of-fold lambdarank scores of the head rows (folds of mol, molecules with the truth in the head train;
    keep: per-molecule training subsample of frac_keep, None = all)."""
    gid, y = f['m'].to_numpy(), f['label'].to_numpy()
    fold = mol['fold'].to_numpy()[gid]
    has_pos = pd.Series(y).groupby(gid).transform('max').to_numpy() > 0
    x = f[feats].to_numpy(float)
    p, rounds = hr.lgb_params('small', 'lambdarank', K, threads)
    s = np.full(len(f), np.nan)
    for k in range(int(fold.max()) + 1):
        tr = train_rows(fold, has_pos, gid, k, keep)
        grp = pd.Series(gid[tr]).groupby(gid[tr], sort=False).size().to_numpy()
        s[fold == k] = hr.fit(x[tr], y[tr], p, rounds, group=grp).predict(x[fold == k])
    return s


def base_lists(scores_path, ice_paths, keys):
    """{m: (raw identity list, fused identity list)} for the molecules of `keys` (DataFrame KEYS + m): rows by cv,
    first 60, identities of the export; fused = iceberg_stage.fused_order(top 50, lam 0.5, lock) as the kernel."""
    from casmi.iceberg_stage import fused_order
    from iceberg_fuse_oof import load_ice
    cols = ['variant', 'seed', 'molecule_id', 'ident', 'smiles', 'cv']
    df = pd.read_parquet(scores_path, columns=cols)
    df = df[df['variant'].isin(ice_paths)]
    df = df.sort_values(hr.KEYS + ['cv'], ascending=[True] * 3 + [False], kind='stable')
    df = df[df.groupby(hr.KEYS, sort=False).cumcount() < hr.SHORTLIST]
    ice = load_ice(ice_paths)
    mof = {tuple(k): m for k, m in zip(keys[hr.KEYS].itertuples(index=False), keys['m'])}
    out = {}
    for k, g in df.groupby(hr.KEYS, sort=False):
        m = mof.get(tuple(k))
        if m is None:
            continue
        smi = g['smiles'].tolist()
        ident_of = dict(zip(smi, g['ident']))
        rec = {'smiles': smi, 'score': g['cv'].to_numpy(float)}
        fused = fused_order(rec, ice.get(tuple(k), {}), 50, 0.5, True)
        out[m] = (dedup(smi, ident_of), dedup(fused, ident_of))
    return out


def dedup(order, ident_of) -> list:
    seen, out = set(), []
    for s in order[:hr.SHORTLIST]:
        k = ident_of.get(s)
        if k is None or not isinstance(k, str) or k in seen:
            continue
        seen.add(k)
        out.append(k)
        if len(out) == hr.MAX_OUT:
            break
    return out


def rr_of(lst, truth) -> float:
    for i, k in enumerate(lst[:hr.MAX_OUT]):
        if k == truth:
            return 1.0 / (i + 1)
    return 0.0


def apply_rule(f, s, conf, pick, thr, rule, lists, mol):
    """Per molecule: rr of the new list, changed / rw / wr against the base (fused) leader, list changed."""
    n = len(mol)
    truth = mol['truth'].to_numpy()
    rr = np.zeros(n)
    rec = np.zeros((n, 4), bool)   # changed, rw, wr, list_changed
    gid, pos, ident = f['m'].to_numpy(), f['pos'].to_numpy(), f['ident'].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(gid)) + 1, len(f)]
    head_of = {int(gid[a]): (a, b) for a, b in zip(starts[:-1], starts[1:])}
    for m in range(n):
        raw, fused = lists.get(m, ([], []))
        cur = raw if rule == 'reorder_raw' else fused
        new = cur
        if m in head_of and cur:
            a, b = head_of[m]
            ch = bool(conf[m] > thr)
            order = hs.head_order(pos[a:b], s[a:b], ch, pick[a:b])
            new = hs.final_list(cur, list(ident[a:b]), order, float(conf[m]), thr,
                                'lead' if rule == 'lead' else 'reorder')
        t = truth[m]
        rr[m] = rr_of(new, t)
        if new and fused:
            rec[m, 0] = new[0] != fused[0]
            rec[m, 1] = rec[m, 0] and fused[0] == t
            rec[m, 2] = rec[m, 0] and new[0] == t
        rec[m, 3] = new != fused
    return rr, rec


def summarise(rr, rec, base, mol, boot):
    out = {}
    cn = mol['cname'].to_numpy()
    for sub, b in boot.items():
        m = b.mask
        d = b.deltas((rr - base)[m])
        cnt = {}
        for c in sorted(set(cn[m])):
            sel = m & (cn == c)
            cnt[c] = {'n': int(sel.sum()), 'changes': int(rec[sel, 0].sum()), 'rw': int(rec[sel, 1].sum()),
                      'wr': int(rec[sel, 2].sum()), 'lists_changed': int(rec[sel, 3].sum())}
            cnt[c]['ww'] = cnt[c]['changes'] - cnt[c]['rw'] - cnt[c]['wr']
        # the rank 2-25 part of the MRR (rr of the molecules whose truth is not first) against the base
        lo = (rr < 1) & m
        lb = (base < 1) & m
        out[sub] = {'v32': d['v32'], 'class': d['class'], 'v32_abs': hr.weighted(rr, mol, m), 'leader_changes': cnt,
                    'rank2_25_v32': hr.weighted(np.where(rr < 1, rr, 0.0), mol, m),
                    'rank2_25_v32_base': hr.weighted(np.where(base < 1, base, 0.0), mol, m),
                    'n_not_first': int(lo.sum()), 'n_not_first_base': int(lb.sum())}
    return out


def evaluate(a):
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    t0 = time.time()
    judge = dict(x.split('=', 1) for x in a.judge) if a.judge else None
    f, mol, prod = load(a.head, judge, a.judge_col)
    ice_paths = dict(x.split('=', 1) for x in a.ice)
    lists = base_lists(a.scores, ice_paths, mol[hr.KEYS + ['m']])
    print(f'{len(mol)} molecules, {len(f)} head rows, base lists for {len(lists)} ({time.time() - t0:.0f} s)', flush=True)
    truth = mol['truth'].to_numpy()
    rr_raw = np.array([rr_of(lists.get(m, ([], []))[0], truth[m]) for m in range(len(mol))])
    rr_fused = np.array([rr_of(lists.get(m, ([], []))[1], truth[m]) for m in range(len(mol))])
    agree = float(np.mean(np.isclose(rr_raw, mol['rr'].to_numpy())))
    unit = np.where(mol['truth'].map(lambda t: isinstance(t, str)), mol['truth'].astype(str),
                    mol[hr.KEYS].astype(str).agg(':'.join, axis=1))
    cls = mol['cname'].to_numpy()
    sd = boot_masks(mol['seed'].to_numpy(), a.report_seeds)
    if a.report_seeds is not None:
        print(f'blind run: only seeds {a.report_seeds} are bootstrapped / reported ({int(sd["all"].sum())} molecules)',
              flush=True)
    boot = {k: hr.Boot(cls, unit, hr.W_V32, n=a.n_boot, mask=None if a.report_seeds is None and k == 'all' else m)
            for k, m in sd.items()}
    extra = {}
    if a.strata_ice:   # molecules with / without any ICEBERG score in their head (the judge covers every mode)
        ice = ice_mask(f, len(mol))
        extra['ice_share'] = {c: float(ice[(cls == c) & sd['all']].mean()) for c in sorted(set(cls))}
        for sub, msk in sd.items():
            boot[f'{sub}_ice'] = hr.Boot(cls, unit, hr.W_V32, n=a.n_boot, mask=msk & ice)
            boot[f'{sub}_noice'] = hr.Boot(cls, unit, hr.W_V32, n=a.n_boot, mask=msk & ~ice)
        print(f'molecules with ICEBERG in the head: {ice.mean():.3f}; by class {json.dumps(extra["ice_share"])}',
              flush=True)
    if 'judge' in f.columns:
        extra['judge_finite_rows'] = float(np.isfinite(f['judge'].to_numpy(float)).mean())
    if a.spectra:   # split by "the molecule has [M+H]+ spectra" (GLACIER can only help those)
        if a.report_seeds is not None:
            sys.exit('--spectra bootstraps seeds 3-4 explicitly: not allowed with --report-seeds')
        sp = {v: pd.read_parquet(p, columns=['seed', 'molecule_id', 'adduct', 'collision_energy_ev'])
              for v, p in (x.split('=', 1) for x in a.spectra)}
        mh = has_mh(mol, sp)
        mh_ce = has_mh(mol, sp, need_ce=True)
        extra['mh_ce_share'] = {c: float(mh_ce[cls == c].mean()) for c in sorted(set(cls))}
        if 'gla' in f.columns:
            extra['glacier_coverage_mh_ce'] = glacier_coverage(f, mol, mh_ce)
            extra['iceberg_coverage_mh_ce'] = glacier_coverage(f, mol, mh_ce, col='ice')
        s34 = mol['seed'].isin([3, 4]).to_numpy()
        for name, msk in (('s34_mh', s34 & mh), ('s34_nomh', s34 & ~mh), ('all_mh', mh), ('all_nomh', ~mh)):
            boot[name] = hr.Boot(cls, unit, hr.W_V32, n=a.n_boot, mask=msk)
        extra['mh_share'] = {c: float(mh[cls == c].mean()) for c in sorted(set(cls))}
        if 'gla' in f.columns:
            extra['glacier_coverage'] = glacier_coverage(f, mol, mh)
            print('GLACIER coverage of head rows:', json.dumps(extra['glacier_coverage']), flush=True)
    rep = {'args': vars(a), 'raw_rr_matches_build': agree, **extra,
           'base': {'raw_v32': hr.weighted(rr_raw, mol), 'fused_v32': hr.weighted(rr_fused, mol),
                    'fused_vs_raw': summarise(rr_fused, np.zeros((len(mol), 4), bool), rr_raw, mol, boot)},
           'sets': {}}
    print(f'raw rr matches the build: {agree:.4f}; v3.2 raw {rep["base"]["raw_v32"]:.4f} fused '
          f'{rep["base"]["fused_v32"]:.4f}; fused - raw {hr.fmt(rep["base"]["fused_vs_raw"]["all"]["v32"])}', flush=True)
    s02 = mol['seed'].isin([0, 1, 2]).to_numpy()
    rrs, chg = {'raw': rr_raw, 'fused': rr_fused}, {}
    runs = [v for base in a.sets for v in frac_variants(base, a.train_frac, a.frac_seed)]
    for name, frac, fseed in runs:
        feats = feature_list(name.split('@')[0], list(f.columns), prod)
        keep = frac_keep(mol, frac, fseed) if frac < 1.0 else None
        s = oof_scores(f, mol, feats, a.threads, keep)
        pick, conf = hs.pick_and_conf(f['m'].to_numpy(), f['pos'].to_numpy(), s, len(mol))
        fin = conf[s02 & np.isfinite(conf)]
        res = {'features': feats, 'configs': {}, 'train_frac': frac, 'frac_seed': fseed if frac < 1.0 else None,
               'kept_identities': len({t for t, k in zip(mol['truth'], keep if keep is not None else
                                                          np.ones(len(mol), bool)) if k and isinstance(t, str)}),
               'conf_quantiles_s02': {str(q): float(np.quantile(fin, q)) for q in (0.5, 0.9, 0.95, 0.98, 0.99)}}
        for rate in a.rates:
            thr = float(np.quantile(fin, 1 - rate))
            for rule in RULES:
                rr, rec = apply_rule(f, s, conf, pick, thr, rule, lists, mol)
                key = f'{rule}_r{rate:.3f}'
                rrs[f'{name}|{key}'], chg[f'{name}|{key}'] = rr, rec[:, 0]
                res['configs'][key] = {'threshold': thr, 'rate': rate, 'rule': rule,
                                       'vs_fused': summarise(rr, rec, rr_fused, mol, boot),
                                       'vs_raw': summarise(rr, rec, rr_raw, mol, boot)}
                if rule != 'lead':
                    # (1) the same leader decisions, head re-ordered vs only the leader moved; (2) ranks 2-25 alone:
                    # the delta against the fused list on the molecules whose leader did not change
                    lead = rrs[f'{name}|lead_r{rate:.3f}']
                    res['configs'][key]['vs_lead'] = {k: b.deltas((rr - lead)[b.mask]) for k, b in boot.items()}
                    keep = ~rec[:, 0]
                    res['configs'][key]['ranks2_25_same_leader'] = {
                        k: b.deltas(np.where(keep, rr - rr_fused, 0.0)[b.mask]) for k, b in boot.items()}
                c = res['configs'][key]['vs_fused']
                print(f'| {name} | {key} | thr {thr:.3f} | vs 0.353 s02 {_f(c, "s02")} | s34 '
                      f'{_f(c, "s34")} | all {_f(c, "all")} | vs raw s34 '
                      f'{_f(res["configs"][key]["vs_raw"], "s34")} |', flush=True)
        # the rate the selection rule picks (head_rerank.choose on s0-2 against the 0.353 list), per rule
        res['chosen_s02'] = {rule: hr.choose({k: c['vs_fused']['s02'] for k, c in res['configs'].items()
                                              if c['rule'] == rule and 's02' in c['vs_fused']}) for rule in RULES}
        rep['sets'][name] = res
        print(f'  {name}: {len(feats)} features, chosen on s0-2 {res["chosen_s02"]} ({time.time() - t0:.0f} s)',
              flush=True)
    if any(fr < 1.0 for fr in a.train_frac):   # learning curve: mean over the subsample seeds of each fraction
        rep['frac_means'] = {}
        for base in a.sets:
            for k, v in seed_means(rrs, base, a.train_frac, a.frac_seed).items():
                rrs[k] = v
                rep['frac_means'][k] = {'vs_fused': {s: b.deltas((v - rr_fused)[b.mask]) for s, b in boot.items()}}
                if f'{base}|{k.split("|", 1)[1]}' in rrs:
                    full = rrs[f'{base}|{k.split("|", 1)[1]}']
                    rep['frac_means'][k]['vs_full'] = {s: b.deltas((v - full)[b.mask]) for s, b in boot.items()}
                c = rep['frac_means'][k]
                print(f'| {k} | vs 0.353 s02 {_f(c["vs_fused"], "s02")} | s34 '
                      f'{_f(c["vs_fused"], "s34")} | all {_f(c["vs_fused"], "all")} |'
                      + (f' vs full s34 {_f(c["vs_full"], "s34")} | all {_f(c["vs_full"], "all")} |'
                         if 'vs_full' in c else ''), flush=True)
    if a.pair:   # paired v2 - v1 (same molecules, same base list): 'setA:setB' -> rr(A) - rr(B) per config
        rep['paired'] = {}
        for spec in a.pair:
            sa, sb = spec.split(':')
            res = {}
            keys = sorted({k.split('|', 1)[1] for k in rrs if k.startswith(f'{sa}|')})
            for key in keys:
                if f'{sb}|{key}' in rrs:
                    d = rrs[f'{sa}|{key}'] - rrs[f'{sb}|{key}']
                    res[key] = {k: b.deltas(d[b.mask]) for k, b in boot.items()}
            # each at the rate its own selection rule picks (reorder), and A chosen vs B at 2 %
            for rule in ('reorder',):
                ka, kb = rep['sets'][sa]['chosen_s02'][rule], rep['sets'][sb]['chosen_s02'][rule]
                if ka and kb:
                    d = rrs[f'{sa}|{ka}'] - rrs[f'{sb}|{kb}']
                    res[f'chosen:{ka}-vs-{kb}'] = {k: b.deltas(d[b.mask]) for k, b in boot.items()}
                    d = rrs[f'{sa}|{ka}'] - rrs[f'{sb}|{rule}_r0.020']
                    res[f'chosen:{ka}-vs-{rule}_r0.020'] = {k: b.deltas(d[b.mask]) for k, b in boot.items()}
            rep['paired'][spec] = res
            for key, r in res.items():
                print(f'| {spec} | {key} | s34 {_f(r, "s34")} | s02 {_f(r, "s02")} |'
                      + (f' s34 [M+H]+ {hr.fmt(r["s34_mh"]["v32"])} | s34 no [M+H]+ {hr.fmt(r["s34_nomh"]["v32"])} |'
                         if 's34_mh' in r else '')
                      + (f' s34 ICE {hr.fmt(r["s34_ice"]["v32"])} | s34 no ICE {hr.fmt(r["s34_noice"]["v32"])} |'
                         if 's34_ice' in r else ''), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    if a.rr_out:   # per-molecule rr of every order (paired comparisons later)
        pd.concat([mol[hr.KEYS + ['cname', 'truth']].reset_index(drop=True),
                   pd.DataFrame({f'rr:{k}': v for k, v in rrs.items()}),
                   pd.DataFrame({f'changed:{k}': v for k, v in chg.items()})], axis=1).to_parquet(a.rr_out, index=False)
    print(f'-> {out} ({time.time() - t0:.0f} s)', flush=True)


def head_config(feats, threshold, rule, rate, fallback=None) -> dict:
    """head.json of a trained head model. signals: the scorers its features need (ICEBERG; GLACIER when any gla
    column is used); fallback: sub-directory of the staged head/ holding the model to use when GLACIER is missing."""
    cfg = {'K': K, 'threshold': float(threshold), 'rule': rule, 'model': 'model.txt', 'features': 'features.json',
           'rate_oof': rate, 'note': 'leader changes only when conf (best non-leader minus leader score) > threshold; '
           'threshold = quantile 1-rate of the out-of-fold conf on harness seeds 0-2 (head_stage_oof.py oof)',
           'signals': ['ice', 'gla'] if any(c.startswith(('gla', 'd_gla')) for c in feats) else ['ice']}
    if fallback:
        cfg['fallback'] = fallback
    return cfg


def train(a):
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    f, mol, prod = load(a.head)
    feats = feature_list(a.set, list(f.columns), prod)
    gid, y = f['m'].to_numpy(), f['label'].to_numpy()
    has_pos = pd.Series(y).groupby(gid).transform('max').to_numpy() > 0
    x = f[feats].to_numpy(float)
    p, rounds = hr.lgb_params('small', 'lambdarank', K, a.threads)
    grp = pd.Series(gid[has_pos]).groupby(gid[has_pos], sort=False).size().to_numpy()
    model = hr.fit(x[has_pos], y[has_pos], p, rounds, group=grp)
    s_in = model.predict(x)
    _, conf_in = hs.pick_and_conf(gid, f['pos'].to_numpy(), s_in, len(mol))
    out.mkdir(parents=True)
    model.save_model(str(out / 'model.txt'))
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (out / 'features.json').write_text(json.dumps({'features': feats, 'set': a.set, 'K': K}, indent=1))
    cfg = head_config(feats, a.threshold, a.rule, a.rate, a.fallback)
    (out / 'head.json').write_text(json.dumps(cfg, indent=1))
    fin = conf_in[np.isfinite(conf_in)]
    info = {'commit': commit, 'command': ' '.join(sys.argv), 'head': a.head, 'rows': int(has_pos.sum()),
            'molecules': int(pd.Series(gid[has_pos]).nunique()), 'params': p, 'rounds': rounds,
            'ranker': 'data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone (cv = its out-of-fold scores, runs/2250563)',
            'in_sample_change_rate': float((fin > a.threshold).mean()),
            'in_sample_conf_quantiles': {str(q): float(np.quantile(fin, q)) for q in (0.5, 0.9, 0.98, 0.99)},
            'importance_gain_top': dict(sorted(zip(feats, map(float, model.feature_importance('gain'))),
                                               key=lambda kv: -kv[1])[:15])}
    (out / 'train.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1), flush=True)


def scale(a):
    """Score-derived head features: out-of-fold head vs heads of real inference dumps (final ranker)."""
    from casmi.iceberg_stage import read_dumps
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    f, mol, _ = load(a.head)
    rep = {'args': vars(a), 'quantiles': {}}
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    frames = {'oof': f}
    for spec in a.dumps:
        name, _, d = spec.partition('=')
        recs = read_dumps(d)
        heads = [hs.head_rows(r, {}, K, m=i) for i, r in enumerate(recs) if not r.get('first')]
        frames[name] = hs.build_features(pd.concat(heads, ignore_index=True), K)
    for name, x in frames.items():
        rep['quantiles'][name] = {}
        for c in SCALE_COLS + ['cv_z']:
            v = x[c].to_numpy(float)
            v = v[np.isfinite(v)]
            rep['quantiles'][name][c] = {str(q): float(np.quantile(v, q)) for q in qs}
            rep['quantiles'][name][c]['mean'] = float(v.mean())
        lead = x[x['pos'] == 0]
        rep['quantiles'][name]['margin_leader_rank2'] = {str(q): float(np.nanquantile(lead['gap_next'], q)) for q in qs}
        rep['quantiles'][name]['n_heads'] = int(x['m'].nunique())
    print(json.dumps(rep['quantiles'], indent=1), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('oof')
    e.add_argument('--head', required=True)
    e.add_argument('--scores', required=True)
    e.add_argument('--ice', nargs='+', required=True)
    e.add_argument('--sets', nargs='+', default=list(SETS))
    e.add_argument('--rates', nargs='+', type=float, default=RATES)
    e.add_argument('--n-boot', type=int, default=1000)
    e.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    e.add_argument('--out', required=True)
    e.add_argument('--rr-out', default=None, help='parquet of the per-molecule rr of every order')
    e.add_argument('--spectra', nargs='*', default=None,
                   help='variant=spectra.parquet (adducts): split by [M+H]+ molecules and GLACIER coverage')
    e.add_argument('--pair', nargs='*', default=None, help="'setA:setB': paired rr(A) - rr(B) for every config")
    e.add_argument('--judge', nargs='*', default=None,
                   help='variant=scores.parquet of scripts/judge_score.py --rows (head rows): adds the judge column')
    e.add_argument('--judge-col', default='J512', help='score column of the judge parquets')
    e.add_argument('--train-frac', nargs='+', type=float, default=[1.0],
                   help='learning curve: train each fold on these fractions of the truth identities of the training '
                   'folds (1.0 = all, the current head under the plain set name; smaller ones as set@fF.FFsS)')
    e.add_argument('--frac-seed', nargs='+', type=int, default=[0],
                   help='subsample seeds, one model per seed for every fraction < 1')
    e.add_argument('--strata-ice', action='store_true',
                   help='bootstrap also inside molecules with / without an ICEBERG score in the head')
    e.add_argument('--report-seeds', nargs='+', type=int, default=None,
                   help='blind run: bootstrap / report only these seeds (e.g. 0 1 2); the rr parquet keeps every '
                   'molecule, sealed, for a later confirmation with head_rr_pair.py --seeds 3 4')
    t = sub.add_parser('train')
    t.add_argument('--head', required=True)
    t.add_argument('--set', default='ice_only', choices=SETS)
    t.add_argument('--threshold', type=float, required=True)
    t.add_argument('--rate', type=float, required=True)
    t.add_argument('--rule', default='lead', choices=hs.RULES)
    t.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    t.add_argument('--fallback', default=None, help='head.json fallback: sub-dir of the staged head/ (e.g. v1) used '
                   'when the GLACIER scores are missing at inference')
    t.add_argument('--out', required=True)
    s = sub.add_parser('scale')
    s.add_argument('--head', required=True)
    s.add_argument('--dumps', nargs='+', required=True, help='name=dump dir (dump_*.jsonl of a real inference run)')
    s.add_argument('--out', required=True)
    a = ap.parse_args()
    {'oof': evaluate, 'train': train, 'scale': scale}[a.cmd](a)


if __name__ == '__main__':
    main()
