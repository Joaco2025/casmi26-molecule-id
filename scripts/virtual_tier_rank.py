"""Ranking of the virtual-tier rows in the harness with the production ranker, out of fold by identity.

The production OOF (runs/2250563/oof.parquet) came from scripts/ltr_union_cv.py (P1: v2h + v3.1 exports, features of
ltr_gen_sel_v1_pop_top100, 5 identity folds seed 0, 500 rounds, LTR_PARAMS). Its fold models were not saved, so they
are re-fitted here with exactly that code path (same rows, folds, params, seed) and the re-fit is checked against
the dumped OOF scores (parity). No new training data in the main run: each fold model scores the tier rows of the
molecules it did not train on.

Union per molecule = export rows + tier rows (scripts/virtual_tier_rows.py); the within-molecule *_rel / fs *_rel /
*_rk features are recomputed over the union (what inference would do with the tier rows in the scored list). The
base order is the original OOF order (cv); policies merge tier rows (ordered by their union score) into it:

  union_sort          the whole union by union score (production with the tier rows simply added)
  free                base order kept, tier rows merged by union score from rank 1
  lock1               rank 1 = base rank 1, then free merge
  slots_k{k}_m{m}     tier rows only from rank k, at most m of them
  margin_{c1}_{c}     z-scored union scores: a tier row takes rank 1 only if it beats the leader by c1, lower ranks
                      only with margin c over the base row it displaces; at most 10 tier rows
  oracle              truth at rank 2 whenever it is an honest tier row of the molecule (before the cap)
  oracle_cap          same, only when it is in the capped tier rows

Per class: MRR of each policy, paired delta vs base with 95 % cluster bootstrap (clusters = truth identity), the v3.2
weighted delta, the c3 recall chain and the truth's rank among tier rows by the ranker and by the cheap scorers.
--retrain-cap R: one retraining experiment (tier rows of the training folds, the R best by gen_score per molecule,
truth-labelled, added to each fold's training data; same folds, 500 rounds) evaluated with the same table.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402

W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
GUARD = ('v31:c1', 'v2h:c2')
KEYS = ['variant', 'seed', 'molecule_id']
MAX_OUT = 25
SLOTS_K, SLOTS_M = (3, 6, 11, 16), (3, 5, 10)
MARGINS_C1, MARGINS_C = (1.0, 1.5, 2.0), (0.5, 1.0)
CHEAP = ('enc_tani', 'analog_score', 'gen_score')


# ---------------------------------------------------------------- pure functions (tests/test_virtual_tier_rank.py)

def dedup_order(idents, score) -> list:
    """Identities best-first by descending score (stable), one per identity, None dropped."""
    out, seen = [], set()
    for i in np.argsort(-np.asarray(score, float), kind='stable'):
        k = idents[i]
        if k is None or k in seen:
            continue
        seen.add(k)
        out.append(int(i))
    return out


def rr_at(order, truth, k: int = MAX_OUT) -> float:
    for pos, x in enumerate(order[:k], start=1):
        if x == truth:
            return 1.0 / pos
    return 0.0


def merge_lists(base_ids, base_s, tier_ids, tier_s, start: int = 1, max_tier=None, first_margin: float = 0.0,
                margin: float = 0.0, k: int = MAX_OUT) -> list:
    """Base order kept; ranks < start are the base's; from there each position takes the next tier row when its
    score beats the next base row's by more than the margin (first_margin at rank 1), at most max_tier tier rows.
    Both inputs are best-first; identities are deduplicated."""
    out = list(base_ids[:start - 1])
    seen = set(out)
    i, j, n_t = len(out), 0, 0
    while len(out) < k:
        can_t = j < len(tier_ids) and (max_tier is None or n_t < max_tier)
        has_b = i < len(base_ids)
        if not can_t and not has_b:
            break
        if can_t and has_b:
            m = first_margin if len(out) == 0 else margin
            take_t = tier_s[j] > base_s[i] + m
        else:
            take_t = can_t
        if take_t:
            x, j = tier_ids[j], j + 1
            if x not in seen:
                n_t += 1
        else:
            x, i = base_ids[i], i + 1
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def oracle_rr(base_rr: float, truth_in_tier: bool) -> float:
    return max(base_rr, 0.5) if truth_in_tier else base_rr


def zscore(x) -> tuple:
    x = np.asarray(x, float)
    sd = x.std()
    return x.mean(), (sd if sd > 0 else 1.0)


def policies() -> dict:
    out = {'free': dict(start=1), 'lock1': dict(start=2)}
    for k in SLOTS_K:
        for m in SLOTS_M:
            out[f'slots_k{k}_m{m}'] = dict(start=k, max_tier=m)
    for c1 in MARGINS_C1:
        for c in MARGINS_C:
            out[f'margin_{c1}_{c}'] = dict(start=1, max_tier=10, first_margin=c1, margin=c, z=True)
    for c in (0.0,) + MARGINS_C:   # rank 1 locked, then tier rows only with margin c (z) over the displaced row
        out[f'lock1_m{c}'] = dict(start=2, max_tier=10, margin=c, z=True)
    return out


def gate_inputs(idents, cv, lib_cos, in_coconut) -> dict:
    """Inference-time descriptors of one molecule's export list (no truth, no class): best library cosine of the
    list, z-margin of the leader over rank 2 (production scores, identity-deduplicated, z over the list), COCONUT
    member among the first 5 identities."""
    cv = np.asarray(cv, float)
    order = dedup_order(list(idents), cv)
    sd = cv.std() if len(cv) > 1 and cv.std() > 0 else 1.0
    z12 = float((cv[order[0]] - cv[order[1]]) / sd) if len(order) > 1 else np.inf
    lc = np.nan_to_num(np.asarray(lib_cos, float))
    coco = np.nan_to_num(np.asarray(in_coconut, float))
    return {'lib_max': float(lc.max()) if len(lc) else 0.0, 'z12': z12,
            'coco_top5': bool(coco[order[:5]].max() > 0) if order else False}


def gate_features(df, keyc, topn_specs) -> pd.DataFrame:
    rows = []
    for (v, s, m), g in df.groupby(KEYS, sort=False):
        x = gate_inputs(g['ident'].tolist(), g['cv'].to_numpy(float), g['lib_cos'].to_numpy(float),
                        g['in_coconut'].to_numpy(float))
        rows.append({'key': f'{v}:{s}:{m}', 'variant': v, 'seed': int(s), 'cname': g['cname'].iat[0], 'truth': g['truth'].iat[0],
                     'n_spectra': float(g['n_spectra'].iat[0]), 'is_pos': float(g['is_pos'].iat[0]), **x})
    out = pd.DataFrame(rows)
    neg = []
    for spec in topn_specs:
        fam, _, d = spec.partition('=')
        sp = pd.read_parquet(Path(d) / 'spectra.parquet', columns=['seed', 'molecule_id', 'ionization_mode'])
        a = sp.groupby(['seed', 'molecule_id'])['ionization_mode'].agg(lambda x: bool((x == 'negative').any()))
        neg.append(pd.DataFrame({'key': [f'{fam}:{s}:{m}' for s, m in a.index], 'any_neg': a.to_numpy()}))
    return out.merge(pd.concat(neg), on='key', how='left')


def molecule_policies(b_ids, b_cv, b_su, t_ids, t_su, truth, truth_in_tier: bool, truth_in_cap: bool) -> dict:
    """rr of every policy for one molecule. b_*: export rows (identities, original OOF score, union score); t_*: tier
    rows (identities, union score)."""
    bo = dedup_order(b_ids, b_cv)
    base_ids = [b_ids[i] for i in bo]
    base_s = np.asarray(b_su, float)[bo]
    to = dedup_order(t_ids, t_su)
    tier_ids = [t_ids[i] for i in to]
    tier_s = np.asarray(t_su, float)[to]
    mu, sd = zscore(np.concatenate([np.asarray(b_su, float), np.asarray(t_su, float)]))
    res = {'base': rr_at(base_ids, truth)}
    allid = list(b_ids) + list(t_ids)
    uo = dedup_order(allid, np.concatenate([np.asarray(b_su, float), np.asarray(t_su, float)]))
    res['union_sort'] = rr_at([allid[i] for i in uo], truth)
    for name, p in policies().items():
        p = dict(p)
        z = p.pop('z', False)
        bs, ts = ((base_s - mu) / sd, (tier_s - mu) / sd) if z else (base_s, tier_s)
        res[name] = rr_at(merge_lists(base_ids, bs, tier_ids, ts, **p), truth)
    res['oracle'] = oracle_rr(res['base'], truth_in_tier)
    res['oracle_cap'] = oracle_rr(res['base'], truth_in_cap)
    return res


# ---------------------------------------------------------------- data

def add_union_relative(u: pd.DataFrame) -> pd.DataFrame:
    from casmi.fragscore import add_frag_relative
    from casmi.ltr import add_relative
    return add_frag_relative(add_relative(u, KEYS), KEYS)


def build_union(df, tier, feats, include_hidden_only: bool) -> pd.DataFrame:
    t = tier if include_hidden_only else tier[~tier['hidden_only'].astype(bool)]
    b = df[KEYS + ['ident', 'is_truth', 'fold'] + feats].assign(src=0)
    t = t.reindex(columns=list(dict.fromkeys(KEYS + ['ident', 'is_truth', 'fold'] + feats + list(CHEAP)))).assign(src=1)
    u = pd.concat([b, t], ignore_index=True)
    for c in feats:
        u[c] = u[c].astype(float)
    return add_union_relative(u)


def predict_folds(models, u, feats, threads) -> np.ndarray:
    out = np.full(len(u), np.nan)
    for f, m in enumerate(models):
        te = (u['fold'] == f).to_numpy()
        if te.any():
            out[te] = m.predict(u.loc[te, feats].to_numpy(float), num_threads=threads)
    return out


def evaluate(u, score, mols, truth_of) -> tuple:
    """Per-molecule policy rr and tier-rank chain from a scored union frame."""
    rr, chain = {}, {}
    sc = np.asarray(score, float)
    for (v, s, m), g in u.groupby(KEYS, sort=False):
        key = f'{v}:{s}:{m}'
        truth = truth_of.get(key)
        bm = (g['src'] == 0).to_numpy()
        idx = g.index.to_numpy()
        b, t = g[bm], g[~bm]
        mrec = mols.get(key, {})
        rr[key] = molecule_policies(b['ident'].tolist(), b['cv'].to_numpy(float), sc[idx[bm]], t['ident'].tolist(),
                                    sc[idx[~bm]], truth, bool(mrec.get('truth_honest_not_in_list', False)),
                                    bool(mrec.get('truth_in_cap', False)))
        c = {}
        if len(t):
            tt = t['is_truth'].astype(bool).to_numpy()
            for name, vals in [('ranker', sc[idx[~bm]])] + [(x, t[x].to_numpy(float)) for x in CHEAP]:
                if tt.any():
                    order = np.argsort(-vals, kind='stable')
                    c[f'rank_{name}'] = float(np.flatnonzero(tt[order])[0] + 1)
        c['n_tier'] = int(len(t))
        chain[key] = c
    return rr, chain


def summarize(rr, chain, cls_of, cluster, mols, n_boot) -> dict:
    names = list(next(iter(rr.values())).keys())
    base = {k: v['base'] for k, v in rr.items()}
    classes = sorted({cls_of[k] for k in rr})
    rep = {'classes': {}, 'policies': {}, 'v32_base': weighted_score(base, cls_of, W_V32)}
    for c in classes:
        ks = [k for k in rr if cls_of[k] == c]
        x = {'n': len(ks), 'mrr': {n: float(np.mean([rr[k][n] for k in ks])) for n in names}}
        ch = pd.DataFrame([{**chain.get(k, {}), **mols.get(k, {})} for k in ks])
        for col in ('truth_in_window', 'truth_honest_not_in_list', 'truth_in_cap', 'truth_in_list'):
            if col in ch:
                x[col] = float(ch[col].fillna(False).astype(bool).mean())
        for name in ('ranker',) + CHEAP:
            col = f'rank_{name}'
            r = ch[col] if col in ch else pd.Series(dtype=float)
            x[f'tier_{name}'] = {f'top{n}': float((r <= n).sum() / len(ks)) for n in (1, 25, 100, 1000)}
            x[f'tier_{name}']['median_rank'] = float(r.median()) if r.notna().any() else None
        if 'n_tier' in ch:
            x['n_tier_median'] = float(ch['n_tier'].median())
        rep['classes'][c] = x
    for n in names:
        if n == 'base':
            continue
        b = class_weighted_bootstrap(base, {k: v[n] for k, v in rr.items()}, cls_of, W_V32, n=n_boot, clusters=cluster)
        per = {c: class_weighted_bootstrap(base, {k: v[n] for k, v in rr.items()}, cls_of, {c: 1.0}, n=n_boot,
                                           clusters=cluster) for c in classes}
        safe = bool(b['lo'] > 0 and all(per[c]['diff'] >= 0 for c in GUARD if c in per))
        rep['policies'][n] = {'v32_delta': b, 'class_delta': per, 'safe': safe}
    return rep


def print_report(tag, rep):
    classes = list(rep['classes'])
    print(f'\n==== {tag}: v3.2 base {rep["v32_base"]:.4f}')
    print('| class | n | base | in window | honest, not in list | in cap | in list | tier top25 | top100 | top1000 | med rank |')
    for c, x in rep['classes'].items():
        t = x['tier_ranker']
        print(f"| {c} | {x['n']} | {x['mrr']['base']:.4f} | {x.get('truth_in_window', 0):.3f} | "
              f"{x.get('truth_honest_not_in_list', 0):.3f} | {x.get('truth_in_cap', 0):.3f} | {x.get('truth_in_list', 0):.3f} | "
              f"{t['top25']:.3f} | {t['top100']:.3f} | {t['top1000']:.3f} | {t['median_rank']} |")
    print('| policy | v3.2 Δ [IC95] | ' + ' | '.join(classes) + ' | safe |')
    for n, p in sorted(rep['policies'].items(), key=lambda kv: -kv[1]['v32_delta']['diff']):
        b = p['v32_delta']
        print(f'| {n} | {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}] | ' + ' | '.join(
            f'{p["class_delta"][c]["diff"]:+.4f} [{p["class_delta"][c]["lo"]:+.4f}, {p["class_delta"][c]["hi"]:+.4f}]'
            for c in classes) + f' | {p["safe"]} |', flush=True)


def main():
    from casmi.ltr import LTR_PARAMS, group_kfold, train_lambdarank
    from ltr_union_cv import load
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', nargs='+', required=True)
    ap.add_argument('--model-features', required=True)
    ap.add_argument('--tier-rows', required=True, help='virtual_tier_rows.py output dir')
    ap.add_argument('--oof', required=True, help='production OOF dump (parity of the re-fitted fold models)')
    ap.add_argument('--rounds', type=int, default=500)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--retrain-cap', type=int, default=0)
    ap.add_argument('--models-to', default=None, help='save the re-fitted fold models here (new dir)')
    ap.add_argument('--models-from', default=None, help='load fold models saved by an earlier run (no re-fit)')
    ap.add_argument('--limit', type=int, default=0, help='evaluate only the first N molecules (smoke test)')
    ap.add_argument('--runs', default='main,kind3,children', help='which extra runs besides main (kind3, children)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; refusing to overwrite')
    t0 = time.time()
    df = load(args.topn)
    feats = [f for f in json.loads(Path(args.model_features).read_text())['features'] if f in df.columns]
    truth_key = df['truth'].fillna('?').to_numpy()
    df['fold'] = group_kfold(truth_key, args.folds, args.seed)
    import lightgbm as lgb
    models = []
    df['cv'] = np.nan
    for f in range(args.folds):
        tr = (df['fold'] != f).to_numpy()
        saved = Path(args.models_from) / f'fold{f}.txt' if args.models_from else None
        if saved is not None and saved.is_file():
            models.append(lgb.Booster(model_file=str(saved)))
        else:
            models.append(train_lambdarank(df[tr], feats, params=dict(LTR_PARAMS), seed=args.seed,
                                           num_threads=args.threads, es_key=truth_key[tr], num_rounds=args.rounds))
            if args.models_to:
                Path(args.models_to).mkdir(parents=True, exist_ok=True)
                models[-1].save_model(str(Path(args.models_to) / f'fold{f}.txt'))
        te = (df['fold'] == f).to_numpy()
        df.loc[te, 'cv'] = models[-1].predict(df.loc[te, feats].to_numpy(float), num_threads=args.threads)
        print(f'fold {f}: {int(tr.sum())} train rows [{time.time() - t0:.0f}s]', flush=True)
    oof = pd.read_parquet(args.oof, columns=KEYS + ['smiles', 'cv'])
    parity = {'n': len(oof), 'same_len': len(oof) == len(df)}
    if parity['same_len']:
        same_rows = bool((oof['molecule_id'].to_numpy() == df['molecule_id'].to_numpy()).all())
        parity.update(same_rows=same_rows, max_abs=float(np.nanmax(np.abs(oof['cv'].to_numpy() - df['cv'].to_numpy()))))
    print(f'parity vs {args.oof}: {parity}', flush=True)

    keyc = df['variant'].astype(str) + ':' + df['seed'].astype(str) + ':' + df['molecule_id'].astype(str)
    first = df.assign(key=keyc).drop_duplicates('key')
    cls_of = dict(zip(first['key'], first['cname']))
    truth_of = dict(zip(first['key'], first['truth']))
    cluster = {k: (t if isinstance(t, str) else k) for k, t in truth_of.items()}
    fold_of = dict(zip(first['key'], first['fold']))
    d = Path(args.tier_rows)
    tier = pd.concat([pd.read_parquet(p) for p in sorted(d.glob('rows_*.parquet'))], ignore_index=True)
    mols_df = pd.concat([pd.read_parquet(p) for p in sorted(d.glob('mols_*.parquet'))], ignore_index=True)
    mols_df['key'] = mols_df['variant'].astype(str) + ':' + mols_df['seed'].astype(str) + ':' + mols_df['molecule_id']
    mcols = [c for c in ('truth_in_window', 'truth_honest_not_in_list', 'truth_in_cap', 'truth_in_list') if c in mols_df]
    mols = {k: r for k, r in zip(mols_df['key'], mols_df[mcols].to_dict('records'))}
    tier['fold'] = (tier['variant'].astype(str) + ':' + tier['seed'].astype(str) + ':' + tier['molecule_id']).map(fold_of)
    print(f'{len(tier):,} tier rows, {tier["fold"].isna().sum()} without a fold [{time.time() - t0:.0f}s]', flush=True)
    tier = tier[tier['fold'].notna()].copy()
    dfe = df
    if args.limit:   # smoke test: only the molecules that have tier rows
        tkeys = set(tier['variant'].astype(str) + ':' + tier['seed'].astype(str) + ':' + tier['molecule_id'])
        dfe = df[keyc.isin(tkeys).to_numpy()].reset_index(drop=True)
    tier['fold'] = tier['fold'].astype(int)
    tier['label'] = tier['is_truth'].astype(int)

    report = {'args': vars(args), 'parity': parity, 'features': len(feats), 'runs': {}}
    out_rr = {}

    def run(tag, u, score, base_order=None):
        """base_order: per-row scores of the export rows defining the base order (default: production OOF cv).
        With a non-default base order the deltas stay against the production base (its own rr is base_self)."""
        bo = u['cv_base'] if base_order is None else base_order
        u = u.assign(cv=np.where(u['src'] == 0, bo, np.nan))
        rr, chain = evaluate(u, score, mols, truth_of)
        if base_order is not None:
            for k in rr:
                rr[k]['base_self'] = rr[k]['base']
                rr[k]['base'] = out_rr['main'][k]['base']
        rep = summarize(rr, chain, cls_of, cluster, mols, args.n_boot)
        print_report(tag, rep)
        report['runs'][tag] = rep
        out_rr[tag] = rr

    gates = gate_features(dfe, keyc if not args.limit else None, args.topn)
    gates.to_parquet(Path(args.out).with_name(Path(args.out).stem + '_gates.parquet'), index=False)
    runs = set(args.runs.split(','))
    for tag, hid in (('main', False), ('with_truth_children', True)):
        if tag != 'main' and 'children' not in runs:
            continue
        u = build_union(dfe, tier, feats, hid)
        u["cv_base"] = np.concatenate([dfe["cv"].to_numpy(), np.full(len(u) - len(dfe), np.nan)])
        su = predict_folds(models, u, feats, args.threads)
        run(tag, u, su)
        if tag == 'main':
            if 'kind3' in runs:
                k3 = u.copy()
                t = (k3['src'] == 1).to_numpy()
                k3.loc[t, 'gen_parent_kind'], k3.loc[t, 'gen_parent_rank'] = 3.0, np.nan
                run('kind3_rank_nan', k3, predict_folds(models, k3, feats, args.threads))
                del k3
            if args.retrain_cap:
                print(f'retraining with tier rows (cap {args.retrain_cap} per molecule)', flush=True)
                tt = u[u['src'] == 1].copy()
                tt['_r'] = tt.groupby(KEYS)['gen_score'].rank(ascending=False, method='first')
                add = tt[tt['_r'] <= args.retrain_cap].drop(columns='_r')
                trn = pd.concat([u[u['src'] == 0], add], ignore_index=False)
                trn['label'] = trn['is_truth'].astype(int)
                tk =(trn['variant'].astype(str) + ':' + trn['seed'].astype(str) + ':' + trn['molecule_id']).map(truth_of)
                tk = tk.fillna('?').to_numpy()
                rmodels = []
                for f in range(args.folds):
                    m = (trn['fold'] != f).to_numpy()
                    rmodels.append(train_lambdarank(trn[m], feats, params=dict(LTR_PARAMS), seed=args.seed,
                                                    num_threads=args.threads, es_key=tk[m], num_rounds=args.rounds))
                    if args.models_to:
                        rd = Path(args.models_to) / f'retrain_cap{args.retrain_cap}'
                        rd.mkdir(parents=True, exist_ok=True)
                        rmodels[-1].save_model(str(rd / f'fold{f}.txt'))
                    print(f'  retrain fold {f}: {int(m.sum())} rows [{time.time() - t0:.0f}s]', flush=True)
                del trn, add, tt
                tag = f'retrain_cap{args.retrain_cap}'
                sr = predict_folds(rmodels, u, feats, args.threads)
                run(tag, u, sr)                                     # base order = production OOF
                # the retrained ranker on the export rows alone (original features: no tier rows in the list)
                df_rt = predict_folds(rmodels, dfe.assign(src=0), feats, args.threads)
                u_rt = np.concatenate([df_rt, np.full(len(u) - len(dfe), np.nan)])
                run(tag + '_rtbase', u, sr, base_order=u_rt)         # base order = retrained, deltas vs production
                nontier = {}
                for k, x in out_rr[tag + '_rtbase'].items():
                    nontier[k] = x['base_self']
                base = {k: v['base'] for k, v in out_rr['main'].items()}
                report['retrain_nontier_order'] = {
                    c: class_weighted_bootstrap(base, nontier, cls_of, {c: 1.0}, n=args.n_boot, clusters=cluster)
                    for c in sorted({cls_of[k] for k in nontier})}
                report['retrain_nontier_order']['v32'] = class_weighted_bootstrap(base, nontier, cls_of, W_V32,
                                                                                  n=args.n_boot, clusters=cluster)
                print('retrained ranker, export rows only, vs production OOF:', json.dumps(
                    {c: round(v['diff'], 4) for c, v in report['retrain_nontier_order'].items()}), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    report['seconds'] = time.time() - t0
    Path(args.out).write_text(json.dumps(report, indent=1, default=float))
    pd.DataFrame([{'run': t, 'key': k, **v} for t, rr in out_rr.items() for k, v in rr.items()]).to_parquet(
        Path(args.out).with_suffix('.parquet'), index=False)
    print(f'-> {args.out} [{time.time() - t0:.0f}s]', flush=True)


if __name__ == '__main__':
    main()
