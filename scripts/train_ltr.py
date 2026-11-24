"""Out-of-fold LambdaRank evaluation against the rule ranker, ablations and final model.

Folds: group_kfold over the truth identity of ALL rows (both variants), so a model never predicts a molecule whose
identity (in any seed or variant) it was trained on. Training uses `--train-variant` rows only; out-of-fold scores
are produced for both variants. Writes reports/ltr_oof_<tag>.json and reports/ltr_oof_<tag>_rr.json; with --final
OUT it also trains on all groups (median best iteration) and saves an LTRModel.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.ltr import ENC_FEATURES, GROUP_COLS, LTR_PARAMS, REL_FEATURES, LTRModel, add_relative, group_kfold, predict_scores, rerank, train_lambdarank  # noqa: E402
from casmi.netfeat import NET_FEATURES  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import BASE_FEATURES, assemble  # noqa: E402
from casmi.validation import CLASS_KEYS, LB_WEIGHTS, paired_bootstrap, paired_bootstrap_by_class  # noqa: E402

TOP = 25


def mol_key(variant, seed, mid) -> str:
    return f'{variant}:{int(seed)}:{mid}'


HOLDOUT_DIRS = {'std': 'data/artifacts/holdout_v2_s{seed}', 'honest': 'data/artifacts/holdout_v2h_s{seed}'}


def load_exclusions(root, variant: str, seeds) -> dict:
    """"<variant>:<seed>:<mid>" -> set of identities the harness removes from that molecule's output
    (exclude_ident of the holdout: the class-3 truth)."""
    out = {}
    for seed in seeds:
        path = Path(root) / Path(HOLDOUT_DIRS[variant].format(seed=seed)).name / 'exclusions.json'
        for mid, idents in json.loads(path.read_text()).get('ident', {}).items():
            out[mol_key(variant, seed, mid)] = set(idents)
    return out


def apply_exclusions(rows: pd.DataFrame, molecules: pd.DataFrame, excl: dict):
    """Apply the harness's exclude_ident: positive rows whose truth identity is excluded are dropped and the molecule
    has no truth (truth_ident None, truth_rank -1, truth_in_first False): rr 0 for rule and LTR, no positive to train on."""
    mk = row_keys(rows)
    drop = np.array([(t in excl.get(k, ())) and l == 1 for k, t, l in
                     zip(mk, rows['truth_ident'], rows['label'])], bool)
    mols = molecules.copy()
    hit = np.array([mol_key(v, s, m) in excl and t in excl[mol_key(v, s, m)] for v, s, m, t in
                    zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['truth_ident'])], bool)
    mols['truth_ident'] = mols['truth_ident'].astype(object)
    mols.loc[hit, 'truth_ident'] = None
    if 'truth_rank' in mols:
        mols.loc[hit, 'truth_rank'] = -1
    if 'truth_in_first' in mols:
        mols.loc[hit, 'truth_in_first'] = False
    return rows[~drop].reset_index(drop=True), mols


def row_keys(df: pd.DataFrame) -> np.ndarray:
    return np.array([mol_key(v, s, m) for v, s, m in zip(df['variant'], df['seed'], df['molecule_id'])], dtype=object)


def parse_features(spec: str) -> list:
    """'base[,enc][,-name...]' -> BASE_FEATURES + REL_FEATURES (+ ENC_FEATURES for 'enc') minus the dropped names
    (or an explicit list). M1 = 'base'; M2 = 'base,enc'; M2-coco = 'base,enc,-in_coconut'; M2-std = M2 with
    --train-variant std."""
    full = BASE_FEATURES + REL_FEATURES + ENC_FEATURES + NET_FEATURES
    out = []
    for part in [p.strip() for p in spec.split(',') if p.strip()]:
        if part == 'base':
            out += [f for f in BASE_FEATURES + REL_FEATURES if f not in out]
        elif part == 'enc':
            out += [f for f in ENC_FEATURES if f not in out]
        elif part == 'net':   # transductive test-test features (casmi.netfeat; dataset columns via --net)
            out += [f for f in NET_FEATURES if f not in out]
        elif part.startswith('-'):
            if part[1:] not in out:
                raise ValueError(f'cannot drop unknown feature {part[1:]}')
            out.remove(part[1:])
        elif part in full:
            out.append(part)
        else:
            raise ValueError(f'unknown feature {part}')
    return out


def parse_params(spec: str) -> dict:
    """'num_leaves=63,learning_rate=0.02,objective=rank_xendcg' -> LightGBM overrides (int, float or str values)."""
    out = {}
    for part in [p.strip() for p in (spec or '').split(',') if p.strip()]:
        key, sep, val = part.partition('=')
        if not sep or not key:
            raise ValueError(f'invalid param {part!r}; expected key=value')
        for cast in (int, float):
            try:
                out[key] = cast(val)
                break
            except ValueError:
                continue
        else:
            out[key] = val
    return out


def molecule_folds(rows: pd.DataFrame, cluster: dict, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Fold per row from a group_kfold over MOLECULES (one unit per molecule key, grouped by cluster[key], the truth
    identity), so the assignment does not depend on how many rows each molecule has (i.e. on K)."""
    keys = row_keys(rows)
    uniq = np.array(sorted(set(keys)), dtype=object)
    fold_u = group_kfold(np.array([str(cluster.get(k, k)) for k in uniq], dtype=object), n_splits, seed)
    fold_of = dict(zip(uniq, fold_u))
    return np.array([fold_of[k] for k in keys], int)


def attach_net(rows: pd.DataFrame, net: pd.DataFrame) -> pd.DataFrame:
    """rows + the columns of `net` (row-aligned, e.g. net_<variant>.parquet of ltr_sweep_net.py)."""
    if len(net) != len(rows):
        raise ValueError(f'net features have {len(net)} rows but the dataset has {len(rows)}')
    out = rows.copy()
    for c in net.columns:
        out[c] = net[c].to_numpy()
    return out


def require_columns(rows: pd.DataFrame, feats) -> None:
    missing = [f for f in feats if f not in rows.columns]
    if missing:
        raise ValueError(f'dataset lacks columns {missing}; build it with build_ltr_dataset.py --enc-pred')


def restrict_k(rows: pd.DataFrame, k: int) -> pd.DataFrame:
    """First k rows (dataset order = rule order) of every molecule."""
    pos = rows.groupby(GROUP_COLS, sort=False).cumcount().to_numpy()
    return rows[pos < k].reset_index(drop=True)


def _rr_from(out: list, truth_ident) -> float:
    if truth_ident is None or (isinstance(truth_ident, float) and np.isnan(truth_ident)):
        return 0.0
    for i, smi in enumerate(out[:TOP]):
        if identity(smi) == truth_ident:
            return 1.0 / (i + 1)
    return 0.0


def _rr(rows, molecules, scores, k) -> dict:
    scores = np.asarray(scores, float) if scores is not None else None
    keys = row_keys(rows)
    by_mol = {}
    for i, key in enumerate(keys):
        by_mol.setdefault(key, []).append(i)
    out = {}
    for v, s, m, ti, first in zip(molecules['variant'], molecules['seed'], molecules['molecule_id'],
                                  molecules['truth_ident'], molecules['first']):
        key = mol_key(v, s, m)
        idx = np.array(by_mol.get(key, [])[:k] if k else by_mol.get(key, []), int)
        first_l = [x for x in first.split(';') if x] if isinstance(first, str) else []
        frame = rows.iloc[idx]
        if scores is None:
            ordered = frame['smiles'].to_numpy()[np.argsort(frame['rule_rank'].to_numpy(float), kind='stable')]
            ranked = assemble(first_l, ordered.tolist())
        else:
            ranked = rerank(first_l, frame, scores[idx])
        out[key] = _rr_from(ranked, ti)
    return out


def oof_rr(rows, molecules, scores, k) -> dict:
    """"<variant>:<seed>:<mid>" -> rr@25 of rerank() on the first k rows of each molecule. `scores` is aligned with
    `rows`. Molecules without rows or without a positive stay in the dict with 0."""
    return _rr(rows, molecules, scores, k)


def rule_rr(rows, molecules, k=None) -> dict:
    """rr@25 of the rule order (rule_rank) through assemble, same keys as oof_rr."""
    return _rr(rows, molecules, None, k)


def ident_groups(rows: pd.DataFrame) -> np.ndarray:
    """Group key for the folds: the truth identity; a molecule with unknown identity is its own group."""
    ti, keys = rows['truth_ident'].to_numpy(object), row_keys(rows)
    return np.array([t if isinstance(t, str) else f'__{k}' for t, k in zip(ti, keys)], dtype=object)


def oof_scores(rows, features, train_variant, train_fn, predict_fn, n_splits=5, seed=0, folds=None):
    """Out-of-fold score for every row (both variants). Fold f: train on `train_variant` rows whose identity is not
    in fold f, predict all rows in fold f. `folds` (one per row) overrides the default row-balanced identity folds.
    Returns (scores, {'best_iteration': [...], 'models': [...]})."""
    folds = group_kfold(ident_groups(rows), n_splits, seed) if folds is None else np.asarray(folds)
    is_train = (rows['variant'] == train_variant).to_numpy()
    scores = np.zeros(len(rows))
    best, models = [], []
    for f in range(n_splits):
        model = train_fn(rows[is_train & (folds != f)], features)
        te = folds == f
        scores[te] = predict_fn(model, rows[te], features)
        best.append(getattr(model, 'best_iteration', None) if not isinstance(model, dict) else model.get('best_iteration'))
        models.append(model)
    return scores, {'best_iteration': best, 'models': models}


def class_mrr(rr: dict, cls_of: dict) -> dict:
    """Mean rr per class key (c1, c2, c2b, c3) over every molecule in rr, plus mrr_lb_est."""
    out = {}
    for key in sorted(set(cls_of.values())):
        vals = [v for m, v in rr.items() if cls_of[m] == key]
        out[f'mrr_{key}'] = float(np.mean(vals)) if vals else 0.0
        out[f'n_{key}'] = len(vals)
    out['mrr_lb_est'] = float(sum(w * out.get(f'mrr_{k}', 0.0) for k, w in LB_WEIGHTS.items()))
    out['mrr_all'] = float(np.mean(list(rr.values()))) if rr else 0.0
    return out


def rr_layout(rr_all: dict) -> dict:
    """{'ltr:<variant>': {'<variant>:<seed>:<mid>': rr}} -> {spec: {variant: {'<seed>:<mid>': rr}}}. The seed stays in
    the key: molecule ids repeat across seeds (the earlier export dropped it and the seeds overwrote each other)."""
    out = {}
    for spec_v, d in rr_all.items():
        spec, v = spec_v.split(':')
        out.setdefault(spec, {})[v] = {k.split(':', 1)[1]: x for k, x in d.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='dataset dir of build_ltr_dataset.py')
    ap.add_argument('--k', type=int, required=True)
    ap.add_argument('--train-variant', default='honest', choices=['std', 'honest'])
    ap.add_argument('--features', default='base')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--final', default=None, help='dir for the model trained on all groups')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--holdouts-root', default='data/artifacts', help='dir with holdout_v2_s*/holdout_v2h_s*')
    ap.add_argument('--reports', default='reports')
    # generation context of --data (build_ltr_dataset.py defaults); recorded in the --final model, checked by infer.py
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100', help='RankWeights spec of the dataset')
    ap.add_argument('--tau', type=float, default=0.8, help='library tau of the dataset')
    ap.add_argument('--analogs', default='analogs_val', help='AnalogIndex name used to build the dataset')
    # phase-3 sweep flags (defaults keep the phase-2 behaviour)
    ap.add_argument('--params', default='', help="LightGBM overrides of LTR_PARAMS, e.g. 'num_leaves=63,objective=rank_xendcg'")
    ap.add_argument('--fold-unit', default='rows', choices=['rows', 'molecules'],
                    help='rows: identity folds balanced by rows (phase 2); molecules: balanced by molecules (K-independent)')
    ap.add_argument('--net', default=None, help='dir with net_<variant>.parquet (row-aligned net_* columns, ltr_sweep_net.py)')
    args = ap.parse_args()

    feats = parse_features(args.features)
    data = Path(args.data)
    overrides = parse_params(args.params)
    params = dict(LTR_PARAMS, **overrides)

    def load_rows(v):
        r = pd.read_parquet(data / f'rows_{v}.parquet')
        return attach_net(r, pd.read_parquet(Path(args.net) / f'net_{v}.parquet')) if args.net else r
    rows = pd.concat([load_rows(v) for v in ('std', 'honest')], ignore_index=True)
    mols = pd.concat([pd.read_parquet(data / f'molecules_{v}.parquet') for v in ('std', 'honest')], ignore_index=True)
    mols_cls = {mol_key(v, s, m): CLASS_KEYS[int(c)] for v, s, m, c in
                zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['cls'])}
    cluster = {mol_key(v, s, m): (t if isinstance(t, str) else mol_key(v, s, m)) for v, s, m, t in
               zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['truth_ident'])}
    rows = restrict_k(rows, args.k)
    excl = {}
    for v in ('std', 'honest'):
        excl.update(load_exclusions(args.holdouts_root, v, sorted(mols.loc[mols['variant'] == v, 'seed'].unique())))
    n0 = len(rows)
    rows, mols = apply_exclusions(rows, mols, excl)   # harness exclude_ident (c3 truth) before anything else
    print(f'exclude_ident: {len(excl)} molecules, dropped {n0 - len(rows)} truth rows', flush=True)
    rows = add_relative(rows, GROUP_COLS)
    require_columns(rows, feats)
    print(f'rows={len(rows)} molecules={len(mols)} features={len(feats)} train={args.train_variant}', flush=True)

    folds = molecule_folds(rows, cluster, args.folds, 0) if args.fold_unit == 'molecules' else \
        group_kfold(ident_groups(rows), args.folds, 0)
    t0 = time.time()
    es_ident = ident_groups(rows)
    ident_of = pd.Series(es_ident, index=rows.index)

    def train_fn(df, features):
        return train_lambdarank(df, features, params=params, num_threads=args.threads,
                                es_key=ident_of.loc[df.index].to_numpy())

    def predict_fn(booster, df, features):
        return predict_scores(booster, df, features, num_threads=args.threads or 8)

    scores, info = oof_scores(rows, feats, args.train_variant, train_fn, predict_fn, args.folds, 0, folds=folds)
    print(f'oof done in {time.time() - t0:.0f}s best_iteration={info["best_iteration"]}', flush=True)

    report = {'tag': args.tag, 'k': args.k, 'train_variant': args.train_variant, 'features': feats,
              'best_iteration': info['best_iteration'], 'results': {},
              'params': overrides, 'fold_unit': args.fold_unit, 'net': args.net,
              'fold_of': {k: int(fo) for k, fo in zip(row_keys(rows), folds)}}
    gain = np.mean([m.feature_importance('gain') for m in info['models']], axis=0)
    report['importance_gain'] = dict(sorted(zip(feats, map(float, gain)), key=lambda t: -t[1]))
    rr_all = {}
    for v in ('std', 'honest'):
        mv = mols[mols['variant'] == v]
        sel = (rows['variant'] == v).to_numpy()
        rv = rows[sel].reset_index(drop=True)
        rl = oof_rr(rv, mv, scores[sel], args.k)
        rb = rule_rr(rv, mv, args.k)
        cls_v = {m: mols_cls[m] for m in rl}
        rr_all[f'ltr:{v}'], rr_all[f'rule:{v}'] = rl, rb
        res = {'ltr': class_mrr(rl, cls_v), 'rule': class_mrr(rb, cls_v),
               'bootstrap_by_class': paired_bootstrap_by_class(rb, rl, cls_v, clusters=cluster),
               'bootstrap_all': paired_bootstrap(rb, rl, clusters=cluster)}
        report['results'][v] = res
        print(f'[{args.tag}] {v} ltr lb={res["ltr"]["mrr_lb_est"]:.4f} rule lb={res["rule"]["mrr_lb_est"]:.4f} '
              f'all diff={res["bootstrap_all"]["diff"]:+.4f} CI=({res["bootstrap_all"]["lo"]:+.4f}, '
              f'{res["bootstrap_all"]["hi"]:+.4f})', flush=True)
        for c, b in res['bootstrap_by_class'].items():
            print(f'  {c} n={b["n"]} diff={b["diff"]:+.4f} CI=({b["lo"]:+.4f}, {b["hi"]:+.4f})', flush=True)

    out = Path(args.reports)
    out.mkdir(exist_ok=True)
    (out / f'ltr_oof_{args.tag}.json').write_text(json.dumps(report, indent=2))
    (out / f'ltr_oof_{args.tag}_rr.json').write_text(json.dumps(rr_layout(rr_all)))

    if args.final:
        from statistics import median
        its = [i for i in info['best_iteration'] if i]
        rounds = max(int(median(its)), 1) if its else None
        tr = rows[rows['variant'] == args.train_variant]
        booster = train_lambdarank(tr, feats, params=params, num_threads=args.threads, num_rounds=rounds)
        LTRModel(booster, feats, args.k).save(args.final, train_variant=args.train_variant, weights=args.weights,
                                              tau=args.tau, analogs=args.analogs,
                                              params=overrides or None)
        print(f'final model -> {args.final} rounds={rounds}', flush=True)


if __name__ == '__main__':
    main()
