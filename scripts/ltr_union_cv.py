"""Grouped CV of the ranker over SEVERAL dumped exports (export_topn_v31.py --dump-cols <all model features>), e.g.
the v2h holdouts (what the packaged ranker is trained on: popular class-2 truths) and the v3.1 holdouts (the
realistic mix), to decide the training mix of the next ranker with every class out of fold, c2 popular included.

  ltr_union_cv.py --topn v2h=runs/A/topn v31=runs/B/topn --model-features <features.json> \
      [--train-classes v2h:c1,v2h:c2,v2h:c3,v2h:c2b] [--drop f1,f2] --out reports/ltr_union_<tag>.json

Folds are by truth identity over everything (the class-1 molecules are the same in both families, so they share a
fold). For each fold a LambdaRank (fixed rounds) is trained on the rows of the other folds whose class is in
--train-classes (default: all) and scores the held-out rows. Per class (family:class): MRR of base (the export's
ranker with the library prefix), base_none, cv (out-of-fold ranker with the prefix) and cv_none, and the paired
cluster bootstrap of cv_none against cv_ref (see --ref) when given, else against base.

Model variations, all measured the same way (out of fold, paired against --ref):
  --params k=v,...   LightGBM overrides (capacity / regularisation: num_leaves, min_data_in_leaf, lambda_l2, ...)
  --bag N            N rankers with different seeds (use with feature_fraction / bagging_fraction in --params),
                     averaged after a per-molecule z-score: variance reduction by averaging
  --train-frac f     train on a random fraction f of the truth identities of the training folds (learning curve)
  --model linear     conditional logit (softmax over the molecule's candidates) on standardised features, ridge
                     --l2: an interpretable-by-design baseline
  --permute          permutation importance on the held-out folds, by evidence channel (correlated columns are
                     shuffled together, inside each molecule): drop of cv_none per class
  --in-sample        also score the training rows of each fold (mean over folds): the train / out-of-fold gap"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.validation import CLASS_KEYS_V31, paired_bootstrap  # noqa: E402
from ltr_offline_cv import list_rr  # noqa: E402

GROUP_RULES = [('popularity', ('pop', 'log_nsid', 'log_npmid', 'rule_')), ('coconut', ('in_coconut',)),
               ('library', ('lib_',)), ('analogs', ('analog_', 'nb_')), ('encoder', ('enc_',)),
               ('fragments', ('fs_',)), ('generation', ('gen_', 'is_generated')),
               ('mass_and_context', ('mass_err', 'n_pool', 'n_same_formula', 'frac_same_formula', 'is_pos',
                                     'n_spectra', 'adduct_code', 'in_pool'))]


def parse_params(s: str) -> dict:
    """'a=1,b=0.5,c=x' -> {'a': 1, 'b': 0.5, 'c': 'x'} (LightGBM overrides)."""
    out = {}
    for kv in (p for p in s.split(',') if p):
        k, _, v = kv.partition('=')
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def zscore_by_group(x, key) -> np.ndarray:
    """Within-group z-score (NaN and constant groups -> 0), so scores of different rankers can be averaged."""
    x = np.asarray(x, float)
    s, key = pd.Series(np.where(np.isfinite(x), x, np.nan)), np.asarray(key)
    mean = s.groupby(key).transform('mean').to_numpy()
    var = (s * s).groupby(key).transform('mean').to_numpy() - mean * mean
    with np.errstate(invalid='ignore', divide='ignore'):
        z = (s.to_numpy() - mean) / np.sqrt(np.where(var > 1e-18, var, np.nan))
    return np.nan_to_num(z, nan=0.0)


def permute_within(x: np.ndarray, key, rng) -> np.ndarray:
    """Rows of `x` shuffled inside each group of `key` (all columns together): breaks the link between these
    columns and the label while keeping their per-molecule distribution (permutation importance)."""
    key = np.asarray(key)
    shuffled = np.lexsort((rng.random(len(key)), key))        # grouped, random inside each group
    out = np.empty_like(x)
    out[np.lexsort((np.arange(len(key)), key))] = x[shuffled]
    return out


def feature_groups(features) -> dict:
    """Features by evidence channel: correlated columns are permuted together (one alone hides behind its twins)."""
    out = {name: [] for name, _ in GROUP_RULES}
    out['other'] = []
    for f in features:
        for name, prefixes in GROUP_RULES:
            if any(f == p or f.startswith(p) for p in prefixes):
                out[name].append(f)
                break
        else:
            out['other'].append(f)
    return {k: v for k, v in out.items() if v}


def parse_perm_groups(s: str, features) -> dict:
    """'name=f1+f2,name2=f3' -> {name: [present features]} (groups with no present feature dropped): explicit
    permutation groups instead of the channel rules."""
    out = {}
    for part in (p for p in s.split(',') if p):
        name, _, cols = part.partition('=')
        present = [c for c in cols.split('+') if c in features]
        if present:
            out[name] = present
    return out


def fit_conditional_logit(x: np.ndarray, y, key, l2: float = 1.0, iters: int = 400, lr: float = 0.05) -> np.ndarray:
    """Linear listwise ranker: maximise the log-probability of the truth under a softmax over each molecule's
    candidates (conditional logit), ridge penalty l2, full-batch Adam. Returns the weights (score = x @ w): an
    interpretable-by-design baseline for the boosted ranker."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    _, gid = np.unique(np.asarray(key), return_inverse=True)
    n_g = int(gid.max()) + 1
    target = y / np.maximum(np.bincount(gid, weights=y, minlength=n_g)[gid], 1e-12)
    pos = x.T @ target
    w, m, v = np.zeros(x.shape[1]), np.zeros(x.shape[1]), np.zeros(x.shape[1])
    for t in range(1, iters + 1):
        s = x @ w
        mx = np.full(n_g, -np.inf)
        np.maximum.at(mx, gid, s)
        e = np.exp(s - mx[gid])
        p = e / np.bincount(gid, weights=e, minlength=n_g)[gid]
        grad = (x.T @ p - pos + l2 * w) / n_g
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w


def class_keep_mask(truth, cname, fracs: dict, seed: int = 0) -> np.ndarray:
    """Rows kept for training when class c keeps a random fraction fracs[c] of its truth identities (an identity is
    kept or dropped whole; classes without a fraction keep everything): changes the class mix of the training set."""
    truth, cname = np.asarray(truth), np.asarray(cname)
    if not fracs:
        return np.ones(len(truth), bool)
    ids, inv = np.unique(truth, return_inverse=True)
    u = np.random.default_rng(seed).random(len(ids))[inv]
    limit = np.array([fracs.get(c, 1.0) for c in pd.unique(cname)])
    return u < limit[pd.factorize(cname)[0]]


def libonly_decoy_mask(in_pool, is_gen, lib_cos, label, cname, classes) -> np.ndarray:
    """Rows that are library hits outside the mass pool (in_pool 0, not generated, lib_cos > 0) and not the truth, in
    the classes `classes`: the "library-only decoys" (in c2b / c2'' the truth's spectra are hidden, so these are its
    structural neighbours), dropped from training only by --train-drop-libonly-decoys."""
    in_pool, is_gen = np.nan_to_num(np.asarray(in_pool, float)), np.nan_to_num(np.asarray(is_gen, float))
    lib_cos, label = np.nan_to_num(np.asarray(lib_cos, float)), np.asarray(label)
    return (in_pool == 0) & (is_gen == 0) & (lib_cos > 0) & (label != 1) & np.isin(np.asarray(cname), list(classes))


def libhit_decoy_mask(lib_cos, label, cname, classes, min_cos: float) -> np.ndarray:
    """Rows with a library hit of cosine >= min_cos (in the pool or not) that are not the truth, in the classes
    `classes`: the high-cosine library decoys of c2b / c2'' (the truth's spectra are hidden, its enveda-180 neighbours
    remain), dropped from training only by --train-drop-libhit-decoys."""
    lib_cos, label = np.nan_to_num(np.asarray(lib_cos, float)), np.asarray(label)
    return (lib_cos >= min_cos) & (lib_cos > 0) & (label != 1) & np.isin(np.asarray(cname), list(classes))


def mask_frag_to_topn(df: pd.DataFrame, score_col: str, n: int) -> pd.DataFrame:
    """Copy of `df` whose fragment features exist only on each molecule's first n rows by `score_col` (what the
    cascade does with its first-stage ranker), with the within-molecule *_rel / *_rk recomputed over those rows."""
    from casmi.fragscore import FRAG_BASE, add_frag_relative
    by = ['variant', 'seed', 'molecule_id']
    out = df.copy()
    rank = out.groupby(by, sort=False)[score_col].rank(ascending=False, method='first')
    out.loc[~(rank <= n).to_numpy(), FRAG_BASE] = np.nan
    return add_frag_relative(out, by)


def hit_at(idents, scores, truth, n: int) -> float:
    """1.0 when the truth is among the first n distinct structures by descending score (recall of a stage)."""
    return float(list_rr([], idents, scores, truth, k=n, shortlist=10 ** 9) > 0)


def folds_like(truth_other, truth_key, fold) -> np.ndarray:
    """Fold of every row of another table (--train-topn): the fold of its truth in the scored table. A truth the
    scored table does not have ends the run (the two tables must hold the same molecules)."""
    fold_of = dict(zip(truth_key, fold))
    missing = sorted({t for t in truth_other if t not in fold_of})
    if missing:
        sys.exit(f'--train-topn has {len(missing)} truths that --topn lacks (e.g. {missing[:3]})')
    return np.fromiter((fold_of[t] for t in truth_other), int, len(truth_other))


class Linear:
    """Standardisation (training rows) + missing indicators + conditional logit."""

    def __init__(self, df, feats, l2):
        x = df[feats].to_numpy(float)
        self.feats = feats
        self.mu, self.sd = np.nanmean(x, 0), np.nanstd(x, 0)
        self.sd = np.where(self.sd > 0, self.sd, 1.0)
        self.miss = np.flatnonzero(~np.isfinite(x).all(0))
        key = (df['variant'].astype(str) + ':' + df['seed'].astype(str) + ':' + df['molecule_id'].astype(str)).to_numpy()
        has_pos = pd.Series(df['label'].to_numpy() == 1).groupby(key).transform('any').to_numpy()
        self.w = fit_conditional_logit(self.design(x)[has_pos], df['label'].to_numpy()[has_pos], key[has_pos], l2)

    def design(self, x):
        z = np.nan_to_num((x - self.mu) / self.sd, nan=0.0, posinf=0.0, neginf=0.0)
        return np.hstack([z, (~np.isfinite(x[:, self.miss])).astype(float)])

    def predict(self, x, num_threads=1):
        return self.design(np.asarray(x, float)) @ self.w

    def weights(self):
        names = list(self.feats) + [f'{self.feats[i]}__missing' for i in self.miss]
        return dict(zip(names, (float(v) for v in self.w)))


def splice(base: pd.DataFrame, rep: pd.DataFrame, rep_keys) -> pd.DataFrame:
    """Rows of `base` whose (seed, molecule_id) is not in rep_keys, then all rows of `rep` (columns of base only):
    a partial re-export (export_topn_v31.py --only-single-mode) replaces those molecules of a full export."""
    keys = {(int(s), str(m)) for s, m in rep_keys}
    drop = np.fromiter(((int(s), str(m)) in keys for s, m in zip(base['seed'], base['molecule_id'])), bool, len(base))
    missing = [c for c in base.columns if c not in rep.columns]
    if missing:
        sys.exit(f'--replace export lacks columns {missing[:5]}')
    return pd.concat([base[~drop], rep[list(base.columns)]], ignore_index=True)


SIDE_KEYS = ['variant', 'seed', 'molecule_id', 'ident']


def join_side(df: pd.DataFrame, side: pd.DataFrame):
    """Left join of a small side table keyed by (variant, seed, molecule_id, ident) onto the export rows, row order
    kept, missing values 0 (a side table only lists the rows where its features are non-zero). Returns (df, columns
    added). Duplicate side keys end the run."""
    cols = [c for c in side.columns if c not in SIDE_KEYS]
    if side.duplicated(SIDE_KEYS).any():
        raise ValueError('side table has duplicate (variant, seed, molecule_id, ident) keys')
    clash = [c for c in cols if c in df.columns]
    if clash:
        raise ValueError(f'side columns already in the export: {clash}')
    out = df.merge(side, on=SIDE_KEYS, how='left', validate='many_to_one')
    out[cols] = out[cols].fillna(0)
    return out, cols


def load(specs, replace=None):
    """replace: {family: dir of a partial export whose molecules replace those of the family's export}."""
    parts = []
    replace = replace or {}
    for spec in specs:
        fam, _, d = spec.partition('=')
        d = Path(d)
        mols = pd.read_parquet(d / 'molecules.parquet')[['seed', 'molecule_id', 'cls', 'truth', 'first']]
        cands = pd.read_parquet(d / 'cands.parquet')
        if fam in replace:
            r = Path(replace[fam])
            rm = pd.read_parquet(r / 'molecules.parquet')[['seed', 'molecule_id', 'cls', 'truth', 'first']]
            rk = list(zip(rm['seed'], rm['molecule_id']))
            cands = splice(cands, pd.read_parquet(r / 'cands.parquet'), rk)
            mols = splice(mols, rm, rk)
            print(f'{fam}: {len(rm)} molecules replaced from {r}', flush=True)
        df = cands.merge(mols, on=['seed', 'molecule_id'], how='left')
        df['variant'] = fam
        df['cname'] = fam + ':' + df['cls'].map(lambda c: CLASS_KEYS_V31.get(int(c), str(c)))
        parts.append(df)
        print(f'{fam}: {len(mols)} molecules, {len(df)} rows', flush=True)
    df = pd.concat(parts, ignore_index=True)
    df['label'] = df['is_truth'].astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', nargs='+', required=True)
    ap.add_argument('--replace', nargs='+', default=None, help='family=dir of a partial export whose molecules replace '
                    'those of the --topn export of that family (scored rows only; see splice)')
    ap.add_argument('--folds-from-train', action='store_true', help='with --train-topn: folds are computed on the '
                    'training table and mapped to the scored rows by truth, so the fold models do not depend on how '
                    'many rows the scored export has (same models scoring more rows)')
    ap.add_argument('--train-topn', nargs='+', default=None, help='exports of the same molecules whose rows train the '
                    'fold models, while the rows of --topn are scored (e.g. train on features as the packaged model '
                    'saw them, score on corrected ones). lgbm only; not with the training-row masks or the cascade')
    ap.add_argument('--model-features', required=True)
    ap.add_argument('--side', default=None, help='parquet keyed by (variant, seed, molecule_id, ident) whose other '
                    'columns are joined to the rows (missing 0) and added to the model features (join_side)')
    ap.add_argument('--train-classes', default='')
    ap.add_argument('--drop', default='')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--rounds', type=int, default=250)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--params', default='')
    ap.add_argument('--bag', type=int, default=1)
    ap.add_argument('--train-frac', type=float, default=1.0)
    ap.add_argument('--model', choices=['lgbm', 'linear'], default='lgbm')
    ap.add_argument('--l2', type=float, default=1.0)
    ap.add_argument('--permute', action='store_true')
    ap.add_argument('--perm-groups', default='', help="with --permute: explicit groups 'name=f1+f2,...' (parse_perm_groups); "
                    'the per-molecule rr of each permuted group is stored as rr_perm')
    ap.add_argument('--in-sample', action='store_true')
    ap.add_argument('--class-frac', default='', help='fam:class=f,... keep a fraction f of the truth identities of a '
                    'class in training (class mix of the training set)')
    ap.add_argument('--stage1-features', default=None, help='features.json of the first-stage ranker: simulate the '
                    'cascade on an export whose fragment features cover more rows than the first-stage top-N. An '
                    'out-of-fold first stage is trained here and the fragment features are kept only on its top '
                    '--stage1-topn rows of every molecule (training and held-out rows alike)')
    ap.add_argument('--stage1-topn', type=int, default=100)
    ap.add_argument('--stage1-rounds', type=int, default=278)
    ap.add_argument('--stage1-train-classes', default='', help='classes the first stage trains on (default: all)')
    ap.add_argument('--recall-at', type=int, default=0, help='also report the share of molecules whose truth is in '
                    'the first N structures by the out-of-fold score (recall of a first-stage ranker)')
    ap.add_argument('--train-drop-libonly-decoys', default='', help='fam:class,... drop the library-only decoy rows '
                    '(libonly_decoy_mask) of these classes from TRAINING only; every row is still scored')
    ap.add_argument('--train-drop-libhit-decoys', default='', help='fam:class,... drop the rows with a library hit of '
                    'cosine >= --decoy-min-cos that are not the truth (libhit_decoy_mask) from TRAINING only')
    ap.add_argument('--decoy-min-cos', type=float, default=0.8)
    ap.add_argument('--ref', default=None, help='a previous output of this script: per-molecule cv_none to pair against')
    ap.add_argument('--dump-scores', default=None, help='also write a parquet with the out-of-fold score of every row '
                    '(variant, seed, molecule_id, cname, ident, smiles, is_truth, truth, cv + --dump-cols): scripts/ceiling.py')
    ap.add_argument('--dump-cols', default='', help='extra feature columns for --dump-scores')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    if args.dump_scores and Path(args.dump_scores).exists():
        sys.exit(f'{args.dump_scores} exists; refusing to overwrite')
    from casmi.ltr import LTR_PARAMS, group_kfold, train_lambdarank
    df = load(args.topn, dict(s.split('=', 1) for s in args.replace) if args.replace else None)
    drop = {c for c in args.drop.split(',') if c}
    side_cols = []
    if args.side:
        if args.train_topn:
            sys.exit('--side does not combine with --train-topn')
        n0 = len(df)
        df, side_cols = join_side(df, pd.read_parquet(args.side))
        assert len(df) == n0
        print(f'side table {args.side}: {side_cols}; rows with a non-zero value: '
              f'{int((df[side_cols] != 0).any(axis=1).sum())} of {len(df)}', flush=True)
    feats = [f for f in json.loads(Path(args.model_features).read_text())['features'] if f in df.columns and f not in drop]
    feats += [c for c in side_cols if c not in drop and c not in feats]
    keep = {c for c in args.train_classes.split(',') if c} or set(df['cname'].unique())
    trainable = df['cname'].isin(keep).to_numpy()
    truth_key = df['truth'].fillna('?').to_numpy()
    fold = group_kfold(truth_key, args.folds, args.seed)
    dtr = None
    if args.train_topn:
        if (args.stage1_features or args.class_frac or args.train_drop_libonly_decoys or args.train_drop_libhit_decoys
                or args.train_frac < 1.0 or args.model != 'lgbm' or args.in_sample):
            sys.exit('--train-topn does not combine with the cascade, the training-row masks, linear or --in-sample')
        dtr = load(args.train_topn)
        absent = [f for f in feats if f not in dtr.columns]
        if absent:
            sys.exit(f'--train-topn lacks features {absent}')
        tk_tr = dtr['truth'].fillna('?').to_numpy()
        if args.folds_from_train:   # folds of the training table (row counts of the scored table do not move them)
            fold_tr = group_kfold(tk_tr, args.folds, args.seed)
            fold = folds_like(truth_key, tk_tr, fold_tr)
        else:
            fold_tr = folds_like(tk_tr, truth_key, fold)
        trainable_tr = dtr['cname'].isin(keep).to_numpy()
    if args.stage1_features:                                  # cascade simulation with an out-of-fold first stage
        s1_feats = [f for f in json.loads(Path(args.stage1_features).read_text())['features'] if f in df.columns]
        s1_keep = {c for c in args.stage1_train_classes.split(',') if c} or set(df['cname'].unique())
        s1_train = df['cname'].isin(s1_keep).to_numpy()
        df['s1'] = np.nan
        for f in range(args.folds):
            tr = (fold != f) & s1_train
            b = train_lambdarank(df[tr], s1_feats, seed=args.seed, num_threads=args.threads,
                                 es_key=truth_key[tr], num_rounds=args.stage1_rounds)
            df.loc[fold == f, 's1'] = b.predict(df.loc[fold == f, s1_feats].to_numpy(float), num_threads=args.threads)
        had = int(df['fs_int'].notna().sum())
        df = mask_frag_to_topn(df, 's1', args.stage1_topn)
        print(f'first stage ({len(s1_feats)} features, {args.stage1_rounds} rounds, classes {sorted(s1_keep)}): fragment '
              f'features on {int(df["fs_int"].notna().sum())} of the {had} rows that had them', flush=True)
    fracs = {k: float(v) for k, v in parse_params(args.class_frac).items()}
    trainable = trainable & class_keep_mask(truth_key, df['cname'].to_numpy(), fracs, args.seed)
    decoy_classes = {c for c in args.train_drop_libonly_decoys.split(',') if c}
    if decoy_classes:
        dm = libonly_decoy_mask(df['in_pool'], df['is_generated'], df['lib_cos'], df['label'], df['cname'], decoy_classes)
        print(f'library-only decoys of {sorted(decoy_classes)} dropped from training: {int((dm & trainable).sum())} rows',
              flush=True)
        trainable = trainable & ~dm
    hit_classes = {c for c in args.train_drop_libhit_decoys.split(',') if c}
    if hit_classes:
        dm = libhit_decoy_mask(df['lib_cos'], df['label'], df['cname'], hit_classes, args.decoy_min_cos)
        print(f'library-hit decoys (lib_cos >= {args.decoy_min_cos}) of {sorted(hit_classes)} dropped from training: '
              f'{int((dm & trainable).sum())} rows', flush=True)
        trainable = trainable & ~dm
    if args.train_frac < 1.0:                                  # learning curve: fewer training identities
        ids = np.unique(truth_key)
        chosen = set(ids[np.random.default_rng(args.seed).random(len(ids)) < args.train_frac])
        trainable = trainable & np.fromiter((t in chosen for t in truth_key), bool, len(df))
    params = dict(LTR_PARAMS, **parse_params(args.params))
    mol_key = (df['variant'].astype(str) + ':' + df['seed'].astype(str) + ':' + df['molecule_id'].astype(str)).to_numpy()
    if args.perm_groups:
        groups = parse_perm_groups(args.perm_groups, feats) if args.permute else {}
    else:
        groups = feature_groups(feats) if args.permute else {}
    df['cv'] = np.nan
    df['ins'], n_ins = 0.0, np.zeros(len(df))
    for g in groups:
        df[f'perm_{g}'] = np.nan
    weights = []
    rng = np.random.default_rng(args.seed + 1)

    def score(models, x, key):
        if len(models) == 1:
            return models[0].predict(x, num_threads=args.threads)
        return np.mean([zscore_by_group(m.predict(x, num_threads=args.threads), key) for m in models], 0)

    for f in range(args.folds):
        tr = (fold != f) & trainable
        if args.model == 'linear':
            models = [Linear(df[tr], feats, args.l2)]
            weights.append(models[0].weights())
        elif dtr is not None:
            ttr = (fold_tr != f) & trainable_tr
            models = [train_lambdarank(dtr[ttr], feats, params=params, seed=args.seed + b, num_threads=args.threads,
                                       es_key=tk_tr[ttr], num_rounds=args.rounds) for b in range(args.bag)]
        else:
            models = [train_lambdarank(df[tr], feats, params=params, seed=args.seed + b, num_threads=args.threads,
                                       es_key=truth_key[tr], num_rounds=args.rounds) for b in range(args.bag)]
        te = fold == f
        xte = df.loc[te, feats].to_numpy(float)
        df.loc[te, 'cv'] = score(models, xte, mol_key[te])
        for g, cols in groups.items():
            idx = [feats.index(c) for c in cols]
            xp = xte.copy()
            xp[:, idx] = permute_within(xte[:, idx], mol_key[te], rng)
            df.loc[te, f'perm_{g}'] = score(models, xp, mol_key[te])
        if args.in_sample:
            ins = (fold != f) & trainable
            df.loc[ins, 'ins'] += zscore_by_group(score(models, df.loc[ins, feats].to_numpy(float), mol_key[ins]), mol_key[ins])
            n_ins[ins] += 1
        print(f'  fold {f}: {int(tr.sum())} train rows, {len(models)} model(s)', flush=True)
    if args.dump_scores:
        extra = [c for c in args.dump_cols.split(',') if c and c in df.columns]
        Path(args.dump_scores).parent.mkdir(parents=True, exist_ok=True)
        df[['variant', 'seed', 'molecule_id', 'cname', 'ident', 'smiles', 'is_truth', 'truth', 'cv'] + extra].to_parquet(
            args.dump_scores, index=False)
        print(f'out-of-fold scores of {len(df)} rows -> {args.dump_scores}', flush=True)
    variants = ['base', 'base_none', 'cv', 'cv_none'] + [f'perm_{g}' for g in groups] + (['ins'] if args.in_sample else [])
    rr, cname, cluster, hit = {}, {}, {}, {}
    for (fam, seed, mid), g in df.groupby(['variant', 'seed', 'molecule_id'], sort=False):
        key = f'{fam}:{seed}:{mid}'
        first, truth, ids = json.loads(g['first'].iat[0]), g['truth'].iat[0], g['ident'].tolist()
        base, cv = g['base_score'].to_numpy(float), g['cv'].to_numpy(float)
        rr[key] = {'base': list_rr(first, ids, base, truth), 'base_none': list_rr([], ids, base, truth),
                   'cv': list_rr(first, ids, cv, truth), 'cv_none': list_rr([], ids, cv, truth)}
        for gname in groups:
            rr[key][f'perm_{gname}'] = list_rr([], ids, g[f'perm_{gname}'].to_numpy(float), truth)
        if args.in_sample:
            rr[key]['ins'] = list_rr([], ids, g['ins'].to_numpy(float), truth) if n_ins[g.index[0]] > 0 else np.nan
        if args.recall_at:
            hit[key] = hit_at(ids, cv, truth, args.recall_at)
        cname[key], cluster[key] = g['cname'].iat[0], truth or key
    ref_all = json.loads(Path(args.ref).read_text()) if args.ref else {}
    ref, ref_hit = ref_all.get('rr'), ref_all.get('hit')
    res = {'topn': args.topn, 'side': args.side, 'side_cols': side_cols, 'seed': args.seed,
           'train_topn': args.train_topn, 'train_classes': sorted(keep), 'dropped': sorted(drop), 'features': len(feats),
           'params': parse_params(args.params), 'bag': args.bag, 'train_frac': args.train_frac, 'model': args.model,
           'class_frac': fracs, 'recall_at': args.recall_at, 'hit': hit,
           'train_drop_libonly_decoys': sorted(decoy_classes),
           'train_drop_libhit_decoys': sorted(hit_classes), 'decoy_min_cos': args.decoy_min_cos,
           'rounds': args.rounds, 'by_class': {}, 'rr': {k: v['cv_none'] for k, v in rr.items()}}
    if groups and args.perm_groups:
        res['perm_groups'] = groups
        res['rr_perm'] = {g: {k: v[f'perm_{g}'] for k, v in rr.items()} for g in groups}
    if weights:
        res['linear_weights'] = {k: float(np.mean([w[k] for w in weights if k in w])) for k in weights[0]}
    for c in sorted(set(cname.values())):
        keys = [k for k in rr if cname[k] == c]
        r = {'n': len(keys), 'trained_on': c in keep,
             **{v: float(np.nanmean([rr[k][v] for k in keys])) for v in variants}}
        r['cv_none_vs_base'] = paired_bootstrap({k: rr[k]['base'] for k in keys}, {k: rr[k]['cv_none'] for k in keys},
                                                clusters=cluster)
        if ref is not None:
            r['cv_none_vs_ref'] = paired_bootstrap({k: ref[k] for k in keys if k in ref},
                                                   {k: rr[k]['cv_none'] for k in keys if k in ref}, clusters=cluster)
        for gname in groups:
            r[f'drop_{gname}'] = paired_bootstrap({k: rr[k][f'perm_{gname}'] for k in keys},
                                                  {k: rr[k]['cv_none'] for k in keys}, clusters=cluster)
        if hit:
            r['hit'] = float(np.mean([hit[k] for k in keys]))
            if ref_hit:
                r['hit_vs_ref'] = paired_bootstrap({k: ref_hit[k] for k in keys if k in ref_hit},
                                                   {k: hit[k] for k in keys if k in ref_hit}, clusters=cluster)
        res['by_class'][c] = r
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print(f'{"class":<12} {"n":>5} {"base":>7} {"b_none":>7} {"cv":>7} {"cv_none":>8}  cv_none vs ' + ('ref' if ref else 'base')
          + ('   in-sample' if args.in_sample else ''))
    for c, r in res['by_class'].items():
        x = r.get('cv_none_vs_ref', r['cv_none_vs_base'])
        print(f'{c:<12} {r["n"]:>5} {r["base"]:>7.4f} {r["base_none"]:>7.4f} {r["cv"]:>7.4f} {r["cv_none"]:>8.4f}  '
              f'{x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}]' + (f'   {r["ins"]:.4f}' if args.in_sample else '')
              + ('' if r['trained_on'] else '  (not in training)'))
    if hit:
        print(f'recall@{args.recall_at} of the out-of-fold order (truth among the first {args.recall_at} structures):')
        for c, r in res['by_class'].items():
            x = r.get('hit_vs_ref')
            print(f'{c:<12} {r["hit"]:.4f}' + (f'  {x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}] vs ref' if x else ''))
    if groups:
        print('permutation importance (drop of cv_none when the channel is shuffled inside each molecule):')
        print(f'{"class":<12} ' + ' '.join(f'{g[:10]:>10}' for g in groups))
        for c, r in res['by_class'].items():
            print(f'{c:<12} ' + ' '.join(f'{r[f"drop_{g}"]["diff"]:>+10.4f}' for g in groups))
    if weights:
        top = sorted(res['linear_weights'].items(), key=lambda kv: -abs(kv[1]))[:20]
        print('linear weights (standardised features, mean over folds):', ', '.join(f'{k} {v:+.2f}' for k, v in top))


if __name__ == '__main__':
    main()
