"""LightGBM LambdaRank reranker: grouped folds, training, prediction and a persistent model with a column guard."""
import json
import os
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .fingerprints import N_BITS
from .ranker import assemble

ENC_FEATURES = ['enc_cos', 'enc_tani', 'enc_cos_rel', 'enc_tani_rel']
REL_FEATURES = ['pop_rel', 'analog_rel', 'lib_cos_rel', 'nb_tani_max_rel']
GROUP_COLS = ['variant', 'seed', 'molecule_id']
# source column -> relative column (x - max(x) within each group)
_REL_SOURCES = {'pop': 'pop_rel', 'analog_score': 'analog_rel', 'lib_cos': 'lib_cos_rel',
                'nb_tani_max': 'nb_tani_max_rel', 'enc_cos': 'enc_cos_rel', 'enc_tani': 'enc_tani_rel',
                'net_t1_max': 'net_t1_max_rel', 'net_vote': 'net_vote_rel'}   # net_*: casmi.netfeat

LTR_PARAMS = dict(objective='lambdarank', metric='ndcg', eval_at=[1, 5, 25], lambdarank_truncation_level=30,
                  num_leaves=31, min_data_in_leaf=50, learning_rate=0.05, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, deterministic=True, seed=0)
NUM_ROUNDS = 2000
EARLY_STOPPING = 100


def unpack_bits(fps: np.ndarray) -> np.ndarray:
    """(n, 32) packed uint64 Morgan words -> (n, 2048) uint8 bits (same little-endian convention as morgan_packed)."""
    fps = np.ascontiguousarray(fps, dtype=np.uint64)
    return np.unpackbits(fps.view(np.uint8), axis=-1, bitorder='little')


def encoder_features(cand_fps: np.ndarray, probs: np.ndarray) -> dict:
    """Similarity between the encoder's predicted bit probabilities `probs` (2048,) and each candidate's fingerprint
    bits b: enc_cos = p.b / (|p||b|), enc_tani = p.b / (sum p + sum b - p.b) (soft Tanimoto). A candidate with no
    bits (or an all-zero p) gets 0. Returns {'enc_cos': (n,), 'enc_tani': (n,)} float64; the *_rel columns come
    from add_relative."""
    b = unpack_bits(cand_fps).astype(np.float64)
    p = np.asarray(probs, np.float64)
    if p.shape != (N_BITS,):
        raise ValueError(f'probs must have shape ({N_BITS},), got {p.shape}')
    inter = b @ p
    nb = b.sum(1)
    sp = float(p.sum())
    cos_den = float(np.linalg.norm(p)) * np.sqrt(nb)
    tani_den = sp + nb - inter
    cos = np.divide(inter, cos_den, out=np.zeros(len(b)), where=cos_den > 0)
    tani = np.divide(inter, tani_den, out=np.zeros(len(b)), where=tani_den > 0)
    return {'enc_cos': cos, 'enc_tani': tani}


def add_relative(df: pd.DataFrame, by) -> pd.DataFrame:
    """Add x_rel = x - max(x within group `by`) for each available source feature."""
    out = df.copy()
    for src, dst in _REL_SOURCES.items():
        if src in out.columns:
            out[dst] = out[src] - out.groupby(list(by))[src].transform('max')
    return out


def group_kfold(groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Fold per row; whole groups go to the currently lightest fold (shuffled by seed). Deterministic."""
    groups = np.asarray(groups)
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(uniq))
    load = np.zeros(n_splits, int)
    fold_of = np.zeros(len(uniq), int)
    for u in order:
        f = int(np.argmin(load))
        fold_of[u] = f
        load[f] += counts[u]
    return fold_of[inv]


def _group_key(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in GROUP_COLS if c in df.columns]
    if not cols:
        raise ValueError('no group columns')
    return pd.factorize(pd.MultiIndex.from_frame(df[cols]))[0]


def _valid_mask(key: np.ndarray, es_key=None, seed: int = 0) -> np.ndarray:
    """Rows of the internal early-stopping split (~10 % of the groups). With `es_key` (one value per row, e.g. the
    truth identity) whole es_key values go to one side, so the same identity is never on both sides."""
    basis = key if es_key is None else pd.factorize(np.asarray(es_key))[0]
    va = group_kfold(basis, 10, seed) == 0
    return va if (va.any() and not va.all()) else np.zeros(len(key), bool)


def train_lambdarank(df: pd.DataFrame, features, params=LTR_PARAMS, seed=0, num_threads=0, es_key=None,
                     num_rounds=None) -> lgb.Booster:
    """Train on groups with at least one positive. Early stopping (ndcg@25 only) on ~10% of internal groups, split
    by `es_key` (aligned with df rows) when given, else by query group. `num_rounds` trains exactly that many
    rounds on everything (no validation)."""
    features = list(features)
    key = _group_key(df)
    has_pos = pd.Series(df['label'].to_numpy() == 1).groupby(key).transform('any').to_numpy()
    es = None if es_key is None else np.asarray(es_key)[has_pos]
    df, key = df[has_pos], key[has_pos]
    if len(df) == 0:
        raise ValueError('no group with a positive label')
    order = np.argsort(key, kind='stable')
    df, key = df.iloc[order].reset_index(drop=True), key[order]
    if es is not None:
        es = es[order]
    va = np.zeros(len(df), bool) if num_rounds is not None else _valid_mask(key, es, seed)

    def ds(mask):
        return lgb.Dataset(df.loc[mask, features].to_numpy(float), label=df.loc[mask, 'label'].to_numpy(),
                           group=pd.Series(key[mask]).groupby(key[mask], sort=False).size().to_numpy(),
                           feature_name=features, free_raw_data=False)

    p = dict(params, seed=seed, num_threads=num_threads, verbose=-1, eval_at=[25], first_metric_only=True)
    dtrain = ds(~va) if va.any() else ds(np.ones(len(df), bool))
    if va.any():
        dval = ds(va)
        return lgb.train(p, dtrain, NUM_ROUNDS, valid_sets=[dval],
                         callbacks=[lgb.early_stopping(EARLY_STOPPING, first_metric_only=True, verbose=False)])
    return lgb.train(p, dtrain, num_rounds or NUM_ROUNDS)


def predict_scores(booster, df: pd.DataFrame, features, num_threads=1) -> np.ndarray:
    return booster.predict(df[list(features)].to_numpy(float), num_threads=num_threads)


def rerank(first, frame: pd.DataFrame, scores, exclude_ident=None) -> list:
    """`first` prefix, then candidates by descending score (ties by rule_rank), via ranker.assemble."""
    scores = np.asarray(scores, float)
    order = np.lexsort((frame['rule_rank'].to_numpy(float), -scores))
    return assemble(list(first), frame['smiles'].to_numpy()[order].tolist(), exclude_ident)


def _commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).resolve().parent).stdout.strip() or None
    except Exception:
        return None


class LTRModel:
    def __init__(self, booster, features, k):
        self._booster = booster
        self._pid = os.getpid() if booster is not None else None
        self._path = None
        self.features = list(features)
        self.k = k
        self.meta = {}

    @property
    def booster(self):
        if self._pid != os.getpid():  # lazy per-process load (fork + OpenMP safety)
            if self._path is None:
                raise RuntimeError('booster not available in this process')
            self._booster = lgb.Booster(model_file=str(self._path))
            self._pid = os.getpid()
        return self._booster

    def save(self, directory, train_variant='honest', weights=None, tau=None, analogs=None, params=None):
        """model.txt + features.json. `weights` (RankWeights spec), `tau` and `analogs` (index name) record how the
        training rows were generated; infer.py refuses a model whose weights/tau differ from the running ones.
        `params` (LightGBM overrides of LTR_PARAMS used in training) is recorded only when given."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(d / 'model.txt'))
        meta = {'features': self.features, 'k': self.k, 'lightgbm': lgb.__version__,
                'train_variant': train_variant, 'weights': weights, 'tau': tau, 'analogs': analogs,
                'commit': _commit()}
        if params is not None:
            meta['params'] = dict(params)
        (d / 'features.json').write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory):
        d = Path(directory)
        meta = json.loads((d / 'features.json').read_text())
        m = cls(None, meta['features'], meta['k'])
        m.meta = meta
        m._path = d / 'model.txt'
        m._pid = None
        return m

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        missing = [f for f in self.features if f not in frame.columns]
        if missing:
            raise ValueError(f'missing features: {missing}')
        return predict_scores(self.booster, frame, self.features, num_threads=1)
