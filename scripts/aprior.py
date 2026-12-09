"""Adduct prior (casmi/aprior.py): train the per-adduct classifiers on the timsTOF library of train.parquet and
score the candidates of an exported top-N.

  aprior.py train --library data/artifacts/library --lib enveda-180 --excl data/artifacts/encoder_excl_v31.json \
      --out data/artifacts/aprior_v1 [--threads 32]
  aprior.py score --model data/artifacts/aprior_v1 --topn runs/<id>/topn --out runs/<job>/aprior.parquet

train: one row per structure of the chosen library (identities of --excl left out, so the harness truths and
their neighbours are never seen); label of adduct a = the structure has a record with a, among the structures
recorded in a's ionisation mode. LightGBM per adduct, 5-fold out-of-fold AUC reported, final model on everything.
score: for every molecule of the export, the adducts of its query spectra are the observed pattern; each candidate
gets ap_pos (sum of log p over the observed adducts) and ap_full (plus log(1 - p) for the unobserved adducts of the
observed modes). Output rows: seed, molecule_id, base_rank, ap_pos, ap_full. Only train.parquet is used."""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.aprior import FEATURE_NAMES, adduct_features, pattern_loglik  # noqa: E402
from casmi.chem import ADDUCT_DELTA  # noqa: E402

MODE_OF = {a: ('positive' if a.endswith('+') else 'negative') for a in ADDUCT_DELTA}
MODE_TARGETS = ['mode:positive', 'mode:negative']


def featurize(smiles, threads: int) -> np.ndarray:
    smiles = list(smiles)
    if threads <= 1 or len(smiles) < 2000:
        return adduct_features(smiles)
    chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with Pool(threads) as pool:
        return np.concatenate(pool.map(adduct_features, chunks))


def auc(y, s) -> float:
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if y.all() or not y.any():
        return float('nan')
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def train(args):
    import lightgbm as lgb
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    meta = pd.read_parquet(Path(args.library) / 'meta.parquet', columns=['ik', 'smiles', 'adduct', 'mode', 'ingest_lib'])
    meta = meta[meta['ingest_lib'].isin(args.lib) & meta['adduct'].isin(list(ADDUCT_DELTA))]
    excl = set(json.loads(Path(args.excl).read_text())['ik']) if args.excl else set()
    meta = meta[~meta['ik'].isin(excl)]
    print(f'{len(meta)} records, {meta["ik"].nunique()} structures after {len(excl)} exclusions', flush=True)
    print(meta['adduct'].value_counts().to_string(), flush=True)
    structs = meta.groupby('ik').agg(smiles=('smiles', 'first'), adducts=('adduct', lambda s: sorted(set(s))),
                                     modes=('mode', lambda s: sorted(set(s)))).reset_index()
    print('modes per structure:', structs['modes'].map(tuple).value_counts().to_dict(), flush=True)
    print('adducts per structure:', structs['adducts'].map(len).value_counts().sort_index().to_dict(), flush=True)
    x = featurize(structs['smiles'], args.threads)
    fold = (pd.util.hash_array(structs['ik'].to_numpy(str)) % 5).astype(int)
    params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.3,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=args.threads, seed=0)
    out.mkdir(parents=True)
    info = {'lib': args.lib, 'excl': args.excl, 'structures': len(structs), 'features': FEATURE_NAMES, 'adducts': {}}
    for a in list(ADDUCT_DELTA) + MODE_TARGETS:
        if a in MODE_TARGETS:                                  # is the structure recorded in this mode at all?
            in_mode = np.ones(len(structs), bool)
            y = structs['modes'].map(lambda m: a.split(':')[1] in m).to_numpy()
        else:
            in_mode = structs['modes'].map(lambda m: MODE_OF[a] in m).to_numpy()
            y = structs['adducts'].map(lambda s: a in s).to_numpy()[in_mode]
        if y.sum() < 200 or (~y).sum() < 200:
            print(f'{a}: skipped ({int(y.sum())} positives of {len(y)})', flush=True)
            continue
        xa, fa = x[in_mode], fold[in_mode]
        oof = np.zeros(len(y))
        for f in range(5):
            b = lgb.train(params, lgb.Dataset(xa[fa != f], label=y[fa != f].astype(int)), args.rounds)
            oof[fa == f] = b.predict(xa[fa == f])
        final = lgb.train(params, lgb.Dataset(xa, label=y.astype(int)), args.rounds)
        final.save_model(str(out / f'adduct_{len(info["adducts"])}.txt'))
        info['adducts'][a] = {'file': f'adduct_{len(info["adducts"])}.txt', 'n': int(len(y)), 'rate': float(y.mean()),
                              'oof_auc': auc(y, oof)}
        print(f'{a}: n {len(y)}, rate {y.mean():.3f}, out-of-fold AUC {info["adducts"][a]["oof_auc"]:.3f}', flush=True)
    (out / 'meta.json').write_text(json.dumps(info, indent=1))


def score(args):
    import lightgbm as lgb
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    model = Path(args.model)
    info = json.loads((model / 'meta.json').read_text())
    adducts = list(info['adducts'])
    boosters = [lgb.Booster(model_file=str(model / info['adducts'][a]['file'])) for a in adducts]
    d = Path(args.topn)
    cands = pd.read_parquet(d / 'cands.parquet', columns=['seed', 'molecule_id', 'base_rank', 'smiles'])
    spec = pd.read_parquet(d / 'spectra.parquet', columns=['seed', 'molecule_id', 'adduct', 'ionization_mode'])
    if args.seeds:
        cands, spec = cands[cands['seed'].isin(args.seeds)], spec[spec['seed'].isin(args.seeds)]
    uniq = cands['smiles'].dropna().unique()
    print(f'{len(cands)} rows, {len(uniq)} unique SMILES, adducts {adducts}', flush=True)
    x = featurize(uniq, args.threads)
    p = np.stack([b.predict(x, num_threads=args.threads) for b in boosters], 1)
    row_of = pd.Series(np.arange(len(uniq)), index=uniq)
    idx = cands['smiles'].map(row_of).to_numpy()
    pattern = {k: (sorted(set(g['adduct'])), sorted(set(g['ionization_mode'])))
               for k, g in spec.groupby(['seed', 'molecule_id'], sort=False)}
    pos, full = np.full(len(cands), np.nan), np.full(len(cands), np.nan)
    start = 0
    for (seed, mid), g in cands.groupby(['seed', 'molecule_id'], sort=False):
        obs_names, modes = pattern.get((seed, mid), ([], []))
        obs_names = list(obs_names) + [f'mode:{m}' for m in modes]
        obs = [adducts.index(a) for a in obs_names if a in adducts]
        considered = [j for j, a in enumerate(adducts) if a in MODE_TARGETS or MODE_OF[a] in modes]
        rows = cands.index.get_indexer(g.index)
        ok = np.isfinite(idx[rows])
        if obs and ok.any():
            a, b = pattern_loglik(p[idx[rows][ok].astype(int)], obs, considered)
            pos[rows[ok]], full[rows[ok]] = a, b
        start += 1
    res = cands[['seed', 'molecule_id', 'base_rank']].copy()
    res['ap_pos'], res['ap_full'] = pos, full
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    print(f'scored {int(np.isfinite(pos).sum())}/{len(res)} rows of {start} molecules -> {out}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--library', required=True)
    t.add_argument('--lib', nargs='+', default=['enveda-180'])
    t.add_argument('--excl', default=None)
    t.add_argument('--rounds', type=int, default=300)
    t.add_argument('--threads', type=int, default=16)
    t.add_argument('--out', required=True)
    s = sub.add_parser('score')
    s.add_argument('--model', required=True)
    s.add_argument('--topn', required=True)
    s.add_argument('--seeds', type=int, nargs='*', default=None)
    s.add_argument('--threads', type=int, default=16)
    s.add_argument('--out', required=True)
    args = ap.parse_args()
    (train if args.cmd == 'train' else score)(args)


if __name__ == '__main__':
    main()
