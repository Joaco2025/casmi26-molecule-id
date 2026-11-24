"""LTR training rows with other encoder columns, for measurement (b) of the formula-conditioned encoder.

Takes an existing selection dataset (jobs/casmi_selG_chain.slurm: DATA = ltr_data_enc, GEN = gen_std gen_honest) and
writes a NEW one where only the encoder columns of the first K rows of every molecule (and of its generated rows)
change; rows, labels, fingerprints, generated candidates and fragment features stay those of the base chain, so the
re-trained ranker differs from the base only by the encoder behind enc_* / fenc_*.

  step 1  fenc_ltr_dataset.py --data D --gen G1 G2 --pairs-out P.parquet
          (seed, molecule_id, formula key) of every row: the list scripts/predict_fenc.py runs on
  step 2  fenc_ltr_dataset.py --data D --gen G1 G2 --out NEW [--plain DIR] [--fenc DIR] --mode replace|add
          --plain DIR  enc_cos / enc_tani from a plain encoder's predictions (DIR/s<seed>.parquet of the v2 queries)
          --fenc DIR   formula-conditioned predictions (DIR/s<seed>/): mode replace puts them in enc_cos / enc_tani,
                       mode add writes fenc_cos / fenc_tani / fenc_expl next to enc_*
Output: NEW/data (rows_<variant>.parquet, fps symlinks, molecules, recall.json) and NEW/gen_<variant>/."""
import argparse
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from casmi.fencoder_data import formula_key, parse_formula  # noqa: E402
from fenc_formulas import _smiles_formula  # noqa: E402

VARIANTS = ('std', 'honest')
GROUP = ['variant', 'seed', 'molecule_id']
ENC_COLS = ['enc_cos', 'enc_tani', 'fenc_cos', 'fenc_tani', 'fenc_expl']


def _key_of(smi):
    return formula_key(parse_formula(_smiles_formula(smi)))


def formula_keys(smiles, workers: int = 8) -> dict:
    """{smiles: canonical formula key ('' when it cannot be represented)} for the distinct SMILES."""
    uniq = list(pd.unique(pd.Series(smiles, dtype=object)))
    if workers > 1 and len(uniq) > 10000:
        with mp.get_context('fork').Pool(workers) as pool:
            keys = pool.map(_key_of, uniq, chunksize=5000)
    else:
        keys = [_key_of(s) for s in uniq]
    return dict(zip(uniq, keys))


def head_mask(rows: pd.DataFrame, k: int) -> np.ndarray:
    """True for the first k rows of every (variant, seed, molecule): the rows the ranker is trained on."""
    return (rows.groupby(GROUP, sort=False).cumcount() < k).to_numpy()


def rewrite(rows: pd.DataFrame, fps: np.ndarray, key_of: dict, mask: np.ndarray, plain: dict, fenc: dict, mode: str):
    """Copy of `rows` with the encoder columns of the masked rows recomputed (casmi.fencoder_score.candidate_features);
    unmasked rows keep enc_* and get 0 in the new fenc_* columns. `plain` = {(seed, molecule_id): probs} or None,
    `fenc` = {seed: FencPred} or None; `fps` is row-aligned packed Morgan."""
    from casmi.fencoder_score import candidate_features
    out = rows.copy()
    cols = {}
    idx_of = out[mask].groupby(GROUP, sort=False).indices
    pos = np.flatnonzero(mask)
    smiles = out['smiles'].to_numpy()
    for (_, seed, mid), loc in idx_of.items():
        i = pos[loc]
        f = candidate_features(np.asarray(fps[i]), [key_of[s] for s in smiles[i]],
                               plain=plain.get((int(seed), mid)) if plain is not None else None,
                               fenc=fenc[int(seed)].of(mid) if fenc is not None else None, mode=mode) \
            if (plain is not None or fenc is not None) else {}
        if plain is not None and 'enc_cos' not in f:      # no plain prediction for this molecule: 0, as the builder
            f.update(enc_cos=np.zeros(len(i)), enc_tani=np.zeros(len(i)))
        for c, v in f.items():
            if c not in cols:
                cols[c] = out[c].to_numpy(float).copy() if c in out else np.zeros(len(out))
            cols[c][i] = v
    for c, v in cols.items():
        out[c] = v
    return out


def _gen_fps(smiles):
    from casmi.fingerprints import morgan_packed
    return morgan_packed(list(smiles))


def gen_fingerprints(smiles: np.ndarray, workers: int) -> np.ndarray:
    chunks = [smiles[s:s + 20000] for s in range(0, len(smiles), 20000)]
    if workers > 1 and len(chunks) > 1:
        with mp.get_context('fork').Pool(workers) as pool:
            parts = pool.map(_gen_fps, chunks, chunksize=1)
    else:
        parts = [_gen_fps(c) for c in chunks]
    return np.concatenate(parts) if parts else np.zeros((0, 32), np.uint64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--gen', nargs='+', required=True, help='dirs with gen_rows_<variant>.parquet')
    ap.add_argument('--k', type=int, default=800)
    ap.add_argument('--pairs-out', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--plain', default=None)
    ap.add_argument('--fenc', default=None)
    ap.add_argument('--mode', default='replace', choices=['replace', 'add'])
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    if bool(args.pairs_out) == bool(args.out):
        ap.error('give exactly one of --pairs-out and --out')
    data, t0 = Path(args.data).resolve(), time.time()
    gen_paths = {v: next(p for d in args.gen for p in [Path(d).resolve() / f'gen_rows_{v}.parquet'] if p.exists())
                 for v in VARIANTS}

    if args.pairs_out:
        if Path(args.pairs_out).exists():
            raise SystemExit(f'{args.pairs_out} exists; refusing to overwrite')
        parts = []
        for v in VARIANTS:
            r = pd.read_parquet(data / f'rows_{v}.parquet', columns=GROUP + ['smiles'])
            g = pd.read_parquet(gen_paths[v], columns=GROUP + ['smiles'])
            parts += [r[head_mask(r, args.k)], g]
        allr = pd.concat(parts, ignore_index=True)
        key_of = formula_keys(allr['smiles'], args.workers)
        allr['formula'] = allr['smiles'].map(key_of)
        pairs = allr[['seed', 'molecule_id', 'formula']].drop_duplicates().reset_index(drop=True)
        pairs['seed'] = pairs['seed'].astype(int)
        Path(args.pairs_out).parent.mkdir(parents=True, exist_ok=True)
        pairs.to_parquet(args.pairs_out, index=False)
        per = pairs.groupby(['seed', 'molecule_id']).size()
        print(f'{len(pairs)} (seed, molecule, formula) pairs, {len(per)} molecules, formulas per molecule median '
              f'{per.median():.0f} p90 {per.quantile(0.9):.0f} max {per.max()} ({time.time() - t0:.0f}s)', flush=True)
        return

    from casmi.fencoder_score import FencPred
    from casmi.validation import load_enc_pred
    out = Path(args.out)
    out.mkdir(parents=True)   # FileExistsError: never overwrite
    seeds = sorted(int(s) for s in pd.read_parquet(data / 'molecules_std.parquet', columns=['seed'])['seed'].unique())
    plain = load_enc_pred([f'{args.plain}/s{s}.parquet' for s in seeds]) if args.plain else None
    fenc = {s: FencPred(Path(args.fenc) / f's{s}') for s in seeds} if args.fenc else None
    (out / 'data').mkdir()
    for v in VARIANTS:
        rows = pd.read_parquet(data / f'rows_{v}.parquet')
        fps = np.load(data / f'fps_{v}.npy', mmap_mode='r')
        gen = pd.read_parquet(gen_paths[v])
        key_of = formula_keys(pd.concat([rows['smiles'], gen['smiles']]), args.workers)
        new = rewrite(rows, fps, key_of, head_mask(rows, args.k), plain, fenc, args.mode)
        new.to_parquet(out / 'data' / f'rows_{v}.parquet', index=False)
        os.symlink((data / f'fps_{v}.npy').resolve(), out / 'data' / f'fps_{v}.npy')
        shutil.copy2(data / f'molecules_{v}.parquet', out / 'data' / f'molecules_{v}.parquet')
        gnew = rewrite(gen, gen_fingerprints(gen['smiles'].to_numpy(), args.workers), key_of, np.ones(len(gen), bool),
                       plain, fenc, args.mode)
        (out / f'gen_{v}').mkdir()
        gnew.to_parquet(out / f'gen_{v}' / f'gen_rows_{v}.parquet', index=False)
        gm = gen_paths[v].with_name(f'gen_molecules_{v}.parquet')
        if gm.exists():
            shutil.copy2(gm, out / f'gen_{v}' / gm.name)
        changed = [c for c in ENC_COLS if c in new.columns and (c not in rows.columns or not np.array_equal(
            new[c].to_numpy(float), rows[c].to_numpy(float), equal_nan=True))]
        m = head_mask(rows, args.k)
        desc = ', '.join(f'{c} pool {new.loc[m, c].mean():.4f} / gen {gnew[c].mean():.4f}' for c in changed)
        print(f'{v}: {len(new)} pool rows ({int(m.sum())} rewritten), {len(gnew)} generated rows; changed columns: '
              f'{desc} ({time.time() - t0:.0f}s)', flush=True)
    if (data / 'recall.json').exists():
        shutil.copy2(data / 'recall.json', out / 'data' / 'recall.json')


if __name__ == '__main__':
    main()
