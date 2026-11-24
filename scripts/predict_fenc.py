"""Formula-conditioned encoder predictions per (molecule, formula): the mean over the molecule's non-empty spectra of
the bit probabilities predicted under that formula.

  predict_fenc.py --model runs/X/fenc/best --holdouts data/artifacts/holdout_v31_s{0,1,2} \
      --pairs runs/Y/fenc_formulas/formulas.parquet --out $SCRATCH/fenc_pred

`--pairs` lists (seed, molecule_id, formula key) (scripts/fenc_formulas.py or scripts/fenc_ltr_dataset.py); the
formula-free row ('' key) is added to every molecule. Output: OUT/s<seed>/{index.parquet, probs.npy}
(casmi.fencoder_score.save_pairs; new dirs). ~4 KB per pair: point OUT at node-local scratch for whole-window lists."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.encoder_data import ADDUCT_VOCAB, query_tokens  # noqa: E402
from casmi.fencoder_data import Annotator, formula_tokens  # noqa: E402
from casmi.fencoder_score import save_pairs  # noqa: E402

CHUNK = 16384


def predict_pairs(model, queries: pd.DataFrame, pairs: pd.DataFrame, device='cpu', batch=512, annotator=None):
    """(index, probs): index = the rows of `pairs` (molecule_id, formula) whose molecule has a non-empty spectrum,
    in the given order, plus expl_frac (mean explained intensity under the formula) and n_spectra; probs float16
    (len(index), n_bits) = mean over the spectra. A '' formula runs the model formula-free."""
    from casmi.fencoder import predict_probs_f   # lazy: torch is heavy
    tok, mids = query_tokens(queries)
    adducts = np.array([ADDUCT_VOCAB[i] if i < len(ADDUCT_VOCAB) else None for i in tok['adduct']], dtype=object)
    spectra = pd.Series(np.arange(len(mids))).groupby(mids, sort=False).apply(np.asarray).to_dict() if len(mids) else {}
    pairs = pairs[pairs['molecule_id'].isin(set(spectra))].reset_index(drop=True)
    n_bits = model.cfg.n_bits
    total, expl = np.zeros((len(pairs), n_bits), np.float64), np.zeros(len(pairs))
    counts = np.array([len(spectra[m]) for m in pairs['molecule_id']], np.int64)
    spec_idx = np.concatenate([spectra[m] for m in pairs['molecule_id']]) if len(pairs) else np.zeros(0, np.int64)
    pair_idx = np.repeat(np.arange(len(pairs)), counts)
    formulas = pairs['formula'].to_numpy()
    ann = annotator or Annotator()
    for s in range(0, len(spec_idx), CHUNK):
        si, pi = spec_idx[s:s + CHUNK], pair_idx[s:s + CHUNK]
        ft = formula_tokens({k: v[si] for k, v in tok.items()}, [formulas[p] or None for p in pi], adducts[si], ann)
        np.add.at(total, pi, predict_probs_f(model, ft, batch=batch, device=device).astype(np.float64))
        np.add.at(expl, pi, ft['expl_frac'].astype(np.float64))
    index = pairs[['molecule_id', 'formula']].copy()
    index['expl_frac'] = (expl / np.maximum(counts, 1)).astype(np.float32)
    index['n_spectra'] = counts
    return index, (total / np.maximum(counts, 1)[:, None]).astype(np.float16)


def predict_ensemble(models, queries: pd.DataFrame, pairs: pd.DataFrame, device='cpu', batch=512):
    """predict_pairs with the probabilities averaged over `models` (one model: identical to predict_pairs)."""
    ann, index, total = Annotator(), None, None
    for m in models:
        index, probs = predict_pairs(m, queries, pairs, device, batch, ann)
        if len(models) == 1:
            return index, probs
        total = probs.astype(np.float32) if total is None else total + probs
    return index, (total / len(models)).astype(np.float16)


def with_formula_free(pairs: pd.DataFrame) -> pd.DataFrame:
    """Distinct (molecule_id, formula) of `pairs` plus one '' row per molecule, grouped by molecule."""
    p = pairs[['molecule_id', 'formula']].copy()
    p['formula'] = p['formula'].fillna('')
    free = pd.DataFrame({'molecule_id': p['molecule_id'].unique(), 'formula': ''})
    return pd.concat([p, free], ignore_index=True).drop_duplicates().sort_values('molecule_id', kind='stable') \
        .reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', nargs='+', required=True, help='fencoder dir(s) (fencoder.pt + fencoder.json); several = averaged')
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--pairs', required=True, help='parquet with seed, molecule_id, formula')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--batch', type=int, default=512)
    args = ap.parse_args()
    from casmi.fencoder import load_fencoder
    from casmi.validation import seed_of
    models = [load_fencoder(m, args.device)[0] for m in args.model]
    pairs = pd.read_parquet(args.pairs, columns=['seed', 'molecule_id', 'formula'])
    for h in args.holdouts:
        seed, t0 = seed_of(h), time.time()
        index, probs = predict_ensemble(models, pd.read_parquet(Path(h) / 'queries.parquet'),
                                        with_formula_free(pairs[pairs['seed'] == seed]), args.device, args.batch)
        save_pairs(Path(args.out) / f's{seed}', index, probs)
        print(f'{h}: {index["molecule_id"].nunique()} molecules, {len(index)} pairs, '
              f'{int(index["n_spectra"].sum())} forward passes in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
