"""Encoder predictions per molecule: the mean over the molecule's (non-empty) spectra, all ionisation modes, of the
sigmoid bit probabilities. Writes one parquet with columns source (queries path), molecule_id, probs (float16 list).

Queries of holdout_v2 and holdout_v2h are identical: pass one of them per seed (the dataset builder maps the
prediction to both variants by seed)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.encoder_data import query_tokens  # noqa: E402


def predict_molecules(model, queries: pd.DataFrame, device='cpu', batch=1024) -> pd.DataFrame:
    """molecule_id, probs (float16 array per molecule). Molecules without a non-empty spectrum are absent.
    `model` may be a list of encoders: their per-spectrum probabilities are averaged (ensemble)."""
    from casmi.encoder import predict_probs   # lazy: torch is heavy
    models = model if isinstance(model, (list, tuple)) else [model]
    tokens, mids = query_tokens(queries)
    if len(mids) == 0:
        return pd.DataFrame({'molecule_id': pd.Series([], dtype=object), 'probs': pd.Series([], dtype=object)})
    p = sum(predict_probs(m, tokens, batch=batch, device=device).astype(np.float64) for m in models) / len(models)
    codes, uniq = pd.factorize(mids)
    total = np.zeros((len(uniq), p.shape[1]))
    np.add.at(total, codes, p)
    mean = (total / np.bincount(codes)[:, None]).astype(np.float16)
    return pd.DataFrame({'molecule_id': list(uniq), 'probs': list(mean)})


def write_predictions(parts, path) -> None:
    """parts: [(source, frame with molecule_id, probs)] -> parquet source, molecule_id, probs (list<float16>)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    src, mid, probs = [], [], []
    for source, df in parts:
        src += [str(source)] * len(df)
        mid += df['molecule_id'].tolist()
        probs += [np.asarray(x, np.float16) for x in df['probs']]
    width = len(probs[0]) if probs else 0
    flat = pa.array(np.concatenate(probs) if probs else np.zeros(0, np.float16))
    offsets = pa.array(np.arange(len(probs) + 1, dtype=np.int32) * width)
    pq.write_table(pa.table({'source': src, 'molecule_id': mid, 'probs': pa.ListArray.from_arrays(offsets, flat)}), path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, nargs='+',
                    help='encoder dir(s) (encoder.pt + encoder.json); several = ensemble (mean of probabilities)')
    ap.add_argument('--queries', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--batch', type=int, default=256)
    args = ap.parse_args()
    from casmi.encoder import load_encoder
    model = [load_encoder(d, args.device)[0] for d in args.model]
    parts = []
    for q in args.queries:
        df = predict_molecules(model, pd.read_parquet(q), args.device, args.batch)
        print(f'{q}: {len(df)} molecules', flush=True)
        parts.append((q, df))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_predictions(parts, args.out)


if __name__ == '__main__':
    main()
