"""De novo decoding of target formulas for a set of molecules (casmi/generator.py beam search), run as a SUBPROCESS
by kaggle/inference/infer.py (the parent never imports torch) and by the training-data jobs (same decode code).

Inputs: --requests parquet (molecule_id, targets 'F1;F2;F3', optional seed) and --enc-pred parquet(s): either the
infer.py encoder output (molecule_id, probs) or predict_encoder.py holdout files (source, molecule_id, probs; the seed
comes from the source path). Per molecule the n_return budget is split evenly over its formulas (as
generate_candidates.py); structures are unique by metric identity. A total time budget stops starting new molecules
(running ones are cut when the pool is terminated). Writes --out parquet (seed, molecule_id, smiles, lp, formula) and
<out>.status.json (n_done, n_skipped, failed, timed_out, seconds).
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

COLUMNS = ['seed', 'molecule_id', 'smiles', 'lp', 'formula']
_W = {}


def torch_decode(probs, formulas, n_return):
    """[(smiles, lp, formula)] for one molecule with the model in _W (loaded once per worker)."""
    from casmi import generator as G
    from casmi.metric import identity
    rows, seen = [], set()
    per = max(1, n_return // max(1, len(formulas)))
    for f in formulas:
        fv = G.parse_formula(f)
        if fv is None:
            continue
        for smi, lp in G.beam_search(_W['model'], _W['vocab'], probs, fv, beam=_W['beam'], n_return=per):
            key = identity(smi) or smi
            if key not in seen:
                seen.add(key)
                rows.append((smi, float(lp), f))
    return rows


def _init_torch(model_dir, beam):
    import torch
    from casmi.generator import load_generator
    torch.set_num_threads(1)
    model, _, vocab = load_generator(model_dir)
    _W.update(model=model, vocab=vocab, beam=beam)


def _work(args):
    key, probs, formulas, n_return = args
    try:
        return key, _W['decode'](probs, formulas, n_return), None
    except Exception as exc:   # noqa: BLE001 - one molecule never sinks the batch
        return key, [], f'{type(exc).__name__}: {exc}'


def decode_requests(requests: pd.DataFrame, probs: dict, decode, n_return=25, workers=4, budget=3600.0,
                    initializer=None, initargs=()):
    """(rows DataFrame COLUMNS, status). `probs` maps (seed, molecule_id) -> (2048,) float32 (seed -1 when absent)."""
    t0 = time.time()
    tasks, skipped = [], 0
    for r in requests.itertuples(index=False):
        seed = getattr(r, 'seed', -1)
        seed = -1 if seed is None or pd.isna(seed) else int(seed)
        key = (seed, r.molecule_id)
        formulas = [t for t in str(r.targets or '').split(';') if t]
        p = probs.get(key)
        if p is None or not formulas:
            skipped += 1
            continue
        tasks.append((key, np.asarray(p, np.float32), formulas, n_return))
    _W['decode'] = decode
    rows, failed, done, timed_out = [], [], 0, False
    if tasks:
        pool = mp.get_context('fork').Pool(max(1, workers), initializer=initializer, initargs=initargs)
        try:
            it = pool.imap_unordered(_work, tasks, chunksize=1)
            while True:
                left = budget - (time.time() - t0)
                if left <= 0:
                    timed_out = True
                    break
                try:
                    key, out, err = it.next(timeout=left)
                except StopIteration:
                    break
                except mp.TimeoutError:
                    timed_out = True
                    break
                if err:
                    failed.append(key[1])
                else:
                    done += 1
                rows += [(key[0], key[1], s, lp, f) for s, lp, f in out]
        finally:
            pool.terminate()
            pool.join()
    status = {'n_requests': int(len(requests)), 'n_tasks': len(tasks), 'n_done': done, 'n_skipped': skipped,
              'failed': failed, 'timed_out': timed_out, 'seconds': time.time() - t0}
    return pd.DataFrame(rows, columns=COLUMNS), status


def load_probs(paths) -> dict:
    out = {}
    for p in paths:
        df = pd.read_parquet(p)
        if 'source' in df.columns:
            from casmi.validation import load_enc_pred
            out.update(load_enc_pred([p]))
        else:
            for m, v in zip(df['molecule_id'], df['probs']):
                out[(-1, m)] = np.asarray(v, np.float32)
    for (s, m), v in list(out.items()):   # requests without a seed column (infer.py) match by molecule_id
        out.setdefault((-1, m), v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='generator dir (generator.pt + generator.json)')
    ap.add_argument('--requests', required=True)
    ap.add_argument('--enc-pred', nargs='+', required=True)
    ap.add_argument('--beam', type=int, default=32)
    ap.add_argument('--n-return', type=int, default=25)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--budget', type=float, default=3600.0, help='total seconds')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    req = pd.read_parquet(a.requests)
    out, status = decode_requests(req, load_probs(a.enc_pred), torch_decode, a.n_return, a.workers, a.budget,
                                  initializer=_init_torch, initargs=(a.model, a.beam))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    status.update(beam=a.beam, n_return=a.n_return, workers=a.workers, budget=a.budget, model=str(a.model))
    Path(str(a.out) + '.status.json').write_text(json.dumps(status, indent=1))
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
