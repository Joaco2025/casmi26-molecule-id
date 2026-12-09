"""Hard-negative lists of the isomer judge: score the tiered lists of build_judge_data.py --hard-tani with a trained
judge and keep, per list, the truth, the Tanimoto tier, the pool decoys the judge scores highest (above the truth or
nearest below it) and a few random pool decoys (casmi.judge_data.mine_select).

  mine_judge_lists.py --data runs/X/judge_data --judge runs/2248089/judge/best --out runs/$ID/judge_hard \
      --n-mine 8 --n-out 25 --device cuda

Scores = mean over the identity's spectra, no augmentation (as train_judge.py validation). Writes ONE shard
out/shard_00000.npz in the format train_judge.py reads (plus tier (n, C) int8 with casmi.judge_data TIER_* codes) and
out/mine.json: composition per tier and the judge's MRR / top-1 on the full tiered lists and on the kept lists (val
identities = the encoder split, as train_judge.py)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.encoder_data import library_tokens  # noqa: E402
from casmi.judge import load_judge, score_lists  # noqa: E402
from casmi.judge_data import (TIER_MINED, TIER_PAD, TIER_RANDOM, TIER_TANI, UNEXPLAINED, list_metrics,  # noqa: E402
                              mine_select)
from casmi.library import SpectralLibrary  # noqa: E402
from train_judge import mean_over_spectra, unpack_fp  # noqa: E402

KEYS = ('ik', 'is_val', 'rows', 'n_spec', 'n_cand', 'n_same', 'fp', 'ann', 'tier', 'same')


def load_tiered(data_dir) -> dict:
    parts = [np.load(f) for f in sorted(Path(data_dir).glob('shard_*.npz'))]
    if not parts:
        raise FileNotFoundError(f'no shards in {data_dir}')
    if 'tier' not in parts[0]:
        raise SystemExit(f'{data_dir}: no tier array (build it with build_judge_data.py --hard-tani)')
    return {k: np.concatenate([p[k] for p in parts]) for k in KEYS}


def score_all(d, lib, model, cfg, dev, batch) -> np.ndarray:
    """(n, C) mean judge score over the spectra of each identity; -inf on padding."""
    n, n_s, c = len(d['rows']), d['rows'].shape[1], d['fp'].shape[1]
    sc = np.zeros((n, n_s, c), np.float32)
    use_amp = dev.type == 'cuda'
    t0 = time.time()
    with torch.no_grad():
        for s in range(n_s):
            has = np.flatnonzero(d['n_spec'] > s)
            for b in range(0, len(has), batch):
                j = has[b:b + batch]
                tok = {k: torch.as_tensor(v).to(dev) for k, v in library_tokens(lib, d['rows'][j, s]).items()}
                fp = torch.as_tensor(unpack_fp(d['fp'][j], cfg.n_bits)).to(dev)
                ann = torch.as_tensor(d['ann'][j, s]).to(dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                    sc[j, s] = score_lists(model, tok, fp, ann).float().cpu().numpy()
            print(f'spectrum {s}: {len(has)} lists scored, {time.time() - t0:.0f}s', flush=True)
    mean = mean_over_spectra(sc, d['n_spec'])
    return np.where(d['tier'] != TIER_PAD, mean, -np.inf)


def metrics(scores, valid, sel) -> dict:
    return list_metrics(scores[sel], valid[sel]) if sel.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--judge', required=True)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-mine', type=int, default=8)
    ap.add_argument('--n-out', type=int, default=25, help='list size of the kept lists, truth included')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = load_tiered(a.data)
    lib = SpectralLibrary.load(a.library)
    dev = torch.device(a.device)
    model, cfg = load_judge(a.judge, device=dev)
    n, c_in = d['fp'].shape[:2]
    print(f'lists {n} (val {int(d["is_val"].sum())}) list size {c_in} loaded {time.time() - t0:.0f}s', flush=True)
    scores = score_all(d, lib, model, cfg, dev, a.batch)
    rng = np.random.default_rng(a.seed)
    c = a.n_out
    o = {'ik': d['ik'], 'is_val': d['is_val'], 'rows': d['rows'], 'n_spec': d['n_spec'],
         'n_cand': np.zeros(n, np.int16), 'n_same': np.zeros(n, np.int16), 'fp': np.zeros((n, c, 32), np.uint64),
         'ann': np.full((n, d['ann'].shape[1], c, d['ann'].shape[3]), UNEXPLAINED, np.uint8),
         'tier': np.full((n, c), TIER_PAD, np.int8)}
    kept_scores = np.full((n, c), -np.inf)
    for i in range(n):
        cols, tier = mine_select(scores[i], d['tier'][i], a.n_mine, c, rng)
        k = len(cols)
        o['n_cand'][i], o['tier'][i, :k] = k, tier
        o['n_same'][i] = int(d['same'][i, cols[1:]].sum())
        o['fp'][i, :k] = d['fp'][i, cols]
        o['ann'][i, :, :k] = d['ann'][i][:, cols]
        kept_scores[i, :k] = scores[i, cols]
    np.savez(out / 'shard_00000.npz', **o)
    valid_in, valid_out = d['tier'] != TIER_PAD, o['tier'] != TIER_PAD
    truth = scores[:, :1]
    above = lambda t, src, sc: float(((src == t) & (sc >= truth)).sum() / max(1, (src == t).sum()))  # noqa: E731
    va, tr = d['is_val'], ~d['is_val']
    rep = {'args': vars(a), 'lists': int(n), 'val_lists': int(va.sum()), 'list_size_in': int(c_in),
           'composition_out': {name: float((o['tier'] == t).sum(1).mean()) for name, t in
                               (('tani', TIER_TANI), ('mined', TIER_MINED), ('random', TIER_RANDOM))},
           'n_cand_out_mean': float(o['n_cand'].mean()), 'n_same_out_mean': float(o['n_same'].mean()),
           'same_share_out': float(o['n_same'].sum() / max(1, (o['n_cand'] - 1).sum())),
           'share_decoys_scored_at_or_above_truth': {
               'tani': above(TIER_TANI, o['tier'], kept_scores), 'mined': above(TIER_MINED, o['tier'], kept_scores),
               'random': above(TIER_RANDOM, o['tier'], kept_scores)},
           'judge_on_lists': {'tiered_in_val': metrics(scores, valid_in, va), 'kept_val': metrics(kept_scores, valid_out, va),
                              'kept_train': metrics(kept_scores, valid_out, tr)},
           'seconds': time.time() - t0}
    print(json.dumps(rep, indent=1), flush=True)
    (out / 'mine.json').write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
