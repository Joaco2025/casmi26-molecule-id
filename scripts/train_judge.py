"""Train the isomer judge (casmi/judge.py) on the lists of scripts/build_judge_data.py.

  train_judge.py --data runs/X/judge_data --library data/artifacts/library --out runs/$ID/judge --device cuda \
      [--init-encoder data/artifacts/encoder_augreg_v31_s1] [--d-model 512 --n-layers 6 --d-ff 2048]
      [--init-judge runs/2248089/judge/best]   (fine-tuning a trained judge, e.g. on hard-negative lists)

Each step takes `--batch` identities, one random spectrum of each, and scores its whole list (truth = candidate 0)
with a softmax cross-entropy. Validation = identities with is_val (the encoder's split): scores are averaged over the
identity's spectra, as inference does; reported next to the untrained annotation baseline on the same lists.
AdamW, warmup + cosine, bf16 autocast on cuda, spectrum augmentation as in train_encoder.py. Best model by val_mrr in
out/best, last epoch in out/last."""
import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.encoder_data import library_tokens  # noqa: E402
from casmi.judge import (IsomerJudge, JudgeConfig, init_from_encoder, init_from_judge, list_loss,  # noqa: E402
                         save_judge, score_lists)
from casmi.judge_data import annotation_baseline, list_metrics  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from train_encoder import Augment, _git_commit, augment_batch, lr_at  # noqa: E402

KEYS = ('is_val', 'rows', 'n_spec', 'n_cand', 'n_same', 'fp', 'ann')


def load_shards(data_dir, limit: int = 0) -> dict:
    files = sorted(Path(data_dir).glob('shard_*.npz'))
    if limit:
        files = files[:limit]
    parts = [np.load(f) for f in files]
    if not parts:
        raise FileNotFoundError(f'no shards in {data_dir}')
    return {k: np.concatenate([p[k] for p in parts]) for k in KEYS}


def unpack_fp(fp: np.ndarray, n_bits: int) -> np.ndarray:
    """(..., 32) uint64 -> (..., n_bits) uint8."""
    return np.unpackbits(np.ascontiguousarray(fp).view(np.uint8), axis=-1, bitorder='little')[..., :n_bits]


def mean_over_spectra(scores: np.ndarray, n_spec: np.ndarray) -> np.ndarray:
    """(n, S, C) per-spectrum scores -> (n, C) mean over the first n_spec spectra of each identity."""
    m = np.arange(scores.shape[1])[None, :] < n_spec[:, None]
    return (np.where(m[:, :, None], scores, 0.0).sum(1) / np.maximum(n_spec, 1)[:, None]).astype(np.float64)


def fit(d: dict, lib, cfg: JudgeConfig, out, epochs=15, batch=48, lr=2e-4, weight_decay=0.05, seed=0, device='cuda',
        aug: Augment = None, init_encoder=None, init_judge=None, max_steps=None, log_every=200, warmup=1000) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)
    use_amp = dev.type == 'cuda'
    out = Path(out)
    tr, va = np.flatnonzero(~d['is_val']), np.flatnonzero(d['is_val'])
    if len(tr) == 0 or len(va) == 0:
        raise ValueError(f'need train and val lists, got {len(tr)} / {len(va)}')
    n_cand_max = d['fp'].shape[1]
    model = IsomerJudge(cfg)
    copied = init_from_encoder(model, init_encoder) if init_encoder else 0
    if init_judge:   # fine-tuning: every tensor of a trained judge
        copied = init_from_judge(model, init_judge)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total = epochs * math.ceil(len(tr) / batch)
    if max_steps:
        total = min(total, max_steps)
    print(f'lists train={len(tr)} val={len(va)} list size={n_cand_max} mean cands={d["n_cand"].mean():.1f} '
          f'same-formula decoys={d["n_same"].mean():.1f} steps={total} encoder tensors copied={copied}', flush=True)

    def tensors(idx, spec):
        tok = library_tokens(lib, d['rows'][idx, spec])
        t = {k: torch.as_tensor(v).to(dev) for k, v in tok.items()}
        fp = torch.as_tensor(unpack_fp(d['fp'][idx], cfg.n_bits)).to(dev)
        ann = torch.as_tensor(d['ann'][idx, spec]).to(dev)
        valid = torch.as_tensor(np.arange(n_cand_max)[None, :] < d['n_cand'][idx][:, None]).to(dev)
        return t, fp, ann, valid

    def forward(t, fp, ann):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            return score_lists(model, t, fp, ann).float()

    valid_va = np.arange(n_cand_max)[None, :] < d['n_cand'][va][:, None]

    def evaluate():
        model.eval()
        n_s = d['rows'].shape[1]
        scores = np.zeros((len(va), n_s, n_cand_max), np.float32)
        with torch.no_grad():
            for s in range(n_s):
                has = np.flatnonzero(d['n_spec'][va] > s)
                for b in range(0, len(has), 4 * batch):
                    j = has[b:b + 4 * batch]
                    t, fp, ann, _ = tensors(va[j], np.full(len(j), s))
                    scores[j, s] = forward(t, fp, ann).cpu().numpy()
        model.train()
        mean = mean_over_spectra(scores, d['n_spec'][va])
        m = list_metrics(mean, valid_va)
        s0 = np.where(valid_va, scores[:, 0], -np.inf)
        ce = float(np.mean(np.log(np.exp(s0 - s0.max(1, keepdims=True)).sum(1)) - (s0[:, 0] - s0.max(1))))
        return {'val_mrr': m['mrr'], 'val_top1': m['top1'], 'val_ce': ce}

    def baseline():
        n_s = d['rows'].shape[1]
        sc = np.zeros((len(va), n_s, n_cand_max))
        for s in range(n_s):
            has = np.flatnonzero(d['n_spec'][va] > s)
            tok = library_tokens(lib, d['rows'][va[has], s])
            sc[has, s] = annotation_baseline(d['ann'][va[has], s], tok['it'][:, None, :], tok['mask'][:, None, :])
        m = list_metrics(mean_over_spectra(sc, d['n_spec'][va]), valid_va)
        return {'base_mrr': m['mrr'], 'base_top1': m['top1'],
                'random_mrr': float(np.mean([np.mean(1.0 / np.arange(1, c + 1)) for c in d['n_cand'][va]]))}

    base = baseline()
    print('baseline (untrained fragment score): ' + json.dumps(base), flush=True)
    history, best, step, t0 = [], None, 0, time.time()
    model.train()
    for ep in range(epochs):
        rng = np.random.default_rng(seed + ep)
        order = tr[rng.permutation(len(tr))]
        run, n_run = 0.0, 0
        for s in range(0, len(order), batch):
            if max_steps and step >= max_steps:
                break
            for g in opt.param_groups:
                g['lr'] = lr_at(step, total, lr, warmup)
            idx = order[s:s + batch]
            spec = (rng.random(len(idx)) * d['n_spec'][idx]).astype(np.int64)
            t, fp, ann, valid = tensors(idx, spec)
            loss = list_loss(forward(augment_batch(t, aug), fp, ann), valid)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at step {step} (epoch {ep})')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item() * len(idx); n_run += len(idx)
            step += 1
            if log_every and step % log_every == 0:
                print(f'ep {ep} step {step}/{total} loss {run / n_run:.4f} lr {lr_at(step, total, lr, warmup):.2e} '
                      f'{time.time() - t0:.0f}s', flush=True)
        if n_run == 0:
            break
        m = {'epoch': ep, 'steps': step, 'train_ce': run / n_run, 'seconds': time.time() - t0, **evaluate()}
        history.append(m)
        print('epoch ' + json.dumps(m), flush=True)
        meta = {'commit': _git_commit(), 'epoch': ep, 'epochs': epochs, 'metrics': m, 'baseline': base, 'seed': seed,
                'aug': asdict(aug or Augment()), 'init_encoder': str(init_encoder) if init_encoder else None,
                'init_judge': str(init_judge) if init_judge else None,
                'train': {'batch': batch, 'lr': lr, 'weight_decay': weight_decay, 'lists': int(len(tr))}}
        if best is None or m['val_mrr'] > best['val_mrr']:
            best = m
            save_judge(model, cfg, out / 'best', meta)
        save_judge(model, cfg, out / 'last', meta)
        if max_steps and step >= max_steps:
            break
    res = {'history': history, 'baseline': base, 'best': best}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'history.json').write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--weight-decay', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--limit-shards', type=int, default=0)
    ap.add_argument('--init-encoder', default=None)
    ap.add_argument('--init-judge', default=None, help='dir of a trained judge to fine-tune (takes its architecture)')
    ap.add_argument('--d-model', type=int, default=256)
    ap.add_argument('--n-layers', type=int, default=4)
    ap.add_argument('--n-heads', type=int, default=8)
    ap.add_argument('--d-ff', type=int, default=1024)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--cand-hidden', type=int, default=512)
    ap.add_argument('--prec-jitter-mda', type=float, default=5.0)
    ap.add_argument('--mz-jitter-ppm', type=float, default=5.0)
    ap.add_argument('--peak-dropout', type=float, default=0.1)
    ap.add_argument('--intensity-noise', type=float, default=0.1)
    args = ap.parse_args()
    if Path(args.out).exists() and any(Path(args.out).iterdir()):
        raise SystemExit(f'{args.out} is not empty; refusing to overwrite')
    cfg = JudgeConfig(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, d_ff=args.d_ff,
                      dropout=args.dropout, cand_hidden=args.cand_hidden)
    if args.init_judge:   # fine-tuning: the architecture of that judge (model flags ignored), dropout from --dropout
        cfg = JudgeConfig.from_json(json.loads((Path(args.init_judge) / 'judge.json').read_text())['cfg'])
        cfg.dropout = args.dropout
    aug = Augment(prec_jitter_mda=args.prec_jitter_mda, mz_jitter_ppm=args.mz_jitter_ppm,
                  peak_dropout=args.peak_dropout, intensity_noise=args.intensity_noise)
    t0 = time.time()
    d = load_shards(args.data, args.limit_shards)
    lib = SpectralLibrary.load(args.library)
    print(f'cfg {cfg.to_json()} aug {json.dumps(asdict(aug))} lists {len(d["rows"])} loaded in {time.time() - t0:.0f}s',
          flush=True)
    fit(d, lib, cfg, args.out, epochs=args.epochs, batch=args.batch, lr=args.lr, weight_decay=args.weight_decay,
        seed=args.seed, device=args.device, aug=aug, init_encoder=args.init_encoder, init_judge=args.init_judge,
        max_steps=args.max_steps,
        warmup=args.warmup)


if __name__ == '__main__':
    main()
