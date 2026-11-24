"""Train the peak-transformer encoder (spectrum -> 2048 Morgan bits) on the spectral library.

  train_encoder.py --library data/artifacts/library --excl data/artifacts/encoder_excl.json \
      --fps data/artifacts/analogs_val --out runs/$ID/encoder --epochs 20 --batch 512 --device cuda

AdamW, linear warmup (2000 steps) + cosine decay, bf16 autocast on cuda only, at most `cap_per_key` spectra per
(ik, mode) per epoch (re-sampled with rng(seed + epoch)). Validation = identities with split == 'val' (fixed sample,
same cap). The best model by val_bce is saved in out/best. The mean-bit-frequency baseline is reported alongside.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.encoder import EncoderConfig, SpectrumEncoder, save_encoder  # noqa: E402
from casmi.encoder_data import encoder_rows, library_tokens  # noqa: E402

WARMUP = 2000
CHUNK = 100_000


@dataclass
class Augment:
    """Training-only perturbations that mimic the hidden test (measured precursor, other instruments). All off = no-op
    (and no RNG draws, so default runs are bit-identical to the pre-augmentation trainer)."""
    prec_jitter_mda: float = 0.0
    prec_jitter_ppm: float = 0.0
    mz_jitter_ppm: float = 0.0
    mz_jitter_mda: float = 0.0
    peak_dropout: float = 0.0
    intensity_noise: float = 0.0

    def enabled(self) -> bool:
        return any(v > 0 for v in asdict(self).values())


def _sigma(x: torch.Tensor, mda: float, ppm: float) -> torch.Tensor:
    return torch.sqrt((mda * 1e-3) ** 2 + (ppm * 1e-6 * x) ** 2)


def augment_batch(t: dict, aug: Augment) -> dict:
    """Perturbed copy of a token batch (tensors from `library_tokens`); the input is never modified in place."""
    if aug is None or not aug.enabled():
        return t
    out = dict(t)
    mask = t['mask']
    if aug.prec_jitter_mda > 0 or aug.prec_jitter_ppm > 0:
        p = t['prec']
        out['prec'] = p + torch.randn_like(p) * _sigma(p, aug.prec_jitter_mda, aug.prec_jitter_ppm)
    mz, it = out['mz'], out['it']
    if aug.mz_jitter_mda > 0 or aug.mz_jitter_ppm > 0:
        mz = torch.where(mask, mz + torch.randn_like(mz) * _sigma(mz, aug.mz_jitter_mda, aug.mz_jitter_ppm), mz)
    renorm = False
    if aug.peak_dropout > 0:
        keep = mask & (torch.rand(mask.shape, device=mask.device) >= aug.peak_dropout)
        empty = ~keep.any(1) & mask.any(1)
        top = torch.where(mask, it, torch.full_like(it, -1.0)).argmax(1)   # rows left empty keep their base peak
        keep[empty, top[empty]] = True
        mask = keep
        mz, it = torch.where(mask, mz, torch.zeros_like(mz)), torch.where(mask, it, torch.zeros_like(it))
        renorm = True
    if aug.intensity_noise > 0:
        it = torch.where(mask, it * torch.exp(torch.randn_like(it) * aug.intensity_noise), it)
        renorm = True
    if renorm:
        it = it / it.max(1, keepdim=True).values.clamp_min(1e-12)
    out['mz'], out['it'], out['mask'] = mz, it, mask
    return out


def sample_epoch(key: np.ndarray, cap: int, rng) -> np.ndarray:
    """Indices (into `key`) keeping at most `cap` random items per key value, in random order."""
    n = len(key)
    perm = rng.permutation(n)
    order = np.argsort(key[perm], kind='stable')
    sk = key[perm][order]
    first = np.r_[0, np.flatnonzero(sk[1:] != sk[:-1]) + 1]
    start = np.repeat(first, np.diff(np.r_[first, n]))
    keep = (np.arange(n) - start) < cap
    sel = perm[order[keep]]
    return sel[rng.permutation(len(sel))]


def lr_at(step: int, total: int, lr: float, warmup: int = WARMUP) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def _tokens_for(lib, rows: np.ndarray) -> dict:
    parts = [library_tokens(lib, rows[s:s + CHUNK]) for s in range(0, len(rows), CHUNK)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    """Means over spectra: BCE per bit, cosine, Tanimoto of probs >= 0.5 (float64)."""
    p = np.clip(probs.astype(np.float64), 1e-7, 1 - 1e-7)
    y = y.astype(np.float64)
    bce = -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()
    cos = (probs * y).sum(1) / np.maximum(np.linalg.norm(probs, axis=1) * np.linalg.norm(y, axis=1), 1e-12)
    b = probs >= 0.5
    yb = y > 0.5
    inter, union = (b & yb).sum(1), (b | yb).sum(1)
    tani = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return {'val_bce': float(bce), 'val_cos': float(cos.mean()), 'val_tani@0.5': float(tani.mean())}


def _git_commit() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    except OSError:
        return ''


SELECT_METRICS = ('val_bce', 'val_cos', 'val_tani@0.5')


def is_better(m: dict, best, select_by: str = 'val_bce') -> bool:
    """True when epoch metrics `m` beat `best` on `select_by` (val_bce: lower is better; the others: higher)."""
    if best is None:
        return True
    return m[select_by] < best[select_by] if select_by == 'val_bce' else m[select_by] > best[select_by]


def fit(lib, rows, fp_by_ik, cfg, epochs=20, batch=512, lr=3e-4, cap_per_key=16, seed=0, device='cuda', out=None,
        log_every=200, max_steps=None, weight_decay=0.01, aug: Augment = None, select_by='val_bce',
        save_last=False) -> dict:
    """Train; `rows` is the `encoder_rows` frame (row, ik, mode, split); `fp_by_ik` maps ik -> packed (32,) uint64.
    Returns {'history': [per-epoch metrics], 'baseline': {...}, 'best': {...}}; best model (min val_bce) in out/best."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    dev = torch.device(device)
    use_amp = dev.type == 'cuda'
    out = Path(out)
    rows = rows[rows['ik'].isin(fp_by_ik)].reset_index(drop=True)
    uniq = pd.Index(rows['ik'].unique())
    ik_idx = uniq.get_indexer(rows['ik']).astype(np.int64)
    packed = np.stack([np.asarray(fp_by_ik[i], np.uint64) for i in uniq])
    fp_mat = np.unpackbits(packed.view(np.uint8), axis=1, bitorder='little')[:, :cfg.n_bits]   # (n_ik, n_bits) uint8
    key = pd.factorize(rows['ik'] + '|' + rows['mode'])[0].astype(np.int64)
    is_val = (rows['split'] == 'val').to_numpy()
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    if len(tr) == 0 or len(va) == 0:
        raise ValueError(f'need train and val rows, got {len(tr)} / {len(va)}')
    tok = _tokens_for(lib, rows['row'].to_numpy(np.int64))
    print(f'rows train={len(tr)} val={len(va)} identities={len(uniq)}', flush=True)

    va = va[sample_epoch(key[va], cap_per_key, np.random.default_rng(seed + 10**6))]
    # baseline: per-bit mean frequency over the training rows of the first epoch's sampling scheme (all train rows)
    freq = np.bincount(ik_idx[tr], minlength=len(uniq)).astype(np.float64) @ fp_mat / len(tr)
    base_probs = np.broadcast_to(freq.astype(np.float32), (len(va), cfg.n_bits))
    baseline = _metrics(base_probs, fp_mat[ik_idx[va]])
    print('baseline (mean bit frequency): ' + json.dumps(baseline), flush=True)

    sizes = [len(sample_epoch(key[tr], cap_per_key, np.random.default_rng(seed + e))) for e in range(epochs)]
    total = sum(math.ceil(s / batch) for s in sizes)
    if max_steps:
        total = min(total, max_steps)

    model = SpectrumEncoder(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def batch_of(idx):
        t = {k: torch.as_tensor(v[idx]).to(dev) for k, v in tok.items()}
        return t, torch.as_tensor(fp_mat[ik_idx[idx]]).to(dev, torch.float32)

    def forward(t):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            return model(t['mz'], t['it'], t['mask'], t['prec'], t['adduct'], t['mode']).float()

    def evaluate():
        model.eval()
        probs = []
        with torch.no_grad():
            for s in range(0, len(va), 1024):
                t, _ = batch_of(va[s:s + 1024])
                probs.append(torch.sigmoid(forward(t)).cpu().numpy())
        model.train()
        return _metrics(np.concatenate(probs), fp_mat[ik_idx[va]])

    history, best, step, t0 = [], None, 0, time.time()
    model.train()
    for ep in range(epochs):
        order = tr[sample_epoch(key[tr], cap_per_key, np.random.default_rng(seed + ep))]
        run, n_run = 0.0, 0
        for s in range(0, len(order), batch):
            if max_steps and step >= max_steps:
                break
            for g in opt.param_groups:
                g['lr'] = lr_at(step, total, lr)
            t, y = batch_of(order[s:s + batch])
            t = augment_batch(t, aug)
            loss = loss_fn(forward(t), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at step {step} (epoch {ep})')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item() * len(y); n_run += len(y)
            step += 1
            if log_every and step % log_every == 0:
                print(f'ep {ep} step {step}/{total} loss {run / n_run:.5f} lr {lr_at(step, total, lr):.2e} '
                      f'{time.time() - t0:.0f}s', flush=True)
        if n_run == 0:
            break
        m = {'epoch': ep, 'steps': step, 'train_bce': run / n_run, 'seconds': time.time() - t0, **evaluate()}
        if not math.isfinite(m['val_bce']):
            raise FloatingPointError(f'non-finite val_bce in epoch {ep}')
        history.append(m)
        print('epoch ' + json.dumps(m), flush=True)
        meta = {'commit': _git_commit(), 'epoch': ep, 'epochs': epochs, 'metrics': m, 'baseline': baseline,
                'seed': seed, 'aug': asdict(aug or Augment()), 'select_by': select_by,
                'train': {'batch': batch, 'lr': lr, 'cap_per_key': cap_per_key, 'weight_decay': weight_decay}}
        if is_better(m, best, select_by):
            best = m
            save_encoder(model, cfg, out / 'best', meta)
        if save_last:
            save_encoder(model, cfg, out / 'last', meta)
        if max_steps and step >= max_steps:
            break
    res = {'history': history, 'baseline': baseline, 'best': best}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'history.json').write_text(json.dumps(res, indent=1))
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--excl', default='data/artifacts/encoder_excl.json')
    ap.add_argument('--fps', default='data/artifacts/analogs_val', help='dir with fps.npy and fps_ik.parquet')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--cap-per-key', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--log-every', type=int, default=200)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--select-by', choices=SELECT_METRICS, default='val_bce', help='metric that picks out/best')
    ap.add_argument('--save-last', action='store_true', help='also save the final-epoch model in out/last')
    d = EncoderConfig()
    g = ap.add_argument_group('model size (defaults = current EncoderConfig)')
    g.add_argument('--d-model', type=int, default=d.d_model)
    g.add_argument('--n-layers', type=int, default=d.n_layers)
    g.add_argument('--n-heads', type=int, default=d.n_heads)
    g.add_argument('--d-ff', type=int, default=d.d_ff)
    g.add_argument('--dropout', type=float, default=d.dropout)
    a = ap.add_argument_group('training augmentation (all off by default; validation is never augmented)')
    a.add_argument('--prec-jitter-mda', type=float, default=0.0, help='Gaussian sigma (mDa) added to the precursor')
    a.add_argument('--prec-jitter-ppm', type=float, default=0.0, help='Gaussian sigma (ppm) added to the precursor')
    a.add_argument('--mz-jitter-ppm', type=float, default=0.0, help='per-peak Gaussian m/z sigma (ppm)')
    a.add_argument('--mz-jitter-mda', type=float, default=0.0, help='per-peak Gaussian m/z sigma (mDa)')
    a.add_argument('--peak-dropout', type=float, default=0.0, help='drop each peak with this probability (>=1 kept)')
    a.add_argument('--intensity-noise', type=float, default=0.0, help='log-normal sigma on intensities, renormalised')
    return ap


def config_from_args(args) -> EncoderConfig:
    return EncoderConfig(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, d_ff=args.d_ff,
                         dropout=args.dropout)


def augment_from_args(args) -> 'Augment':
    return Augment(prec_jitter_mda=args.prec_jitter_mda, prec_jitter_ppm=args.prec_jitter_ppm,
                   mz_jitter_ppm=args.mz_jitter_ppm, mz_jitter_mda=args.mz_jitter_mda,
                   peak_dropout=args.peak_dropout, intensity_noise=args.intensity_noise)


def main():
    args = build_parser().parse_args()

    from casmi.library import SpectralLibrary
    if args.device == 'cuda':
        print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), flush=True)
        print('gpu', torch.cuda.get_device_name(0), flush=True)
    lib = SpectralLibrary.load(args.library, mmap=True)
    excl = set(json.loads(Path(args.excl).read_text())['ik'])
    rows = encoder_rows(lib, excl)
    fp_iks = pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].to_numpy()
    fps = np.load(Path(args.fps) / 'fps.npy', mmap_mode='r')
    pos = pd.Series(np.arange(len(fp_iks)), index=fp_iks)
    pos = pos[~pos.index.duplicated()]
    need = pd.Index(rows['ik'].unique()).intersection(pos.index)
    sel = pos.loc[need].to_numpy()
    order = np.argsort(sel)
    fp_by_ik = dict(zip(need[order], np.asarray(fps[sel[order]])))
    print(f'library rows={len(lib.meta)} eligible={len(rows)} identities with fp={len(fp_by_ik)} excluded={len(excl)}',
          flush=True)
    cfg, aug = config_from_args(args), augment_from_args(args)
    print('cfg ' + cfg.to_json() + ' aug ' + json.dumps(asdict(aug)), flush=True)
    res = fit(lib, rows, fp_by_ik, cfg, args.epochs, args.batch, args.lr, args.cap_per_key, args.seed,
              args.device, args.out, args.log_every, args.max_steps, args.weight_decay, aug=aug,
              select_by=args.select_by, save_last=args.save_last)
    print('baseline ' + json.dumps(res['baseline']))
    print('best ' + json.dumps(res['best']))


if __name__ == '__main__':
    main()
