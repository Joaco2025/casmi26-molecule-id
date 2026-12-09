"""Fine-tune the pre-trained DreaMS backbone (ssl_model.ckpt, Zenodo 10997887; SOURCES.md) to predict Morgan
fingerprint bits from a spectrum, on this project's library: a second spectrum -> structure judge, built on
self-supervised pre-training over millions of unannotated spectra instead of our from-scratch encoder.

Same data discipline as scripts/train_encoder.py: identities in the --excl lists never enter training (holdout truths
and their neighbours), ~5 % of identities are the validation split (casmi.encoder_data.split_of), at most
--cap-per-key spectra per identity per epoch. Input = scripts/dreams_embed.dreams_tensor (the DreaMS preprocessing).
Head: precursor-token embedding -> MLP -> 2048 logits; loss = BCE + (1 - cosine).

Runs in $CASMI_ROOT/dreams-venv (PYTHONPATH=<DreaMS-main>:<pydeps>), jobs/casmi_dreams_fp_train.slurm.
Output: <out>/best.pt (state dict), <out>/config.json, <out>/history.json. Refuses to overwrite."""
import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'scripts/{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


N_BITS = 2048


def unpack_fp(fp: np.ndarray) -> np.ndarray:
    """(n, 32) uint64 packed Morgan -> (n, 2048) float32 bits (the packing of casmi.fingerprints.morgan_packed)."""
    return np.unpackbits(np.ascontiguousarray(fp).view(np.uint8), axis=1, bitorder='little').astype(np.float32)


def lr_scale(step: int, total: int, warmup: int) -> float:
    """Linear warm-up, then cosine decay to 5 % of the peak."""
    if step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t))


def build_model(backbone_ckpt: str, device: str, d_hidden: int, dropout: float):
    import torch
    from torch import nn
    _load_orig = torch.load

    def load_trusted(*a, **kw):     # Zenodo checkpoint registered (sha256) in SOURCES.md
        kw['weights_only'] = False
        return _load_orig(*a, **kw)

    torch.load = load_trusted
    try:
        from dreams.models.dreams.dreams import DreaMS
        backbone = DreaMS.load_from_checkpoint(backbone_ckpt, map_location=torch.device(device))
    finally:
        torch.load = _load_orig
    for name in ('ff_out', 'mz_masking_loss', 'ro_out'):
        if hasattr(backbone, name):
            delattr(backbone, name)

    class FpModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.head = nn.Sequential(nn.Linear(backbone.d_model, d_hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(d_hidden, N_BITS))

        def forward(self, spec):
            return self.head(self.backbone(spec, None)[:, 0, :])

    return FpModel().to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--excl', nargs='+', default=['data/artifacts/encoder_excl.json', 'data/artifacts/encoder_excl_v31.json'])
    ap.add_argument('--fps', default='data/artifacts/analogs_val')
    ap.add_argument('--backbone', default='data/external/dreams/ssl_model.ckpt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr-backbone', type=float, default=3e-5)
    ap.add_argument('--lr-head', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--cap-per-key', type=int, default=8)
    ap.add_argument('--d-hidden', type=int, default=2048)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--peak-dropout', type=float, default=0.1)
    ap.add_argument('--val-max', type=int, default=30000)
    ap.add_argument('--val-every', type=int, default=5000)
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    out = Path(args.out)
    if (out / 'best.pt').exists():
        sys.exit(f'{out}/best.pt exists; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    import torch
    import torch.nn.functional as F
    from casmi.analogs import library_precursors
    from casmi.encoder_data import encoder_rows
    from casmi.library import SpectralLibrary
    te, de = _load('train_encoder'), _load('dreams_embed')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    lib = SpectralLibrary.load(args.library, mmap=True)
    excl = set()
    for p in args.excl:
        excl |= set(json.loads(Path(p).read_text())['ik'])
    rows = encoder_rows(lib, excl)
    fp_iks = pd.read_parquet(Path(args.fps) / 'fps_ik.parquet')['ik'].to_numpy()
    fps = np.load(Path(args.fps) / 'fps.npy', mmap_mode='r')
    pos = pd.Series(np.arange(len(fp_iks)), index=fp_iks)
    pos = pos[~pos.index.duplicated()]
    rows = rows[rows['ik'].isin(pos.index)].reset_index(drop=True)
    rows['fp'] = pos.loc[rows['ik']].to_numpy()
    prec = library_precursors(lib)
    tr = rows[rows['split'] == 'train'].reset_index(drop=True)
    va = rows[rows['split'] == 'val'].reset_index(drop=True)
    va = va.iloc[rng.permutation(len(va))[:args.val_max]].sort_values('row').reset_index(drop=True)
    key = pd.factorize(tr['ik'])[0]
    steps_per_epoch = len(te.sample_epoch(key, args.cap_per_key, np.random.default_rng(0))) // args.batch
    total = args.max_steps or steps_per_epoch * args.epochs
    print(f'eligible rows {len(rows)} (excluded identities {len(excl)}); train {len(tr)} rows / {tr["ik"].nunique()} '
          f'identities; val {len(va)}; steps/epoch {steps_per_epoch}, total {total}', flush=True)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=1))
    model = build_model(args.backbone, args.device, args.d_hidden, args.dropout)
    opt = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': args.lr_backbone},
                             {'params': model.head.parameters(), 'lr': args.lr_head}], weight_decay=args.weight_decay)
    base_lr = [g['lr'] for g in opt.param_groups]

    def batch_of(df, augment):
        r = df['row'].to_numpy()
        order = np.argsort(r)                              # sorted reads from the memory-mapped library
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        rs = r[order]
        mz, it, npk = np.asarray(lib.mz[rs]), np.asarray(lib.it[rs]).copy(), np.asarray(lib.npk[rs])
        if augment and args.peak_dropout > 0:
            drop = rng.random(it.shape) < args.peak_dropout
            keep_one = it.argmax(1)
            drop[np.arange(len(it)), keep_one] = False
            it[drop] = 0.0
        x = de.dreams_tensor(mz, it, npk, prec[rs])[inv]
        y = unpack_fp(np.asarray(fps[np.sort(df['fp'].to_numpy())]))[np.argsort(np.argsort(df['fp'].to_numpy()))]
        return torch.from_numpy(x), torch.from_numpy(y)

    def validate():
        model.eval()
        ps, ys = [], []
        with torch.inference_mode():
            for a in range(0, len(va), 512):
                x, y = batch_of(va.iloc[a:a + 512], False)
                ps.append(torch.sigmoid(model(x.to(args.device))).float().cpu().numpy())
                ys.append(y.numpy())
        model.train()
        return te._metrics(np.concatenate(ps), np.concatenate(ys))

    hist, best, step, t0 = [], None, 0, time.time()
    model.train()
    done = False
    while not done:
        sel = te.sample_epoch(key, args.cap_per_key, rng)
        for a in range(0, len(sel) - args.batch + 1, args.batch):
            x, y = batch_of(tr.iloc[sel[a:a + args.batch]], True)
            x, y = x.to(args.device), y.to(args.device)
            s = lr_scale(step, total, args.warmup)
            for g, b in zip(opt.param_groups, base_lr):
                g['lr'] = b * s
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + \
                (1 - F.cosine_similarity(torch.sigmoid(logits), y, dim=1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 200 == 0:
                print(f'step {step}/{total} loss {loss.item():.4f} lr x{s:.3f} {step * args.batch / (time.time() - t0):.0f} spectra/s',
                      flush=True)
            if step % args.val_every == 0 or step == total:
                m = dict(validate(), step=step)
                hist.append(m)
                (out / 'history.json').write_text(json.dumps(hist, indent=1))
                print('val ' + json.dumps(m), flush=True)
                if best is None or m['val_cos'] > best['val_cos']:
                    best = m
                    torch.save(model.state_dict(), out / 'best.tmp')
                    (out / 'best.tmp').replace(out / 'best.pt')
            if step >= total:
                done = True
                break
    print('best ' + json.dumps(best), flush=True)


if __name__ == '__main__':
    main()
