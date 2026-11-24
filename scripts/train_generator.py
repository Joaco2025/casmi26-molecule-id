"""Train the de novo generator (casmi/generator.py) on 1 GPU from scripts/build_generator_data.py output.

All arrays live on the GPU; each batch unpacks the true Morgan bits and turns them into encoder-like probabilities
with the calibrated NoiseModel (calib.npz). COCONUT/train structures (natural products, the test's domain) are
oversampled by --np-weight. Evaluates every --eval-every steps (teacher-forced loss on clean and noisy validation
inputs, and top-1 exact match of a small formula-constrained beam on noisy NP validation molecules); keeps best/
(lowest noisy validation loss) and last/, writes history.json. Stops at --max-steps or after --hours.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi import generator as G  # noqa: E402


def lr_at(step, base, warmup, total):
    if step < warmup:
        return base * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))


def batch_tensors(D, idx, noise, gen):
    tok = D['tokens'][idx].long()
    L = int((tok != G.PAD).sum(1).max())
    tok = tok[:, :L]
    bits = G.unpack_bits_torch(D['fps'][idx])
    probs = noise.sample(bits, gen) if noise is not None else bits
    return probs, D['formula'][idx], tok


@torch.no_grad()
def evaluate(model, D, val_idx, noise, vocab, n_beam_mols, gen, amp):
    model.eval()
    out = {}
    for name, nz in (('clean', None), ('noisy', noise)):
        tot, cnt = 0.0, 0
        for s in range(0, len(val_idx), 1024):
            idx = val_idx[s:s + 1024]
            probs, form, tok = batch_tensors(D, idx, nz, gen)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                logits = model(probs, form, tok[:, :-1])
            n = int((tok[:, 1:] != G.PAD).sum())
            tot += float(G.lm_loss(logits, tok[:, 1:])) * n
            cnt += n
        out[f'val_loss_{name}'] = tot / max(1, cnt)
    np_val = val_idx[D['is_np'][val_idx]][:n_beam_mols]
    hits = 0
    for i in np_val.tolist():
        probs, form, tok = batch_tensors(D, torch.tensor([i], device=D['tokens'].device), noise, gen)
        res = G.beam_search(model, vocab, probs[0].float().cpu().numpy(), form[0].cpu().numpy(), beam=4, n_return=1)
        hits += bool(res) and res[0][0] == vocab.decode(tok[0, 1:].tolist())
    out['val_top1_noisy_np'] = hits / max(1, len(np_val))
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--d-model', type=int, default=512)
    ap.add_argument('--n-layers', type=int, default=8)
    ap.add_argument('--n-heads', type=int, default=8)
    ap.add_argument('--d-ff', type=int, default=2048)
    ap.add_argument('--n-mem', type=int, default=16)
    ap.add_argument('--fp-hidden', type=int, default=1024)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--warmup', type=int, default=4000)
    ap.add_argument('--max-steps', type=int, default=400_000)
    ap.add_argument('--hours', type=float, default=22.0)
    ap.add_argument('--np-weight', type=float, default=3.0)
    ap.add_argument('--p-clean', type=float, default=0.1)
    ap.add_argument('--label-smoothing', type=float, default=0.0)
    ap.add_argument('--eval-every', type=int, default=5000)
    ap.add_argument('--n-val', type=int, default=8192)
    ap.add_argument('--n-beam-mols', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--no-amp', action='store_true')
    a = ap.parse_args()
    t_start = time.time()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    amp = dev.type == 'cuda' and not a.no_amp
    data = Path(a.data)
    vocab = G.Vocab.from_json((data / 'vocab.json').read_text())
    tokens = np.load(data / 'tokens.npy')
    max_len = tokens.shape[1]
    D = {'tokens': torch.from_numpy(tokens).to(dev),
         'fps': torch.from_numpy(np.load(data / 'fps.npy')).to(dev),
         'formula': torch.from_numpy(np.load(data / 'formula.npy').astype(np.int64)).to(dev),
         'is_np': torch.from_numpy(np.load(data / 'is_np.npy')).to(dev)}
    split = torch.from_numpy(np.load(data / 'split.npy')).to(dev)
    cal = np.load(data / 'calib.npz')
    noise = G.NoiseModel(cal['q_on'], cal['q_off'], p_clean=a.p_clean)
    tr_np = torch.nonzero((split == 0) & D['is_np']).squeeze(1)
    tr_pub = torch.nonzero((split == 0) & ~D['is_np']).squeeze(1)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    val_all = torch.nonzero(split == 1).squeeze(1)
    val_idx = val_all[torch.randperm(len(val_all), generator=g, device=dev)[:a.n_val]]
    frac_np = a.np_weight * len(tr_np) / (a.np_weight * len(tr_np) + len(tr_pub))
    if len(tr_pub) == 0 or len(tr_np) == 0:      # degenerate data (smoke runs): one pool only
        tr_np = tr_pub = tr_np if len(tr_np) else tr_pub
    cfg = G.GeneratorConfig(vocab_size=len(vocab.tokens), d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
                            d_ff=a.d_ff, n_mem=a.n_mem, dropout=a.dropout, fp_hidden=a.fp_hidden, max_len=max_len)
    model = G.FPDecoder(cfg).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'train np={len(tr_np)} pub={len(tr_pub)} val={len(val_all)} frac_np={frac_np:.3f} params={n_par / 1e6:.1f}M '
          f'max_len={max_len} vocab={len(vocab.tokens)} amp={amp}', flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and 'emb' not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and 'emb' not in n)]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': a.weight_decay},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=a.lr, betas=(0.9, 0.98))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hist, best, run_loss, t0 = [], float('inf'), 0.0, time.time()
    n_np_b = int(round(a.batch * frac_np))
    meta = {k: v for k, v in vars(a).items()}
    total = a.max_steps          # re-estimated from the measured speed so the cosine ends inside --hours
    for step in range(a.max_steps):
        if step == 1000 and a.max_steps > 2000:
            rate = 1000 / max(1e-6, time.time() - t0)
            left = a.hours * 3600 - (time.time() - t_start) - 0.04 * a.hours * 3600   # margin for evaluations
            total = int(min(a.max_steps, 1000 + rate * max(0.0, left)))
            print(f'speed {rate:.2f} steps/s -> schedule over {total} steps', flush=True)
        if step >= total:
            break
        for pg in opt.param_groups:
            pg['lr'] = lr_at(step, a.lr, a.warmup, total)
        i_np = tr_np[torch.randint(len(tr_np), (n_np_b,), generator=g, device=dev)]
        i_pub = tr_pub[torch.randint(len(tr_pub), (a.batch - n_np_b,), generator=g, device=dev)]
        probs, form, tok = batch_tensors(D, torch.cat([i_np, i_pub]), noise, g)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            logits = model(probs, form, tok[:, :-1])
        loss = G.lm_loss(logits, tok[:, 1:], a.label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_loss += float(loss) if step % 50 == 0 else 0.0
        over = (time.time() - t_start) / 3600 > a.hours
        if (step + 1) % a.eval_every == 0 or step + 1 == total or over:
            ev = evaluate(model, D, val_idx, noise, vocab, a.n_beam_mols, g, amp)
            rec = {'step': step + 1, 'train_loss': run_loss / max(1, a.eval_every // 50), 'lr': opt.param_groups[0]['lr'],
                   'min': round((time.time() - t0) / 60, 1), **ev}
            run_loss = 0.0
            hist.append(rec)
            print(json.dumps(rec), flush=True)
            G.save_generator(model, cfg, vocab, out / 'last', {**meta, **rec})
            if ev['val_loss_noisy'] < best:
                best = ev['val_loss_noisy']
                G.save_generator(model, cfg, vocab, out / 'best', {**meta, **rec})
            (out / 'history.json').write_text(json.dumps(hist, indent=1))
        if over:
            print(f'time budget reached at step {step + 1}', flush=True)
            break
    print(f'done; best val_loss_noisy {best:.4f}', flush=True)


if __name__ == '__main__':
    main()
