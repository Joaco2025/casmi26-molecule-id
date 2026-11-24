"""Train the formula-conditioned encoder (spectrum + formula -> 2048 Morgan bits) on the spectral library.

  train_fenc.py --library data/artifacts/library --excl data/artifacts/encoder_excl_v31.json \
      --fps data/artifacts/analogs_val --out runs/$ID/fenc --epochs 50 --device cuda [--init ENCODER_DIR]

Same recipe as scripts/train_encoder.py (its sampling, schedule, augmentation and metrics are imported, not copied):
AdamW, warmup + cosine, bf16 autocast on cuda, at most `cap_per_key` spectra per (ik, mode) per epoch, validation =
identities with split == 'val'. Every row is annotated with the subformulas of its own formula
(casmi.fencoder_data.library_formula_tokens, in memory, over a fork pool BEFORE any torch work). With probability
`formula_dropout` a training example gets no formula, so the same weights also run formula-free; validation is
reported both ways (val_* with the true formula, val_*_nf without). `--init` copies the shared backbone of a plain
encoder trained by scripts/train_encoder.py with the same exclusions."""
import json
import math
import multiprocessing as mp
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from casmi.fencoder import MODEL_KEYS, FEncoderConfig, FormulaEncoder, save_fencoder  # noqa: E402
from casmi.fencoder_data import ABS_TOL, PPM, Annotator, library_formula_tokens  # noqa: E402
from train_encoder import (Augment, _git_commit, _metrics, augment_batch, augment_from_args, build_parser,  # noqa: E402
                           is_better, lr_at, sample_epoch)

_POOL = {}


def _annotate_chunk(rows):
    return library_formula_tokens(_POOL['lib'], rows, _POOL.setdefault('ann', Annotator()))


def annotate_rows(lib, rows, workers: int = 8, chunk: int = 20000) -> dict:
    """`library_formula_tokens` of `rows` (same order), computed in chunks over a fork pool."""
    rows = np.asarray(rows, np.int64)
    chunks = [rows[s:s + chunk] for s in range(0, len(rows), chunk)]
    _POOL.clear()
    _POOL['lib'] = lib
    try:
        if workers > 1 and len(chunks) > 1:
            Annotator()(np.array([56.0495]), 'C8H10N4O2', '[M+H]+')   # compile the numba kernel before the fork
            with mp.get_context('fork').Pool(workers) as pool:
                parts = pool.map(_annotate_chunk, chunks, chunksize=1)
        else:
            parts = [_annotate_chunk(c) for c in chunks]
    finally:
        _POOL.clear()
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def drop_formula(t: dict, p: float) -> dict:
    """Copy of the batch where each example loses its formula with probability p (only `has_form` changes)."""
    if p <= 0:
        return t
    out = dict(t)
    out['has_form'] = t['has_form'] & (torch.rand(len(t['prec']), device=t['prec'].device) >= p)
    return out


def init_from(model: FormulaEncoder, encoder_dir) -> list:
    """Load the weights of a plain `casmi.encoder` model into the shared backbone; returns the keys left at init."""
    state = torch.load(Path(encoder_dir) / 'encoder.pt', map_location='cpu', weights_only=True)
    res = model.load_state_dict(state, strict=False)
    if res.unexpected_keys:
        raise ValueError(f'unexpected keys in {encoder_dir}: {res.unexpected_keys[:5]}')
    return list(res.missing_keys)


def fit(lib, rows, fp_by_ik, cfg: FEncoderConfig, epochs=20, batch=512, lr=3e-4, cap_per_key=16, seed=0, device='cuda',
        out=None, log_every=200, max_steps=None, weight_decay=0.01, aug: Augment = None, select_by='val_bce',
        save_last=False, formula_dropout=0.15, ann_workers=8, init=None) -> dict:
    """Train; arguments as scripts/train_encoder.fit plus `formula_dropout`, `ann_workers` and `init`.
    Returns {'history', 'baseline', 'best'}; best model (by `select_by`, with the true formula) in out/best."""
    out = Path(out)
    rows = rows[rows['ik'].isin(fp_by_ik)].reset_index(drop=True)
    t_ann = time.time()
    tok = annotate_rows(lib, rows['row'].to_numpy(np.int64), ann_workers)   # fork pool: before torch touches the device
    t_ann = time.time() - t_ann
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    dev = torch.device(device)
    use_amp = dev.type == 'cuda'
    uniq = pd.Index(rows['ik'].unique())
    ik_idx = uniq.get_indexer(rows['ik']).astype(np.int64)
    packed = np.stack([np.asarray(fp_by_ik[i], np.uint64) for i in uniq])
    fp_mat = np.unpackbits(packed.view(np.uint8), axis=1, bitorder='little')[:, :cfg.n_bits]
    key = pd.factorize(rows['ik'] + '|' + rows['mode'])[0].astype(np.int64)
    is_val = (rows['split'] == 'val').to_numpy()
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    if len(tr) == 0 or len(va) == 0:
        raise ValueError(f'need train and val rows, got {len(tr)} / {len(va)}')
    has = tok['has_form']
    print(f'rows train={len(tr)} val={len(va)} identities={len(uniq)} annotated in {t_ann:.0f}s; with formula '
          f'{has.mean():.4f}; explained intensity (mean, rows with formula) {tok["expl_frac"][has].mean():.4f}; '
          f'explained peaks {tok["expl"].sum() / max(tok["mask"][has].sum(), 1):.4f}', flush=True)

    va = va[sample_epoch(key[va], cap_per_key, np.random.default_rng(seed + 10**6))]
    freq = np.bincount(ik_idx[tr], minlength=len(uniq)).astype(np.float64) @ fp_mat / len(tr)
    baseline = _metrics(np.broadcast_to(freq.astype(np.float32), (len(va), cfg.n_bits)), fp_mat[ik_idx[va]])
    print('baseline (mean bit frequency): ' + json.dumps(baseline), flush=True)
    sizes = [len(sample_epoch(key[tr], cap_per_key, np.random.default_rng(seed + e))) for e in range(epochs)]
    total = sum(math.ceil(s / batch) for s in sizes)
    if max_steps:
        total = min(total, max_steps)

    model = FormulaEncoder(cfg)
    left = init_from(model, init) if init else None
    if init:
        print(f'init from {init}; new parameters: {sorted({k.split(".")[0] for k in left})}', flush=True)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def batch_of(idx):
        t = {k: torch.as_tensor(tok[k][idx]).to(dev) for k in MODEL_KEYS}
        return t, torch.as_tensor(fp_mat[ik_idx[idx]]).to(dev, torch.float32)

    def forward(t):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            return model(**{k: t[k] for k in MODEL_KEYS}).float()

    def evaluate():
        model.eval()
        probs, probs_nf = [], []
        with torch.no_grad():
            for s in range(0, len(va), 1024):
                t, _ = batch_of(va[s:s + 1024])
                probs.append(torch.sigmoid(forward(t)).cpu().numpy())
                probs_nf.append(torch.sigmoid(forward(drop_formula(t, 1.0))).cpu().numpy())
        model.train()
        y = fp_mat[ik_idx[va]]
        m = _metrics(np.concatenate(probs), y)
        m.update({k + '_nf': v for k, v in _metrics(np.concatenate(probs_nf), y).items()})
        m['val_expl_frac'] = float(tok['expl_frac'][va].mean())
        return m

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
            t = drop_formula(augment_batch(t, aug), formula_dropout)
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
                'formula_dropout': formula_dropout, 'annotation': {'ppm': PPM, 'abs_tol': ABS_TOL},
                'init': str(init) if init else None,
                'train': {'batch': batch, 'lr': lr, 'cap_per_key': cap_per_key, 'weight_decay': weight_decay}}
        if is_better(m, best, select_by):
            best = m
            save_fencoder(model, cfg, out / 'best', meta)
        if save_last:
            save_fencoder(model, cfg, out / 'last', meta)
        if max_steps and step >= max_steps:
            break
    res = {'history': history, 'baseline': baseline, 'best': best}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'history.json').write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = build_parser()   # the flags of train_encoder.py, plus:
    ap.add_argument('--formula-dropout', type=float, default=0.15)
    ap.add_argument('--ann-workers', type=int, default=8)
    ap.add_argument('--init', default=None, help='plain encoder dir (encoder.pt) to start the shared backbone from')
    args = ap.parse_args()
    from casmi.encoder_data import encoder_rows
    from casmi.library import SpectralLibrary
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
    cfg = FEncoderConfig(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, d_ff=args.d_ff,
                         dropout=args.dropout)
    aug = augment_from_args(args)
    print('cfg ' + cfg.to_json() + ' aug ' + json.dumps(asdict(aug)) + f' formula_dropout {args.formula_dropout}',
          flush=True)
    res = fit(lib, rows, fp_by_ik, cfg, args.epochs, args.batch, args.lr, args.cap_per_key, args.seed, args.device,
              args.out, args.log_every, args.max_steps, args.weight_decay, aug=aug, select_by=args.select_by,
              save_last=args.save_last, formula_dropout=args.formula_dropout, ann_workers=args.ann_workers,
              init=args.init)
    if args.device == 'cuda':
        print('gpu', torch.cuda.get_device_name(0), flush=True)
    print('baseline ' + json.dumps(res['baseline']))
    print('best ' + json.dumps(res['best']))


if __name__ == '__main__':
    main()
