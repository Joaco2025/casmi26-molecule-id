"""DreaMS embeddings (pluskal-lab/DreaMS, embedding_model.ckpt of Zenodo 10997887; data/external/SOURCES.md) of
library rows or of holdout / test query spectra, for use as a spectral similarity (analog retrieval).

Runs in $CASMI_ROOT/dreams-venv with PYTHONPATH=<DreaMS-main>:<pydeps> (jobs/casmi_dreams_env.slurm). The DreaMS input
is the one of its SpectrumPreprocessor: the N_PEAKS most intense peaks in ascending m/z, intensities relative to the
base peak, zero padding, and the precursor prepended as a peak of intensity 1.1. Peaks are the project's cleaned
peaks (casmi.spectra.clean_peaks, the same the library stores), so library rows and queries are treated alike.

  dreams_embed.py --library data/artifacts/library [--rows A B] --out runs/X/lib_A_B.npy
  dreams_embed.py --queries data/artifacts/holdout_v31_s0/queries.parquet --out runs/X/q_v31_s0.npy
      (writes <out> float16 (n, 1024), L2-normalised, and for --queries <out>.ids.parquet with spectrum_id, molecule_id)

Refuses to overwrite."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

N_PEAKS, PREC_INTENSITY = 100, 1.1


def dreams_tensor(mz: np.ndarray, it: np.ndarray, npk: np.ndarray, prec: np.ndarray) -> np.ndarray:
    """(n, k) m/z and intensity arrays (zero padded, npk valid peaks each) -> (n, N_PEAKS + 1, 2) float32."""
    n, k = mz.shape
    out = np.zeros((n, N_PEAKS + 1, 2), np.float32)
    for i in range(n):
        m, w = np.asarray(mz[i, :npk[i]], np.float32), np.asarray(it[i, :npk[i]], np.float32)
        if m.size > N_PEAKS:
            keep = np.sort(np.argsort(w, kind='stable')[-N_PEAKS:])
            m, w = m[keep], w[keep]
        order = np.argsort(m, kind='stable')
        m, w = m[order], w[order]
        if m.size and w.max() > 0:
            w = w / w.max()
        out[i, 1:1 + m.size, 0], out[i, 1:1 + m.size, 1] = m, w
        out[i, 0] = (prec[i] if np.isfinite(prec[i]) else 0.0, PREC_INTENSITY)
    return out


def load_model(ckpt: str, backbone: str, device: str):
    import torch
    _load = torch.load

    def load_trusted(*a, **kw):     # the two checkpoints are the Zenodo files registered (sha256) in SOURCES.md
        kw['weights_only'] = False
        return _load(*a, **kw)

    torch.load = load_trusted
    try:
        from dreams.models.heads.heads import ContrastiveHead
        model = ContrastiveHead.load_from_checkpoint(ckpt, backbone_pth=Path(backbone), map_location=torch.device(device))
    finally:
        torch.load = _load
    return model.eval().to(device)


def embed(model, x: np.ndarray, device: str, batch: int) -> np.ndarray:
    import torch
    out = np.zeros((len(x), 0), np.float16)
    parts = []
    with torch.inference_mode():
        for a in range(0, len(x), batch):
            e = model(torch.from_numpy(x[a:a + batch]).to(device=device, dtype=model.dtype))
            e = torch.nn.functional.normalize(e.float(), dim=-1)
            parts.append(e.cpu().numpy().astype(np.float16))
    return np.concatenate(parts) if parts else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library')
    ap.add_argument('--rows', nargs=2, type=int, default=None)
    ap.add_argument('--queries')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', default='data/external/dreams/embedding_model.ckpt')
    ap.add_argument('--backbone', default='data/external/dreams/ssl_model.ckpt')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--chunk', type=int, default=65536)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    if bool(args.library) == bool(args.queries):
        sys.exit('give exactly one of --library / --queries')
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.library:
        from casmi.analogs import library_precursors
        from casmi.library import SpectralLibrary
        lib = SpectralLibrary.load(args.library, mmap=True)
        a, b = args.rows or (0, len(lib.meta))
        b = min(b, len(lib.meta))
        mz, it, npk, prec = lib.mz[a:b], lib.it[a:b], np.asarray(lib.npk[a:b]), library_precursors(lib)[a:b]
    else:
        from casmi.spectra import clean_peaks
        q = pd.read_parquet(args.queries)
        n = len(q)
        mz, it, npk = np.zeros((n, 64), np.float32), np.zeros((n, 64), np.float32), np.zeros(n, np.int16)
        for i, (m, w, p) in enumerate(zip(q['ms2_mzs'], q['ms2_normalized_intensities'], q['precursor_mz'])):
            m, w = clean_peaks(m, w, p, top_n=64)
            mz[i, :m.size], it[i, :w.size], npk[i] = m, w, m.size
        prec = q['precursor_mz'].to_numpy(float)
        q[['spectrum_id', 'molecule_id']].to_parquet(str(out) + '.ids.parquet', index=False)
    model = load_model(args.ckpt, args.backbone, args.device)
    print(f'{len(npk)} spectra; model on {args.device}', flush=True)
    t0, parts = time.time(), []
    for a in range(0, len(npk), args.chunk):
        sl = slice(a, a + args.chunk)
        parts.append(embed(model, dreams_tensor(np.asarray(mz[sl]), np.asarray(it[sl]), npk[sl], prec[sl]),
                           args.device, args.batch))
        done = min(a + args.chunk, len(npk))
        print(f'  {done} / {len(npk)}  {done / (time.time() - t0):.0f} spectra/s', flush=True)
    emb = np.concatenate(parts)
    np.save(out, emb)
    print(f'{emb.shape} -> {out}; finite {np.isfinite(emb).all()}', flush=True)


if __name__ == '__main__':
    main()
