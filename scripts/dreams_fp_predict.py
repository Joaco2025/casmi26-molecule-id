"""Fingerprint probabilities of a fine-tuned DreaMS model (scripts/train_dreams_fp.py) for the molecules of holdout
query sets: sigmoid outputs averaged over the spectra of each molecule.

  dreams_fp_predict.py --model runs/J/dreams_fp --holdouts data/artifacts/holdout_v31_s0 ... --out runs/X/dfp
      -> <out>/p_<holdout name>.npy (n_molecules, 2048) float16 and <out>/p_<holdout name>.ids.json (molecule ids)

Runs in $CASMI_ROOT/dreams-venv (PYTHONPATH=<DreaMS-main>:<pydeps>). Existing outputs are skipped, never overwritten."""
import argparse
import importlib.util
import json
import sys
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


def molecule_means(probs: np.ndarray, molecule_ids) -> tuple:
    """Mean of the per-spectrum rows of each molecule, molecules in order of first appearance."""
    codes, uniq = pd.factorize(np.asarray(molecule_ids), sort=False)
    out = np.zeros((len(uniq), probs.shape[1]), np.float64)
    np.add.at(out, codes, probs)
    return out / np.bincount(codes, minlength=len(uniq))[:, None], list(uniq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--batch', type=int, default=256)
    args = ap.parse_args()
    import torch
    from casmi.spectra import clean_peaks
    tr, de = _load('train_dreams_fp'), _load('dreams_embed')
    cfg = json.loads((Path(args.model) / 'config.json').read_text())
    model = tr.build_model(str(ROOT / cfg['backbone']) if not Path(cfg['backbone']).is_absolute() else cfg['backbone'],
                           args.device, cfg['d_hidden'], cfg['dropout'])
    model.load_state_dict(torch.load(Path(args.model) / 'best.pt', map_location=args.device))
    model.eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for hp in args.holdouts:
        name = Path(hp).name
        if (out / f'p_{name}.npy').exists():
            print(f'skip {name}', flush=True)
            continue
        q = pd.read_parquet(Path(hp) / 'queries.parquet')
        n = len(q)
        mz, it, npk = np.zeros((n, 64), np.float32), np.zeros((n, 64), np.float32), np.zeros(n, np.int16)
        for i, (m, w, p) in enumerate(zip(q['ms2_mzs'], q['ms2_normalized_intensities'], q['precursor_mz'])):
            m, w = clean_peaks(m, w, p, top_n=64)
            mz[i, :m.size], it[i, :w.size], npk[i] = m, w, m.size
        x = de.dreams_tensor(mz, it, npk, q['precursor_mz'].to_numpy(float))
        parts = []
        with torch.inference_mode():
            for a in range(0, n, args.batch):
                parts.append(torch.sigmoid(model(torch.from_numpy(x[a:a + args.batch]).to(args.device))).float().cpu().numpy())
        probs, mids = molecule_means(np.concatenate(parts), q['molecule_id'].to_numpy())
        np.save(out / f'p_{name}.npy', probs.astype(np.float16))
        # JSON, not parquet: writing parquet after torch is imported fails in dreams-venv (arrow registers its 'file'
        # filesystem twice)
        (out / f'p_{name}.ids.json').write_text(json.dumps([str(m) for m in mids]))
        print(f'{name}: {n} spectra, {len(mids)} molecules', flush=True)


if __name__ == '__main__':
    main()
