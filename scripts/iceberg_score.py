"""ICEBERG (ms-pred, MassSpecGym-trained checkpoints; external resource E1) as a candidate scorer.

Runs with the separate ms-pred environment ($ROOT/mspred-venv, PYTHONPATH=<ms-pred>/src); it imports nothing from
casmi. Input: the cands.parquet / spectra.parquet of scripts/export_topn_v31.py (or the same tables written by
inference). For every molecule, the `--top` best candidates of the base ranker get a predicted spectrum for each
distinct (adduct, collision energy) of the molecule's query spectra; each query spectrum is compared with the sum of
the predictions at its collision energies.

  iceberg_score.py --topn runs/X/topn --gen-ckpt .../gen/best.ckpt --inten-ckpt .../inten_contr/best.ckpt \
      --out runs/$ID/iceberg/scores.parquet --top 50 --workers 64

Output rows (seed, molecule_id, smiles): ice_ent (spectral-entropy similarity on 0.1 Da bins, as ms-pred's
elucidation), ice_cos (sqrt-intensity cosine on the same bins), ice_n (query spectra scored), averaged over the
molecule's spectra. Candidates or spectra ICEBERG cannot handle (elements, adduct, missing collision energy) get NaN
/ are skipped; nothing here knows the truth."""
import argparse
import json
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ADDUCT_MAP = {'[M-2H2O+H]+': '[M-H4O2+H]+', '[M+CH2O2-H]-': '[M+CHO2]-'}
BIN = 0.1
UPPER = 1500.0
G = {}


def binned(mz, inten, prec, ignore_precursor=True):
    """Intensity vector on BIN-wide bins up to UPPER; peaks at or above precursor - 1 dropped when asked."""
    mz, inten = np.asarray(mz, float), np.asarray(inten, float)
    keep = np.isfinite(mz) & np.isfinite(inten) & (inten > 0) & (mz < UPPER)
    if ignore_precursor:
        keep &= mz < prec - 1.0
    v = np.zeros(int(UPPER / BIN))
    np.add.at(v, (mz[keep] / BIN).astype(int), inten[keep])
    return v


def entropy_similarity(a, b) -> float:
    """1 - JS-style spectral entropy distance of two non-negative vectors (0 when either is empty)."""
    sa, sb = a.sum(), b.sum()
    if sa <= 0 or sb <= 0:
        return 0.0
    p, q = a / sa, b / sb
    m = p + q

    def h(x):
        x = x[x > 0]
        return float(-(x * np.log(x)).sum())
    return float(1.0 - (2 * h(m / 2) - h(p) - h(q)) / math.log(4))


def cosine_sqrt(a, b) -> float:
    a, b = np.sqrt(a), np.sqrt(b)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else 0.0


def _pairs(spectra):
    """Distinct (adduct, rounded collision energy) of a molecule's spectra, as work() forms them."""
    out = set()
    for add, ces in zip(spectra['adduct'], spectra['collision_energy_ev']):
        for c in (ces if ces is not None else []):
            if c is not None and np.isfinite(c) and c > 0:
                out.add((ADDUCT_MAP.get(add, add), round(float(c))))
    return out


def molecule_cost(cands, spectra) -> int:
    """Upper bound of a molecule's ICEBERG predictions: candidates x distinct (adduct, energy) pairs."""
    return len(cands) * len(_pairs(spectra))


def order_keys(keys, cost, order='input'):
    """'input': as given; 'cheap': cheapest molecules first (under a time budget, more molecules get scored)."""
    if order == 'cheap':
        return sorted(keys, key=lambda k: (cost.get(k, 0), keys.index(k)))
    return list(keys)


def worker_device(device: str, identity: int, n_gpus: int) -> str:
    """Device of one pool worker: 'cpu' stays 'cpu'; 'cuda' spreads workers (identity 1, 2, ...) over the n_gpus
    GPUs round-robin; 'cuda:k' pins every worker to GPU k; with no GPU visible everything falls back to 'cpu'."""
    if device == 'cpu' or n_gpus <= 0:
        return 'cpu'
    if ':' in device:
        return device
    return f'cuda:{(max(int(identity), 1) - 1) % n_gpus}'


def gpu_count(nvidia_smi_list: str) -> int:
    """Number of GPUs in the output of `nvidia-smi -L` (one 'GPU k: ...' line each)."""
    return sum(1 for line in (nvidia_smi_list or '').splitlines() if line.startswith('GPU '))


def worker_env(device: str, identity: int, n_gpus: int):
    """(environment, torch device, physical device) of one pool worker. A GPU worker sees only its own GPU
    (CUDA_VISIBLE_DEVICES) and uses it as cuda:0: on the Kaggle T4 x2, a worker on cuda:1 hit 'illegal memory access'
    because some ms-pred / DGL op allocates on the default device (bench v5, job 2250656)."""
    dev = worker_device(device, identity, n_gpus)
    if dev == 'cpu':
        return {}, 'cpu', 'cpu'
    return {'CUDA_VISIBLE_DEVICES': dev.split(':')[1]}, 'cuda:0', dev


def _init_worker():
    """Pool initializer: pins the worker's GPU before anything in it touches CUDA."""
    import os
    from multiprocessing import current_process
    ident = (current_process()._identity or (1,))[0]
    env, dev, phys = worker_env(G.get('device', 'cpu'), ident, G.get('n_gpus', 0))
    os.environ.update(env)
    G['dev'], G['phys'], G['ident'] = dev, phys, ident


def _model():
    if 'model' not in G:
        import torch
        torch.set_num_threads(1)
        from ms_pred.iceberg import joint_model
        dev = G.get('dev', 'cpu')
        m = joint_model.JointModel.from_checkpoints(G['gen'], G['inten'])
        m.eval()
        m.freeze()
        if dev != 'cpu':
            torch.cuda.set_device(0)
            m = m.to(dev)
            m.gen_model_obj.to(dev)
            m.inten_model_obj.to(dev)
            print(f'worker {G.get("ident")}: ICEBERG on {G.get("phys")} ({torch.cuda.get_device_name(0)}) as {dev}',
                  flush=True)
        G['model'] = m
    return G['model']


def predict(smis, adduct, ce, batch):
    """{smiles: (mz, inten)} for the candidates ICEBERG accepts at one (adduct, collision energy)."""
    import torch
    from rdkit import Chem
    import ms_pred.common as common
    model = _model()
    out = {}
    ok = []
    for s in smis:
        mol = Chem.MolFromSmiles(s)
        if mol is None or '.' in s or any(a.GetSymbol() not in common.VALID_ELEMENTS for a in mol.GetAtoms()):
            continue
        ok.append((s, Chem.MolToSmiles(mol), common.mass_from_smi(s) + common.ion2mass[adduct]))
    for i in range(0, len(ok), batch):
        chunk = ok[i:i + batch]
        try:
            with torch.no_grad():
                res = model.predict_mol([c[1] for c in chunk], collision_eng=[ce] * len(chunk),
                                        precursor_mz=[c[2] for c in chunk], adduct=[adduct] * len(chunk),
                                        instrument=[G['instrument']] * len(chunk), threshold=0.0, device=G.get('dev', 'cpu'),
                                        max_nodes=G['max_nodes'], adduct_shift=True, canonical_root_smi=True,
                                        binned_out=False)
            for c, spec in zip(chunk, res['spec']):
                spec = spec.cpu().numpy()
                top = np.argsort(-spec[:, 1])[:G['sparse_k']]
                out[c[0]] = (spec[top, 0], spec[top, 1])
        except Exception as e:   # noqa: BLE001  one bad batch: retry one by one, drop what still fails
            if len(chunk) == 1:
                G['errors'] = G.get('errors', 0) + 1
                if G['errors'] <= 3:
                    print(f'predict failed {chunk[0][0]} {adduct} {ce}: {type(e).__name__}: {str(e)[:200]}', flush=True)
                continue
            for c in chunk:
                out.update(predict([c[0]], adduct, ce, 1))
    return out


def work(key):
    import ms_pred.common as common
    t0 = time.time()
    cands, spectra = G['cands'][key], G['spectra'][key]
    smis = cands['smiles'].tolist()
    acc = {s: [] for s in smis}
    cache = {}
    n_used = 0
    for sp in spectra.itertuples(index=False):
        adduct = ADDUCT_MAP.get(sp.adduct, sp.adduct)
        ces = sorted({round(float(c)) for c in (sp.collision_energy_ev if sp.collision_energy_ev is not None else [])
                      if c is not None and np.isfinite(c) and c > 0})
        if adduct not in common.ion2mass or not ces:
            continue
        try:
            _model().gen_model_obj.validate_adducts(adduct)
            _model().inten_model_obj.validate_adducts(adduct)
        except Exception:   # noqa: BLE001  adduct the checkpoint was not trained on
            continue
        for ce in ces:
            if (adduct, ce) not in cache:
                cache[(adduct, ce)] = predict(smis, adduct, float(ce), G['batch'])
        obs = binned(sp.ms2_mzs, sp.ms2_normalized_intensities, float(sp.precursor_mz))
        if obs.sum() <= 0:
            continue
        n_used += 1
        for s in smis:
            parts = [cache[(adduct, ce)][s] for ce in ces if s in cache[(adduct, ce)]]
            if not parts:
                continue
            pred = sum(binned(m, w / max(w.max(), 1e-12), float(sp.precursor_mz)) for m, w in parts)
            acc[s].append((entropy_similarity(pred, obs), cosine_sqrt(pred, obs)))
    rows = [{'seed': key[0], 'molecule_id': key[1], 'smiles': s,
             'ice_ent': float(np.mean([a[0] for a in v])) if v else np.nan,
             'ice_cos': float(np.mean([a[1] for a in v])) if v else np.nan, 'ice_n': len(v)} for s, v in acc.items()]
    return rows, time.time() - t0, n_used, sum(len(v) for v in cache.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--gen-ckpt', required=True)
    ap.add_argument('--inten-ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--top', type=int, default=50)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--max-nodes', type=int, default=100)
    ap.add_argument('--sparse-k', type=int, default=100)
    ap.add_argument('--instrument', default='QTOF')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--device', default='cpu', help="cpu (default), cuda (workers round-robin over the GPUs) or cuda:k")
    ap.add_argument('--budget-s', type=float, default=0, help='stop taking results after this many seconds (0 = none); '
                    'molecules not finished by then are left out of the output')
    ap.add_argument('--order', choices=['input', 'cheap'], default='input', help='molecule order of the pool')
    ap.add_argument('--members-only', action='store_true', help='score only COCONUT members (in_coconut of the export)')
    ap.add_argument('--limit', type=int, default=0, help='first N molecules per seed (smoke / timing)')
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    out.parent.mkdir(parents=True, exist_ok=True)
    cands = pd.read_parquet(Path(args.topn) / 'cands.parquet')
    if args.members_only:   # only COCONUT members: the first --top of them in base order
        cands = cands[cands['in_coconut'] > 0]
        cands = cands[cands.groupby(['seed', 'molecule_id'], sort=False).cumcount() < args.top]
    else:
        cands = cands[cands['base_rank'] < args.top]
    spectra = pd.read_parquet(Path(args.topn) / 'spectra.parquet')
    G.update(cands={k: v for k, v in cands.groupby(['seed', 'molecule_id'], sort=False)},
             spectra={k: v for k, v in spectra.groupby(['seed', 'molecule_id'], sort=False)},
             gen=args.gen_ckpt, inten=args.inten_ckpt, batch=args.batch, max_nodes=args.max_nodes,
             sparse_k=args.sparse_k, instrument=args.instrument, device=args.device)
    keys = [k for k in G['cands'] if k in G['spectra']]
    if args.limit:
        seen, sel = {}, []
        for k in keys:
            if seen.get(k[0], 0) < args.limit:
                seen[k[0]] = seen.get(k[0], 0) + 1
                sel.append(k)
        keys = sel
    cost = {k: molecule_cost(G['cands'][k], G['spectra'][k]) for k in keys}
    keys = order_keys(keys, cost, args.order)
    print(f'{len(keys)} molecules, top {args.top}, workers {args.workers}, device {args.device}, '
          f'prediction bound {sum(cost.values())}, budget {args.budget_s or "none"}', flush=True)
    t0, rows, secs, used, preds, done, hit = time.time(), [], [], 0, 0, 0, False
    if args.device != 'cpu' and ':' not in args.device:   # how many GPUs the workers are spread over
        import subprocess
        try:
            G['n_gpus'] = gpu_count(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=60).stdout)
        except (OSError, subprocess.SubprocessError):
            G['n_gpus'] = 0
    elif ':' in args.device:
        G['n_gpus'] = int(args.device.split(':')[1]) + 1
    print(f'GPUs visible to the workers: {G.get("n_gpus", 0)}', flush=True)
    with get_context('fork').Pool(args.workers, initializer=_init_worker) as pool:   # leaving the block terminates unfinished work
        for i, (r, s, n, p) in enumerate(pool.imap_unordered(work, keys), 1):
            rows.extend(r); secs.append(s); used += n; preds += p; done = i
            if i % 100 == 0 or i == len(keys):
                print(f'  {i}/{len(keys)} wall {time.time() - t0:.0f}s; per molecule median {np.median(secs):.1f}s '
                      f'p95 {np.percentile(secs, 95):.1f}s; predictions {preds}', flush=True)
            if args.budget_s and time.time() - t0 > args.budget_s and i < len(keys):
                hit = True
                print(f'  budget of {args.budget_s:.0f}s reached after {i}/{len(keys)} molecules', flush=True)
                break
    df = pd.DataFrame(rows, columns=['seed', 'molecule_id', 'smiles', 'ice_ent', 'ice_cos', 'ice_n'])
    df.to_parquet(out, index=False)
    rep = {'molecules': len(keys), 'molecules_done': done, 'budget_hit': hit, 'rows': len(df),
           'scored': int(df['ice_ent'].notna().sum()),
           'spectra_used': used, 'predictions': preds, 'cpu_seconds': float(np.sum(secs)),
           'sec_per_prediction': float(np.sum(secs) / max(preds, 1)), 'wall': time.time() - t0, 'args': vars(args)}
    out.with_suffix('.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
