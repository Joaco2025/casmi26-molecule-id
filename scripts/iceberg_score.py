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


def _model():
    if 'model' not in G:
        import torch
        torch.set_num_threads(1)
        from ms_pred.iceberg import joint_model
        m = joint_model.JointModel.from_checkpoints(G['gen'], G['inten'])
        m.eval()
        m.freeze()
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
                                        instrument=[G['instrument']] * len(chunk), threshold=0.0, device='cpu',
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
             sparse_k=args.sparse_k, instrument=args.instrument)
    keys = [k for k in G['cands'] if k in G['spectra']]
    if args.limit:
        seen, sel = {}, []
        for k in keys:
            if seen.get(k[0], 0) < args.limit:
                seen[k[0]] = seen.get(k[0], 0) + 1
                sel.append(k)
        keys = sel
    print(f'{len(keys)} molecules, top {args.top}, workers {args.workers}', flush=True)
    t0, rows, secs, used, preds = time.time(), [], [], 0, 0
    with get_context('fork').Pool(args.workers) as pool:
        for i, (r, s, n, p) in enumerate(pool.imap_unordered(work, keys), 1):
            rows.extend(r); secs.append(s); used += n; preds += p
            if i % 100 == 0 or i == len(keys):
                print(f'  {i}/{len(keys)} wall {time.time() - t0:.0f}s; per molecule median {np.median(secs):.1f}s '
                      f'p95 {np.percentile(secs, 95):.1f}s; predictions {preds}', flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    rep = {'molecules': len(keys), 'rows': len(df), 'scored': int(df['ice_ent'].notna().sum()),
           'spectra_used': used, 'predictions': preds, 'cpu_seconds': float(np.sum(secs)),
           'sec_per_prediction': float(np.sum(secs) / max(preds, 1)), 'wall': time.time() - t0, 'args': vars(args)}
    out.with_suffix('.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
