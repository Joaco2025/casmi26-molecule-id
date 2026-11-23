"""GLACIER (ms-pred, MassSpecGym-trained checkpoint; external resource E1) as a candidate scorer, through ms-pred's
own predictor CLI (src/ms_pred/glacier/predict_smis_joint.py). Runs with the ms-pred environment; no casmi imports.

  glacier_score.py prepare --topn runs/X/topn --top 50 --out runs/$ID/glacier        # labels.tsv + names.json
  python <ms-pred>/src/ms_pred/glacier/predict_smis_joint.py --sparse-out --sparse-k 100 --checkpoint best.ckpt \
      --dataset-labels runs/$ID/glacier/labels.tsv --save-dir runs/$ID/glacier/pred --num-cpu-workers N
  glacier_score.py score --topn runs/X/topn --dir runs/$ID/glacier                   # scores.parquet

One label row per (molecule, candidate, adduct) with the union of the collision energies of the molecule's query
spectra that carry that adduct. Scores per (seed, molecule_id, smiles): gla_ent, gla_cos (as iceberg_score.py: the
query spectrum against the sum of the predictions at its collision energies, mean over spectra) and gla_n."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iceberg_score import ADDUCT_MAP, binned, cosine_sqrt, entropy_similarity  # noqa: E402


def spectrum_ces(sp):
    ces = sp.collision_energy_ev if sp.collision_energy_ev is not None else []
    return sorted({round(float(c)) for c in ces if c is not None and np.isfinite(c) and c > 0})


def load(topn, top, limit):
    cands = pd.read_parquet(Path(topn) / 'cands.parquet')
    cands = cands[cands['base_rank'] < top]
    spectra = pd.read_parquet(Path(topn) / 'spectra.parquet')
    cg = {k: v for k, v in cands.groupby(['seed', 'molecule_id'], sort=False)}
    sg = {k: v for k, v in spectra.groupby(['seed', 'molecule_id'], sort=False)}
    keys = [k for k in cg if k in sg]
    if limit:
        seen, sel = {}, []
        for k in keys:
            if seen.get(k[0], 0) < limit:
                seen[k[0]] = seen.get(k[0], 0) + 1
                sel.append(k)
        keys = sel
    return keys, cg, sg


def prepare(args):
    import ms_pred.common as common
    out = Path(args.out)
    if (out / 'labels.tsv').exists():
        raise SystemExit(f'{out}/labels.tsv exists; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    keys, cg, sg = load(args.topn, args.top, args.limit)
    rows, names = [], {}
    for mi, key in enumerate(keys):
        by_adduct = {}
        for sp in sg[key].itertuples(index=False):
            adduct = ADDUCT_MAP.get(sp.adduct, sp.adduct)
            if adduct in common.ion2mass and (not args.adducts or adduct in args.adducts):
                by_adduct.setdefault(adduct, set()).update(spectrum_ces(sp))
        for ai, (adduct, ces) in enumerate(sorted(by_adduct.items())):
            if not ces:
                continue
            for ci, smi in enumerate(cg[key]['smiles']):
                name = f'm{mi}a{ai}c{ci}'
                names[name] = [int(key[0]), key[1], smi, adduct]
                rows.append({'spec': name, 'smiles': smi, 'ionization': adduct, 'instrument': args.instrument,
                             'precursor': common.mass_from_smi(smi) + common.ion2mass[adduct]
                             if _ok(smi) else 0.0, 'collision_energies': str([float(c) for c in sorted(ces)])})
    df = pd.DataFrame(rows)
    df = df[df['precursor'] > 0]
    df.to_csv(out / 'labels.tsv', sep='\t', index=False)
    (out / 'names.json').write_text(json.dumps(names))
    print(f'molecules {len(keys)} label rows {len(df)} (mol, CE) predictions '
          f'{int(df["collision_energies"].map(lambda s: s.count(",") + 1).sum())}', flush=True)


def _ok(smi):
    from rdkit import Chem
    return Chem.MolFromSmiles(smi) is not None and '.' not in smi


def score(args):
    import ms_pred.common as common
    d = Path(args.dir)
    if (d / 'scores.parquet').exists():
        raise SystemExit(f'{d}/scores.parquet exists; refusing to overwrite')
    names = json.loads((d / 'names.json').read_text())
    keys, cg, sg = load(args.topn, 10**9, 0)
    t0 = time.time()
    pred = {}   # (seed, mid, smiles, adduct) -> {ce: (mz, inten)}
    db = common.PredSpecDB(d / 'pred' / 'preds.hdf5')
    n = 0
    for item in db.get_all_specs():
        name, cms = item[0], item[-1]
        name = name[5:] if name.startswith('pred_') else name
        if name not in names:
            continue
        seed, mid, smi, adduct = names[name]
        slot = pred.setdefault((seed, mid, smi, adduct), {})
        for ms in cms.ce_to_ms.values():
            spec = np.asarray(ms.spec, float)
            slot[round(float(ms.collision_energy))] = (spec[:, 0], spec[:, 1])
        n += 1
    print(f'predicted entries read {n} of {len(names)} ({time.time() - t0:.0f}s)', flush=True)
    rows, gaps = [], []
    done = {(k[0], k[1]) for k in pred}
    for key in keys:
        if (int(key[0]), key[1]) not in done:
            continue
        acc = {}
        for sp in sg[key].itertuples(index=False):
            adduct = ADDUCT_MAP.get(sp.adduct, sp.adduct)
            ces = spectrum_ces(sp)
            obs = binned(sp.ms2_mzs, sp.ms2_normalized_intensities, float(sp.precursor_mz))
            if not ces or obs.sum() <= 0:
                continue
            for smi in cg[key]['smiles']:
                slot = pred.get((int(key[0]), key[1], smi, adduct))
                if not slot:
                    continue
                parts = [slot[c] for c in ces if c in slot]
                if not parts:
                    continue
                gaps.append(float(sp.precursor_mz) - max(float(m.max()) for m, _ in parts if len(m)))
                p = sum(binned(m, w / max(w.max(), 1e-12), float(sp.precursor_mz)) for m, w in parts)
                acc.setdefault(smi, []).append((entropy_similarity(p, obs), cosine_sqrt(p, obs)))
        for smi in cg[key]['smiles']:
            v = acc.get(smi, [])
            rows.append({'seed': key[0], 'molecule_id': key[1], 'smiles': smi,
                         'gla_ent': float(np.mean([a[0] for a in v])) if v else np.nan,
                         'gla_cos': float(np.mean([a[1] for a in v])) if v else np.nan, 'gla_n': len(v)})
    df = pd.DataFrame(rows)
    df.to_parquet(d / 'scores.parquet', index=False)
    rep = {'rows': len(df), 'scored': int(df['gla_ent'].notna().sum()),
           'precursor_minus_max_pred_mz_median': float(np.median(gaps)) if gaps else None}
    (d / 'scores.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--topn', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--top', type=int, default=50)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--instrument', default='QTOF')
    p.add_argument('--adducts', nargs='*', default=['[M+H]+'],
                   help='adducts the checkpoint declares (the MassSpecGym GLACIER weights: [M+H]+ only)')
    s = sub.add_parser('score')
    s.add_argument('--topn', required=True)
    s.add_argument('--dir', required=True)
    args = ap.parse_args()
    (prepare if args.cmd == 'prepare' else score)(args)


if __name__ == '__main__':
    main()
