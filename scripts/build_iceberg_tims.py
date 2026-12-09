"""In-instrument fine-tuning set for ICEBERG (ms-pred): enveda-180 timsTOF spectra of train.parquet written in
ms-pred's dataset layout (labels.tsv, split.tsv, spec_files.hdf5 with one '<spec>.ms' text per spectrum).

Honest by construction: every structure whose metric identity is in an exclusion list (encoder_excl_v31.json: v3.1
truths and their neighbours), is a truth of any given holdout, or belongs to enveda-np-examples (the timsTOF panel
np2) is dropped. Only single-collision-energy spectra of the chosen adducts; at most --per-structure spectra per
structure (distinct collision energies first); split by structure.

  build_iceberg_tims.py --out data/artifacts/iceberg_tims_<tag> --excl data/artifacts/encoder_excl_v31.json \
      --holdouts data/artifacts/holdout_v31_s data/artifacts/holdout_v2h_s ... --max-structures 50000

Runs in the ms-pred environment (h5py) with PYTHONPATH=<repo>: imports only casmi.metric and casmi.data."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def single_ce(v):
    """A collision energy (eV) when the spectrum has exactly one finite value, else None."""
    if v is None:
        return None
    if isinstance(v, (list, tuple, np.ndarray)):
        vals = [float(x) for x in v if x is not None and math.isfinite(float(x))]
        return vals[0] if len(vals) == 1 else None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def pick_spectra(df: pd.DataFrame, per_structure: int, seed: int = 0) -> pd.DataFrame:
    """At most `per_structure` rows per `ident`, distinct collision energies first (random order inside)."""
    d = df.sample(frac=1.0, random_state=seed)
    d = d.assign(_ce_rank=d.groupby(['ident', 'ce']).cumcount())
    d = d.sort_values(['ident', '_ce_rank'], kind='stable')
    return d.groupby('ident', sort=False).head(per_structure).drop(columns='_ce_rank')


def ce_label(ce: float) -> str:
    return str(int(ce)) if float(ce).is_integer() else str(ce)


def spectrum_text(spec, formula, precursor, adduct, inchikey, smiles, instrument, ce, mzs, ints) -> str:
    """ms-pred's .ms text: '#key value' header, blank line, '>collision <ce> eV' and 'mz intensity' lines."""
    meta = {'compound': spec, 'formula': formula, 'parentmass': precursor, 'ionization': adduct,
            'InChiKey': inchikey, 'smiles': smiles, 'instrumentation': instrument}
    header = '\n'.join(f'#{k} {v}' for k, v in meta.items())
    peaks = '\n'.join(f'{float(m)} {float(i)}' for m, i in zip(mzs, ints))
    return f'{header}\n\n>collision {ce_label(ce)} eV\n{peaks}\n'


def main():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    from casmi.data import _fix_enveda_offset
    from casmi.metric import identity
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='data/train.parquet')
    ap.add_argument('--out', required=True)
    ap.add_argument('--excl', nargs='*', default=['data/artifacts/encoder_excl_v31.json'])
    ap.add_argument('--holdouts', nargs='*', default=[], help='holdout prefixes; seeds 0-4 appended when present')
    ap.add_argument('--adducts', default='[M+H]+')
    ap.add_argument('--instrument', default='QTOF', help='label passed to ms-pred (timsTOF is a QTOF)')
    ap.add_argument('--max-structures', type=int, default=50000)
    ap.add_argument('--per-structure', type=int, default=2)
    ap.add_argument('--min-peaks', type=int, default=3)
    ap.add_argument('--val-frac', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    import h5py
    adducts = [a for a in args.adducts.split(',') if a]
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'normalized_smiles',
            'molecular_formula', 'ingest_lib', 'collision_energy_ev']
    df = pd.read_parquet(args.train, columns=cols)
    np_smiles = set(df.loc[df['ingest_lib'] == 'enveda-np-examples', 'normalized_smiles'].dropna())
    df = df[(df['ingest_lib'] == 'enveda-180') & df['adduct'].isin(adducts)].copy()
    n0 = len(df)
    df['ce'] = df['collision_energy_ev'].map(single_ce)
    df = df[df['ce'].notna() & (df['ms2_mzs'].map(len) >= args.min_peaks)].copy()
    df = _fix_enveda_offset(df)
    smi = df['normalized_smiles'].dropna().unique()
    ids = dict(zip(smi, (identity(s) for s in smi)))
    df['ident'] = df['normalized_smiles'].map(ids)
    excl = set()
    for p in args.excl:
        excl |= set(json.loads(Path(p).read_text())['ik'])
    n_excl_list = len(excl)
    for pre in args.holdouts:
        for k in range(5):
            q = Path(f'{pre}{k}') / 'queries.parquet'
            if q.exists():
                excl |= {identity(s) for s in pd.read_parquet(q, columns=['truth_smiles'])['truth_smiles'].dropna().unique()}
    excl |= {identity(s) for s in np_smiles}
    keep = df['ident'].notna() & ~df['ident'].isin(excl)
    stats = {'enveda180_rows_adducts': int(n0), 'single_ce_rows': int(len(df)), 'excluded_rows': int((~keep).sum()),
             'excluded_structures': int(df.loc[~keep, 'ident'].nunique()), 'exclusion_ids': len(excl),
             'exclusion_ids_from_lists': n_excl_list}
    df = df[keep]
    structs = df['ident'].unique()
    rng = np.random.default_rng(args.seed)
    if len(structs) > args.max_structures:
        structs = rng.choice(structs, args.max_structures, replace=False)
    df = pick_spectra(df[df['ident'].isin(set(structs))], args.per_structure, args.seed).reset_index(drop=True)
    val = set(rng.choice(structs, max(1, int(len(structs) * args.val_frac)), replace=False))
    df['spec'] = [f'tims{i:07d}' for i in range(len(df))]
    df['inchikey'] = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else ik
                      for s, ik in zip(df['normalized_smiles'], df['ident'])]
    out.mkdir(parents=True)
    labels = pd.DataFrame({'dataset': out.name, 'spec': df['spec'], 'ionization': df['adduct'],
                           'formula': df['molecular_formula'], 'smiles': df['normalized_smiles'],
                           'inchikey': df['inchikey'], 'instrument': args.instrument,
                           'collision_energies': [f"['{ce_label(c)}']" for c in df['ce']],
                           'precursor': df['precursor_mz'], 'collision_imputed': False})
    labels.to_csv(out / 'labels.tsv', sep='\t', index=False)
    pd.DataFrame({'name': df['spec'], 'split': np.where(df['ident'].isin(val), 'val', 'train')}).to_csv(
        out / 'split.tsv', sep='\t', index=False)
    with h5py.File(out / 'spec_files.hdf5', 'w', libver='latest') as h5:
        for r in df.itertuples(index=False):
            ds = h5.create_dataset(f'{r.spec}.ms', (1,), dtype=h5py.string_dtype('utf-8'))
            ds[0] = spectrum_text(r.spec, r.molecular_formula, r.precursor_mz, r.adduct, r.inchikey, r.normalized_smiles,
                                  args.instrument, r.ce, r.ms2_mzs, r.ms2_normalized_intensities)
    stats.update(structures=int(len(structs)), spectra=int(len(df)), val_structures=len(val),
                 ce_counts=df['ce'].round().value_counts().head(10).to_dict(), args=vars(args))
    (out / 'meta.json').write_text(json.dumps(stats, indent=1, default=str))
    print(json.dumps(stats, indent=1, default=str))


if __name__ == '__main__':
    main()
