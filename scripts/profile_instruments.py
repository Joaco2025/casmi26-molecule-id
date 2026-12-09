"""How much in-instrument (timsTOF) data is there to fine-tune a forward model? Spectra and distinct structures per
ingest_lib x instrument_type in train.parquet, and how many of those structures are truths of the harness holdouts
(they would have to be held out of any fine-tuning).

  profile_instruments.py --train data/train.parquet --holdouts data/artifacts/holdout_v31_s data/artifacts/holdout_v31np_s
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    from casmi.metric import identity
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='data/train.parquet')
    ap.add_argument('--holdouts', nargs='*', default=[], help='holdout prefixes (seeds 0-4 appended when present)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    cols = ['ingest_lib', 'instrument_type', 'normalized_smiles', 'adduct', 'collision_energy_ev']
    df = pd.read_parquet(args.train, columns=cols)
    print(df.groupby(['ingest_lib', 'instrument_type'], dropna=False).agg(
        spectra=('normalized_smiles', 'size'), smiles=('normalized_smiles', 'nunique')).sort_values(
        'spectra', ascending=False).to_string(), flush=True)
    # metric identities (slow: tautomer canonicalisation) only for the Enveda / timsTOF rows
    keep = df['ingest_lib'].astype(str).str.startswith('enveda') | df['instrument_type'].astype(str).str.contains(
        'tims', case=False)
    df = df[keep].copy()
    smi = df['normalized_smiles'].dropna().unique()
    ids = dict(zip(smi, (identity(s) for s in smi)))
    df['ident'] = df['normalized_smiles'].map(ids)
    print(f'\n{len(df)} Enveda/timsTOF spectra, {len(smi)} SMILES', flush=True)
    truths = {}
    for pre in args.holdouts:
        s = set()
        for k in range(5):
            q = Path(f'{pre}{k}') / 'queries.parquet'
            if q.exists():
                t = pd.read_parquet(q, columns=['truth_smiles'])['truth_smiles'].dropna().unique()
                s |= {identity(x) for x in t}
        truths[pre] = s
    g = df.groupby(['ingest_lib', 'instrument_type'], dropna=False)
    tab = g.agg(spectra=('ident', 'size'), structures=('ident', 'nunique')).reset_index()
    for pre, s in truths.items():
        tab[f'in_{Path(pre).name}'] = [int(df.loc[(df['ingest_lib'] == r.ingest_lib) &
                                                 ((df['instrument_type'] == r.instrument_type) if pd.notna(r.instrument_type)
                                                  else df['instrument_type'].isna()), 'ident'].isin(s).sum())
                                       for r in tab.itertuples()]
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 200)
    print(tab.sort_values('spectra', ascending=False).to_string(index=False))
    print('\nadducts in enveda libs:')
    env = df[df['ingest_lib'].astype(str).str.startswith('enveda')]
    print(env.groupby(['ingest_lib', 'adduct']).size().sort_values(ascending=False).head(20).to_string())
    if args.out:
        Path(args.out).write_text(json.dumps(tab.to_dict(orient='records'), indent=1, default=str))


if __name__ == '__main__':
    main()
