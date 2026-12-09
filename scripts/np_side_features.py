"""Per-identity natural-product documentation features from LOTUS and COCONUT (data/external, SOURCES.md):

  lotus_org   ln(1 + distinct organisms the structure is reported in)        (LOTUS frozen metadata)
  lotus_ref   ln(1 + distinct references)
  lotus_trip  ln(1 + structure-organism-reference triplets)
  coco_annot  COCONUT annotation_level (max over the entries of the identity)
  coco_npl    COCONUT np_likeness (mean over the entries)

keyed by the metric identity (casmi.metric.identity of the source SMILES), so they join the exports' `ident`.
Unlike a membership flag, the LOTUS counts order natural products among themselves: how often a compound has been
isolated. Known bias to keep in mind: harness truths have public spectra, so they are better documented than real
class-2 answers; read the gain on c2' as optimistic.

  np_side_features.py --lotus data/external/lotus/260413_frozen_metadata.csv.gz \
      --coconut data/external/coconut_lite.csv.gz --out runs/X/np_side.parquet [--workers 32]"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.metric import identity, std_ik14  # noqa: E402

LOTUS_COLS = ['lotus_org', 'lotus_ref', 'lotus_trip']
COCO_COLS = ['coco_annot', 'coco_npl']


def identities(smiles: list, workers: int, fn=identity) -> dict:
    if workers <= 1:
        return {s: fn(s) for s in smiles}
    with Pool(workers) as pool:
        return dict(zip(smiles, pool.map(fn, smiles, chunksize=2000)))


def lotus_counts(df: pd.DataFrame) -> pd.DataFrame:
    """df: ident, organism, reference (one row per triplet) -> ident, lotus_org, lotus_ref, lotus_trip (ln(1 + n))."""
    df = df.dropna(subset=['ident'])
    g = df.groupby('ident')
    out = pd.DataFrame({'lotus_org': g['organism'].nunique(), 'lotus_ref': g['reference'].nunique(),
                        'lotus_trip': g.size()})
    return np.log1p(out.astype(float)).reset_index()


def coconut_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: ident, annotation_level, np_likeness -> ident, coco_annot (max), coco_npl (mean)."""
    g = df.dropna(subset=['ident']).groupby('ident')
    return pd.DataFrame({'coco_annot': g['annotation_level'].max().astype(float),
                         'coco_npl': g['np_likeness'].mean().astype(float)}).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lotus', required=True)
    ap.add_argument('--coconut', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--key', choices=['ident', 'ik14'], default='ident', help="'ik14': plain InChIKey first block "
                    '(casmi.metric.std_ik14), the key the candidate pool carries at inference')
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    lo = pd.read_csv(args.lotus, usecols=['structure_smiles', 'organism_wikidata', 'reference_doi'], dtype=str)
    co = pd.read_csv(args.coconut, usecols=['canonical_smiles', 'annotation_level', 'np_likeness'])
    smi = sorted(set(lo['structure_smiles'].dropna()) | set(co['canonical_smiles'].dropna()))
    ids = identities(smi, args.workers, std_ik14 if args.key == 'ik14' else identity)
    lo = lotus_counts(pd.DataFrame({'ident': lo['structure_smiles'].map(ids), 'organism': lo['organism_wikidata'],
                                    'reference': lo['reference_doi']}))
    co = coconut_features(co.assign(ident=co['canonical_smiles'].map(ids)))
    side = lo.merge(co, on='ident', how='outer').rename(columns={'ident': args.key})
    out.parent.mkdir(parents=True, exist_ok=True)
    side.to_parquet(out, index=False)
    print(f'{len(smi)} structures -> {len(side)} identities; LOTUS {int(side["lotus_trip"].notna().sum())}, '
          f'COCONUT {int(side["coco_annot"].notna().sum())} -> {out}', flush=True)


if __name__ == '__main__':
    main()
