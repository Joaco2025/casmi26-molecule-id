"""Truth-vs-isomer pairs of an export (export_topn_v31.py layout), written as a two-candidate export that
scripts/iceberg_score.py can score (cands.parquet with base_rank 0/1, spectra.parquet of those molecules), plus
pairs.parquet (seed, molecule_id, cls, truth/competitor smiles). The competitor is the best base-ranked candidate
with the truth's formula and another identity (isomer_pairs.pick_competitor); molecules without one are skipped.

  make_iso_pairs.py --topn runs/2248731/topn --classes 1,4 --out runs/J/pairs_v2h
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isomer_pairs import _formula, pick_competitor  # noqa: E402


def molecule_pair(g: pd.DataFrame, truth: str, formula_of) -> tuple:
    """(truth row index, competitor row index) of one molecule's candidates, or None."""
    t = g.index[g['ident'].to_numpy() == truth]
    if not len(t):
        return None
    forms = [formula_of(s) for s in g['smiles']]
    ci = pick_competitor(g['ident'].tolist(), forms, g['base_score'].to_numpy(float), truth)
    return None if ci is None else (t[0], g.index[ci])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--classes', default='', help='cls values to keep (default: all)')
    ap.add_argument('--top', type=int, default=30, help='competitor among the first N base-ranked rows')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    d = Path(args.topn)
    mols = pd.read_parquet(d / 'molecules.parquet')
    if args.classes:
        mols = mols[mols['cls'].isin([int(c) for c in args.classes.split(',')])]
    cands = pd.read_parquet(d / 'cands.parquet').merge(mols[['seed', 'molecule_id', 'cls', 'truth']],
                                                       on=['seed', 'molecule_id'])
    cands = cands[(cands['base_rank'] < args.top) | cands['is_truth']]
    cache = {}

    def formula_of(s):
        if s not in cache:
            cache[s] = _formula(s)
        return cache[s]

    rows, pairs = [], []
    for (seed, mid), g in cands.groupby(['seed', 'molecule_id'], sort=False):
        p = molecule_pair(g, g['truth'].iat[0], formula_of)
        if p is None:
            continue
        t, c = cands.loc[p[0]], cands.loc[p[1]]
        rows.append(t.to_frame().T.assign(base_rank=0))
        rows.append(c.to_frame().T.assign(base_rank=1))
        pairs.append({'seed': seed, 'molecule_id': mid, 'cls': int(t['cls']), 'truth_smiles': t['smiles'],
                      'comp_smiles': c['smiles'], 'truth_base_rank': int(t['base_rank']),
                      'comp_base_rank': int(c['base_rank'])})
    out.mkdir(parents=True)
    pc = pd.concat(rows, ignore_index=True)
    pc['seed'] = pc['seed'].astype(int)
    pc['base_rank'] = pc['base_rank'].astype(int)
    pc.to_parquet(out / 'cands.parquet', index=False)
    pp = pd.DataFrame(pairs)
    pp.to_parquet(out / 'pairs.parquet', index=False)
    sp = pd.read_parquet(d / 'spectra.parquet')
    sp = sp.merge(pp[['seed', 'molecule_id']], on=['seed', 'molecule_id'])
    sp.to_parquet(out / 'spectra.parquet', index=False)
    mols.merge(pp[['seed', 'molecule_id']], on=['seed', 'molecule_id']).to_parquet(out / 'molecules.parquet', index=False)
    print(f'{len(pp)} pairs ({pp["cls"].value_counts().to_dict()}), {len(sp)} spectra -> {out}')
    print('truth already first in base order:', float(np.mean(pp['truth_base_rank'] < pp['comp_base_rank'])))


if __name__ == '__main__':
    main()
