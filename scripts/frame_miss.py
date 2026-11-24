"""Why is the truth of some harness molecules not even in the mass-window frame? (12 % of c2' in
reports/recall_stages_sel_rows.parquet.) For each such molecule: the neutral mass inferred from its spectra
(casmi.ranker.molecule_mass) against the truth's monoisotopic mass, the adducts of its spectra, whether the holdout
hides the truth from the pool, and whether the pool holds the truth at its own mass at all.

  frame_miss.py --rows reports/recall_stages_sel_rows.parquet --holdouts data/artifacts/holdout_v31_s{0,1,2} [--cls c2p]"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.chem import formula_mass  # noqa: E402
from casmi.metric import identity, std_ik14  # noqa: E402
from casmi.ranker import molecule_mass  # noqa: E402
from casmi.validation import Holdout, seed_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', required=True)
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--cls', default='c2p')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    args = ap.parse_args()
    d = pd.read_parquet(args.rows)
    miss = d[(d['cls'] == args.cls) & ~d['in_frame'].fillna(False).astype(bool) & ~d['in_first'].astype(bool)]
    holdouts = {seed_of(p): Holdout.load(p) for p in args.holdouts}
    idx = CandidateIndex(args.candidates)
    reasons, recs = Counter(), []
    for r in miss.itertuples(index=False):
        h = holdouts[r.seed]
        g = h.queries[h.queries['molecule_id'] == r.molecule_id]
        truth = g['truth_smiles'].iat[0]
        mol = Chem.MolFromSmiles(truth)
        tmass = formula_mass(CalcMolFormula(mol)) if mol is not None else None
        qmass = molecule_mass(g)
        ppm = (qmass - tmass) / tmass * 1e6 if tmass and qmass else np.nan
        hidden = std_ik14(truth) in (h.exclude_ik14.get(r.molecule_id) or set())
        ident = identity(truth)
        pool = idx.query(tmass, 2.0) if tmass else pd.DataFrame(columns=['smiles'])
        in_pool = any(identity(s) == ident for s in pool['smiles'])
        if tmass is None:
            why = 'truth formula not parsable (charged / unusual element)'
        elif not np.isfinite(ppm):
            why = 'no neutral mass from the spectra'
        elif abs(ppm) > 10:
            why = 'query mass off by > 10 ppm'
        elif hidden:
            why = 'hidden from the pool by the holdout'
        elif not in_pool:
            why = 'truth not in the pool at its own mass'
        else:
            why = 'in the window but not matched (identity / tautomer)'
        reasons[why] += 1
        recs.append((why, r.seed, r.molecule_id, round(float(ppm), 1) if np.isfinite(ppm) else None,
                     ','.join(sorted(set(g['adduct'].astype(str)))), len(g), in_pool, hidden))
    print(f'{len(miss)} {args.cls} molecules without the truth in the frame (of {int((d["cls"] == args.cls).sum())})')
    for why, n in reasons.most_common():
        print(f'  {n:4d}  {why}')
    print('\nexamples (reason, seed, molecule, ppm error, adducts, n spectra, truth in pool, hidden):')
    seen = Counter()
    for rec in recs:
        if seen[rec[0]] < 6:
            seen[rec[0]] += 1
            print('  ', rec)
    off = [abs(x[3]) for x in recs if x[0] == 'query mass off by > 10 ppm' and x[3] is not None]
    if off:
        print(f'\n|ppm| of the off-mass cases: median {np.median(off):.0f}, quantiles 25/75 '
              f'{np.percentile(off, 25):.0f}/{np.percentile(off, 75):.0f}')
        add = Counter(a for x in recs if x[0] == 'query mass off by > 10 ppm' for a in x[4].split(','))
        print('adducts among the off-mass cases:', dict(add.most_common(8)))


if __name__ == '__main__':
    main()
