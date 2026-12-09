"""Which judge can tell the truth from its isomers? For every molecule whose truth is in the out-of-fold list
(ltr_union_cv.py --dump-scores), the competitor is the best-ranked candidate with the truth's formula and another
identity; each judge (a feature column, the ranker's cv, ICEBERG scores when given) votes for the higher value.
Pairwise accuracy = share of pairs where the judge prefers the truth (ties 1/2, missing values skipped), with a
bootstrap 95% interval, per class and split by whether the ranker already put the truth first.

  isomer_pairs.py --scores runs/J/oof.parquet --iceberg runs/A/iceberg/scores.parquet ... --out reports/lessons/x.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

JUDGES = ['cv', 'enc_cos', 'enc_tani', 'fs_score', 'fs_int', 'fs_peaks', 'pop', 'analog_score', 'nb_tani_max',
          'ice_ent', 'ice_cos']


def pick_competitor(idents, formulas, scores, truth):
    """Index of the best-scored row whose formula is the truth's and whose identity is not the truth (None if none)."""
    ti = [i for i, x in enumerate(idents) if x == truth]
    if not ti:
        return None
    tf = formulas[ti[0]]
    best, bs = None, -np.inf
    for i, (x, f, s) in enumerate(zip(idents, formulas, scores)):
        if x is not None and x != truth and f == tf and f is not None and s > bs:
            best, bs = i, s
    return best


def pair_accuracy(t, c, higher_is_truth: bool = True, n_boot: int = 2000, seed: int = 0) -> dict:
    t, c = np.asarray(t, float), np.asarray(c, float)
    ok = np.isfinite(t) & np.isfinite(c)
    d = (t[ok] - c[ok]) * (1 if higher_is_truth else -1)
    v = np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))
    if not len(v):
        return {'n': 0, 'acc': np.nan, 'lo': np.nan, 'hi': np.nan}
    b = np.random.default_rng(seed).choice(v, (n_boot, len(v))).mean(1)
    return {'n': int(len(v)), 'acc': float(v.mean()), 'lo': float(np.quantile(b, 0.025)), 'hi': float(np.quantile(b, 0.975))}


def _formula(smi):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return CalcMolFormula(m) if m is not None else None


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--iceberg', nargs='*', default=[], help='iceberg_score.py outputs (seed, molecule_id, smiles, ice_*)')
    ap.add_argument('--classes', default='v31:c2p,v31:c2q,v2h:c2,v31:c3')
    ap.add_argument('--top', type=int, default=30, help='competitor searched among the first N rows by cv (+ truth)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        sys.exit(f'{args.out} exists; refusing to overwrite')
    classes = [c for c in args.classes.split(',') if c]
    df = pd.read_parquet(args.scores)
    df = df[df['cname'].isin(classes)].copy()
    df['key'] = df['variant'].astype(str) + ':' + df['seed'].astype(str) + ':' + df['molecule_id'].astype(str)
    df = df.sort_values(['key', 'cv'], ascending=[True, False], kind='stable').reset_index(drop=True)
    df['pos'] = df.groupby('key').cumcount()
    df = df[(df['pos'] < args.top) | df['is_truth']].reset_index(drop=True)
    if args.iceberg:
        ice = pd.concat([pd.read_parquet(p) for p in args.iceberg], ignore_index=True)
        ice = ice.drop_duplicates(['seed', 'molecule_id', 'smiles'])[['seed', 'molecule_id', 'smiles', 'ice_ent', 'ice_cos']]
        ice['variant'] = 'v31'
        df = df.merge(ice, on=['variant', 'seed', 'molecule_id', 'smiles'], how='left')
    smis = df['smiles'].dropna().unique().tolist()
    with Pool(args.workers) as pool:
        fmap = dict(zip(smis, pool.map(_formula, smis, chunksize=2000)))
    df['formula'] = df['smiles'].map(fmap)
    judges = [j for j in JUDGES if j in df.columns]
    pairs = []
    for key, g in df.groupby('key', sort=False):
        truth = g['truth'].iat[0]
        tr = g.index[g['ident'].to_numpy() == truth]
        if not len(tr):
            continue
        ci = pick_competitor(g['ident'].tolist(), g['formula'].tolist(), g['cv'].to_numpy(float), truth)
        if ci is None:
            continue
        t, c = df.loc[tr[0]], g.iloc[ci]
        pairs.append({'key': key, 'cname': g['cname'].iat[0], 'truth_first': bool(g['ident'].iat[0] == truth),
                      **{f't_{j}': t[j] for j in judges}, **{f'c_{j}': c[j] for j in judges}})
    p = pd.DataFrame(pairs)
    res = {'scores': args.scores, 'iceberg': args.iceberg, 'top': args.top, 'by': {}}
    for cname, g in p.groupby('cname'):
        for lab, h in (('all', g), ('truth_first', g[g['truth_first']]), ('truth_beaten', g[~g['truth_first']])):
            res['by'][f'{cname}:{lab}'] = {j: pair_accuracy(h[f't_{j}'], h[f'c_{j}']) for j in judges}
    print(f'pairwise accuracy (truth vs best-ranked isomer), share of pairs where the judge prefers the truth')
    print(f'{"group":<26} ' + ' '.join(f'{j[:9]:>15}' for j in judges))
    for grp, r in res['by'].items():
        print(f'{grp:<26} ' + ' '.join(f'{r[j]["acc"]:>6.3f}({r[j]["n"]:>4d})   ' if r[j]['n'] else f'{"-":>15}' for j in judges))
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
