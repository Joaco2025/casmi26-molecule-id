"""Where are the points lost? Per-class ceilings of an out-of-fold ranker (ltr_union_cv.py --dump-scores):

  - rr            MRR@25 of the out-of-fold order (no library prefix, as ltr_union_cv's cv_none)
  - in_list       truth among the exported candidates at all (the ranker cannot recover the rest)
  - rr_no_isomers MRR if every same-formula candidate above the truth vanished (a perfect isomer judge)
  - rr_no_others  MRR if every other-formula candidate above the truth vanished (a perfect formula judge)
  - top1_iso      among molecules whose truth is in the list but not first: the winner has the truth's formula

and a hand-reading sample of failures of one class (truth vs. the candidate that beat it, with their features).

  ceiling.py --scores runs/J/oof.parquet --out reports/lessons/ceiling.json --failures reports/lessons/ceiling_fail.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def molecule_ceiling(idents, formulas, scores, truth, k: int = 25) -> dict:
    """Ceilings of one molecule's ranked list (descending score, identity-deduplicated, None identities dropped)."""
    order = np.argsort(-np.asarray(scores, float), kind='stable')
    seen, seq = set(), []
    for i in order:
        x = idents[i]
        if x is None or x in seen:
            continue
        seen.add(x)
        seq.append(i)
    pos = next((p for p, i in enumerate(seq, 1) if idents[i] == truth), None)
    rr_of = (lambda q: 1.0 / q if q <= k else 0.0)
    out = {'in_list': pos is not None, 'rank': float(pos) if pos else np.nan, 'rr': 0.0, 'rr_no_isomers': 0.0,
           'rr_no_others': 0.0, 'n_same_above': np.nan, 'n_other_above': np.nan, 'top1_same_formula': None,
           'top1': seq[0] if seq else None, 'truth_row': seq[pos - 1] if pos else None}
    if pos is None:
        return out
    tf = formulas[seq[pos - 1]]
    above = [formulas[i] for i in seq[:pos - 1]]
    n_same = sum(f == tf for f in above)
    out.update(rr=rr_of(pos), n_same_above=n_same, n_other_above=pos - 1 - n_same,
               rr_no_isomers=rr_of(pos - n_same), rr_no_others=rr_of(n_same + 1),
               top1_same_formula=bool(pos > 1 and formulas[seq[0]] == tf))
    return out


def _formula(smi):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return CalcMolFormula(m) if m is not None else None


def _tanimoto(a, b):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return np.nan
    return DataStructs.TanimotoSimilarity(gen.GetFingerprint(ma), gen.GetFingerprint(mb))


def main():
    from multiprocessing import Pool

    from casmi.validation import pop_bin
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True, help='ltr_union_cv.py --dump-scores parquet')
    ap.add_argument('--bins', default='data/artifacts/holdout_v3_meta/c2p_bins.parquet')
    ap.add_argument('--fail-class', default='v31:c2p')
    ap.add_argument('--n-failures', type=int, default=40)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    ap.add_argument('--failures', required=True)
    args = ap.parse_args()
    for p in (args.out, args.failures):
        if Path(p).exists():
            sys.exit(f'{p} exists; refusing to overwrite')
    df = pd.read_parquet(args.scores)
    df['key'] = df['variant'].astype(str) + ':' + df['seed'].astype(str) + ':' + df['molecule_id'].astype(str)
    df = df.sort_values(['key', 'cv'], ascending=[True, False], kind='stable').reset_index(drop=True)
    df['pos'] = df.groupby('key').cumcount()
    tpos = df[df['is_truth']].groupby('key')['pos'].min()
    need = df['pos'] <= df['key'].map(tpos).fillna(0).to_numpy()
    smis = df.loc[need, 'smiles'].dropna().unique().tolist()
    with Pool(args.workers) as pool:
        fmap = dict(zip(smis, pool.map(_formula, smis, chunksize=2000)))
    df['formula'] = np.where(need, df['smiles'].map(fmap), None)
    print(f'{df["key"].nunique()} molecules, {len(smis)} formulas computed', flush=True)
    cb = pd.read_parquet(args.bins) if Path(args.bins).exists() else None
    bins = {ik: pop_bin(p, t) for ik, p, t in zip(cb['ik'], cb['pop_pct'], cb['near_tani'])} if cb is not None else {}
    rows = []
    for key, g in df.groupby('key', sort=False):
        r = molecule_ceiling(g['ident'].tolist(), g['formula'].tolist(), g['cv'].to_numpy(float), g['truth'].iat[0])
        top1, trow = r.pop('top1'), r.pop('truth_row')
        b = bins.get(g['truth'].iat[0])
        rows.append({'key': key, 'cname': g['cname'].iat[0], 'tani_bin': None if b is None else int(b[1]),
                     'pop_bin': None if b is None else int(b[0]),
                     'top1_idx': None if top1 is None else int(g.index[top1]),
                     'truth_idx': None if trow is None else int(g.index[trow]), **r})
    m = pd.DataFrame(rows)

    def summary(x):
        miss = x[x['in_list'] & (x['rank'] > 1)]
        return {'n': int(len(x)), 'rr': float(x['rr'].mean()), 'in_list': float(x['in_list'].mean()),
                'top1': float((x['rank'] == 1).mean()), 'rr_no_isomers': float(x['rr_no_isomers'].mean()),
                'rr_no_others': float(x['rr_no_others'].mean()),
                'top1_iso': float(miss['top1_same_formula'].astype(float).mean()) if len(miss) else np.nan,
                'median_rank_in_list': float(x.loc[x['in_list'], 'rank'].median()) if x['in_list'].any() else np.nan,
                'beyond25_in_list': float((x['in_list'] & (x['rank'] > 25)).mean())}

    res = {'scores': args.scores, 'by_class': {c: summary(x) for c, x in m.groupby('cname')}}
    fc = m[m['cname'] == args.fail_class]
    tb, pb = pd.to_numeric(fc['tani_bin']), pd.to_numeric(fc['pop_bin'])
    res['fail_class_by_tani'] = {f'tani{int(t)}': summary(fc[tb == t]) for t in sorted(tb.dropna().unique())}
    res['fail_class_by_pop'] = {lab: summary(fc[mk]) for lab, mk in (('pop0-3', pb <= 3), ('pop4-7', pb > 3)) if mk.any()}
    print(f'{"class":<10} {"n":>5} {"rr":>6} {"in_list":>7} {"top1":>6} {"no_iso":>7} {"no_oth":>7} {"top1_iso":>8} '
          f'{"med_rk":>6} {">25":>6}')
    for c, s in list(res['by_class'].items()) + [(f'{args.fail_class}:{k}', v) for k, v in
                                                   {**res['fail_class_by_tani'], **res['fail_class_by_pop']}.items()]:
        print(f'{c:<10} {s["n"]:>5} {s["rr"]:>6.3f} {s["in_list"]:>7.3f} {s["top1"]:>6.3f} {s["rr_no_isomers"]:>7.3f} '
              f'{s["rr_no_others"]:>7.3f} {s["top1_iso"]:>8.3f} {s["median_rank_in_list"]:>6.1f} {s["beyond25_in_list"]:>6.3f}')
    # hand-reading sample: truth in the list but beaten
    fails = fc[fc['in_list'] & (fc['rank'] > 1)].sample(frac=1.0, random_state=0).head(args.n_failures)
    feat = [c for c in df.columns if c not in {'variant', 'seed', 'molecule_id', 'cname', 'ident', 'smiles', 'is_truth',
                                                 'truth', 'key', 'pos', 'formula'}]
    lines = [f'# Fallos de {args.fail_class} para leer a mano', '',
             f'Fuente: `{args.scores}`. {len(fails)} de {int((fc["in_list"] & (fc["rank"] > 1)).sum())} moléculas con la '
             f'verdad en la lista pero no en el primer lugar; {int((~fc["in_list"]).sum())} de {len(fc)} sin la verdad '
             'en la lista exportada.', '']
    for _, r in fails.iterrows():
        t, w = df.loc[int(r['truth_idx'])], df.loc[int(r['top1_idx'])]
        lines += [f'## {r["key"]} — verdad en el lugar {int(r["rank"])} (bin pop {r["pop_bin"]}, tani {r["tani_bin"]})', '',
                  f'- verdad `{t["smiles"]}` ({t["formula"]})',
                  f'- ganador `{w["smiles"]}` ({w["formula"]}); misma fórmula: {"sí" if t["formula"] == w["formula"] else "no"}; '
                  f'Tanimoto verdad–ganador {_tanimoto(t["smiles"], w["smiles"]):.2f}',
                  f'- isómeros por encima: {int(r["n_same_above"])}, otras fórmulas por encima: {int(r["n_other_above"])}', '',
                  '| feature | verdad | ganador |', '|---|---|---|']
        lines += [f'| {c} | {t[c]:.3g} | {w[c]:.3g} |' if isinstance(t[c], (float, np.floating, int, np.integer))
                  and isinstance(w[c], (float, np.floating, int, np.integer)) else f'| {c} | {t[c]} | {w[c]} |' for c in feat]
        lines.append('')
    Path(args.failures).write_text('\n'.join(lines))
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
