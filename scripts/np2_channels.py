"""Channel diagnostics on an export_topn_v31.py output made with --dump-cols: how well does each evidence channel,
alone, rank the truth, under three candidate sets (all scored rows / COCONUT members only / truth's formula only)?

  np2_channels.py --topn runs/<id>/topn --out reports/np2_channels_<tag>.json

Per channel and candidate set: MRR@25 of ranking by that column alone (ties broken by the base rank), the share of
molecules whose truth is in the set, and the median truth rank. Also: how often the base ranker's winner has the
truth's formula, and the truth's mass error. No model is trained or changed here."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

CHANNELS = {'base_score': 1, 'enc_cos': 1, 'enc_tani': 1, 'analog_score': 1, 'nb_tani_max': 1, 'fs_score': 1,
            'fs_int': 1, 'pop': 1, 'gen_score': 1, 'abs_mass_err': -1}


def channel_rr(g: pd.DataFrame, col: str, sign: int, k: int = 25):
    """(rr@k, rank or None) of the truth when `g` is ordered by sign*col descending, NaN last, ties by base_rank."""
    if not g['is_truth'].any():
        return 0.0, None
    v = sign * g[col].to_numpy(float)
    v = np.where(np.isfinite(v), v, -np.inf)
    order = np.lexsort((g['base_rank'].to_numpy(float), -v))
    pos = int(np.flatnonzero(g['is_truth'].to_numpy()[order])[0]) + 1
    return (1.0 / pos if pos <= k else 0.0), pos


def summarise(cands: pd.DataFrame, mols: pd.DataFrame) -> dict:
    cands = cands.copy()
    if 'mass_err_ppm' in cands:
        cands['abs_mass_err'] = cands['mass_err_ppm'].abs()
    cols = {c: s for c, s in CHANNELS.items() if c in cands.columns}
    sets = {'all': lambda g: g, 'coconut': lambda g: g[(g['in_coconut'] > 0) | g['is_truth']],
            'coconut_strict': lambda g: g[g['in_coconut'] > 0]}
    if 'formula' in cands:
        sets['truth_formula'] = lambda g: g[g['formula'] == g.loc[g['is_truth'], 'formula'].iloc[0]] \
            if g['is_truth'].any() else g.iloc[0:0]
    rec = {s: {c: [] for c in cols} for s in sets}
    rank = {s: {c: [] for c in cols} for s in sets}
    size = {s: [] for s in sets}
    same_formula, truth_err, truth_coco, n = [], [], [], 0
    for _, g in cands.groupby(['seed', 'molecule_id'], sort=False):
        n += 1
        t = g[g['is_truth']]
        if len(t):
            truth_coco.append(float(t['in_coconut'].iloc[0] > 0))
            if 'mass_err_ppm' in g:
                truth_err.append(float(t['mass_err_ppm'].iloc[0]))
            if 'formula' in g:
                win = g.sort_values('base_rank').iloc[0]
                if not win['is_truth']:
                    same_formula.append(float(win['formula'] == t['formula'].iloc[0]))
        for s, f in sets.items():
            sub = f(g)
            size[s].append(len(sub))
            for c, sign in cols.items():
                rr, pos = channel_rr(sub, c, sign) if len(sub) else (0.0, None)
                rec[s][c].append(rr)
                if pos is not None:
                    rank[s][c].append(pos)
    n_mol = len(mols)
    out = {'n_molecules': int(n_mol), 'n_with_rows': int(n), 'truth_in_rows': float(len(truth_coco) / max(n_mol, 1)),
           'truth_in_coconut_given_rows': float(np.mean(truth_coco)) if truth_coco else None,
           'rr_base_real': float(mols['rr_base'].mean()),
           'winner_same_formula_when_wrong': float(np.mean(same_formula)) if same_formula else None,
           'n_wrong': len(same_formula),
           'truth_mass_err_ppm': {q: float(np.percentile(truth_err, p)) for q, p in
                                  (('p05', 5), ('p25', 25), ('p50', 50), ('p75', 75), ('p95', 95))} if truth_err else None,
           'sets': {}}
    for s in sets:
        out['sets'][s] = {'rows_median': float(np.median(size[s])) if size[s] else 0.0, 'channels': {
            c: {'mrr': float(np.sum(rec[s][c]) / max(n_mol, 1)),
                'truth_rank_median': float(np.median(rank[s][c])) if rank[s][c] else None,
                'top1': float(np.sum(np.asarray(rec[s][c]) == 1.0) / max(n_mol, 1))} for c in cols}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    d = Path(args.topn)
    cands, mols = pd.read_parquet(d / 'cands.parquet'), pd.read_parquet(d / 'molecules.parquet')
    res = {'topn': str(d), 'by_class': {}}
    for cls, m in mols.groupby('cls'):
        keys = set(zip(m['seed'], m['molecule_id']))
        sub = cands[[k in keys for k in zip(cands['seed'], cands['molecule_id'])]]
        res['by_class'][str(int(cls))] = summarise(sub, m)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for cls, r in res['by_class'].items():
        print(f'== cls {cls}: n={r["n_molecules"]} truth_in_rows={r["truth_in_rows"]:.3f} rr_base={r["rr_base_real"]:.4f} '
              f'winner_same_formula_when_wrong={r["winner_same_formula_when_wrong"]} mass_err={r["truth_mass_err_ppm"]}')
        for s, v in r['sets'].items():
            print(f'  [{s}] rows_median={v["rows_median"]:.0f} ' + ' '.join(
                f'{c}={x["mrr"]:.3f}' for c, x in v['channels'].items()))


if __name__ == '__main__':
    main()
