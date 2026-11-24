"""Offline what-if: negative evidence from the spectral library.

A candidate that HAS a visible reference spectrum in the query's ionization mode, yet does not match the query, is
very unlikely to be the answer: if it were, the molecule would be class 1 and its reference would match. Today the
ranker cannot see this, because lib_cos is 0 both for "no reference spectrum" and for "reference with < 3 matched
peaks", and `in_train` is (rightly) never a feature. Here "has a visible reference" is computed from the library
rows that the holdout leaves visible for that molecule (the hidden truth has none, exactly as a real class-2
answer), so nothing about the truth leaks.

  lib_negative_evidence.py --topn runs/<id>/topn --holdout-prefix data/artifacts/holdout_v31_s \
      --out reports/lib_negative_<tag>.json [--library data/artifacts/library]

Rule R(t): candidates with a visible same-mode reference and lib_cos < t go to the end of the scored rows (the
library prefix is kept as it is). Reports, per class: MRR of the real list and of R(t) with the paired cluster
bootstrap, the share of scored rows and of wrong winners that such candidates represent, and how often the truth
itself would be demoted. Needs an export made with --dump-cols lib_cos."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.validation import CLASS_KEYS_V31, Holdout, paired_bootstrap  # noqa: E402
from ltr_offline_cv import W32, list_rr  # noqa: E402


def visible_reference(idents, modes, rows_of: dict, mode_of: np.ndarray, hidden_rows) -> np.ndarray:
    """True where the identity has at least one library row, not hidden, in one of the query `modes`."""
    hidden = set(int(r) for r in (hidden_rows if hidden_rows is not None else []))
    modes = set(modes)
    out = np.zeros(len(idents), bool)
    for i, ident in enumerate(idents):
        rows = rows_of.get(ident)
        if rows is None:
            continue
        out[i] = any((int(r) not in hidden) and (mode_of[int(r)] in modes) for r in rows)
    return out


def demote(scores, flag) -> np.ndarray:
    """Scores with the flagged rows below every other row (each side keeps its order)."""
    s = np.asarray(scores, float)
    return np.where(np.asarray(flag, bool), s - (np.ptp(s) + 1.0), s) if len(s) else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--holdout-prefix', required=True)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--thresholds', type=float, nargs='+', default=[0.3, 0.5, 0.6, 0.7])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    d = Path(args.topn)
    mols = pd.read_parquet(d / 'molecules.parquet')
    cands = pd.read_parquet(d / 'cands.parquet', columns=['seed', 'molecule_id', 'ident', 'base_score', 'is_truth',
                                                           'lib_cos', 'is_generated'])
    spec = pd.read_parquet(d / 'spectra.parquet', columns=['seed', 'molecule_id', 'ionization_mode'])
    modes = spec.groupby(['seed', 'molecule_id'])['ionization_mode'].agg(lambda s: sorted(set(s))).to_dict()
    meta = pd.read_parquet(Path(args.library) / 'meta.parquet', columns=['row', 'ik', 'mode'])
    mode_of = meta.sort_values('row')['mode'].to_numpy()
    rows_of = meta.groupby('ik')['row'].apply(np.asarray).to_dict()
    holdouts = {int(s): Holdout.load(f'{args.holdout_prefix}{int(s)}') for s in sorted(mols['seed'].unique())}
    mol = mols.set_index(['seed', 'molecule_id'])
    names = ['real'] + [f'R{t}' for t in args.thresholds]
    rr, cls_of, cluster, stats = {}, {}, {}, {}
    for (seed, mid), g in cands.groupby(['seed', 'molecule_id'], sort=False):
        m = mol.loc[(seed, mid)]
        key, truth = f'{seed}:{mid}', m['truth']
        first = json.loads(m['first'])
        idents, base = g['ident'].tolist(), g['base_score'].to_numpy(float)
        lc = np.nan_to_num(g['lib_cos'].to_numpy(float))
        ref = visible_reference(idents, modes.get((seed, mid), []), rows_of, mode_of,
                                holdouts[int(seed)].exclude_rows.get(mid))
        ref &= g['is_generated'].to_numpy() == 0
        v = {'real': list_rr(first, idents, base, truth)}
        is_truth = g['is_truth'].to_numpy(bool)
        win = int(np.argmax(base))
        st = {'rows': len(g), 'ref_rows': int(ref.sum()), 'wrong': int(not is_truth[win])}
        for t in args.thresholds:
            flag = ref & (lc < t)
            v[f'R{t}'] = list_rr(first, idents, demote(base, flag), truth)
            st[f'flag_rows_{t}'] = int(flag.sum())
            st[f'wrong_winner_flag_{t}'] = int((not is_truth[win]) and flag[win])
            st[f'truth_flag_{t}'] = int(flag[is_truth].any())
        rr[key], cls_of[key], cluster[key], stats[key] = v, CLASS_KEYS_V31.get(int(m['cls']), str(m['cls'])), truth or key, st
    res = {'topn': str(d), 'n': len(rr), 'by_class': {}}
    for c in sorted(set(cls_of.values())):
        keys = [k for k in rr if cls_of[k] == c]
        r = {'n': len(keys), 'rows_mean': float(np.mean([stats[k]['rows'] for k in keys])),
             'ref_rows_mean': float(np.mean([stats[k]['ref_rows'] for k in keys])),
             'wrong_share': float(np.mean([stats[k]['wrong'] for k in keys])), 'mrr': {}, 'delta': {}, 'stats': {}}
        for n in names:
            r['mrr'][n] = float(np.mean([rr[k][n] for k in keys]))
        for t in args.thresholds:
            a = {k: rr[k]['real'] for k in keys}
            b = {k: rr[k][f'R{t}'] for k in keys}
            r['delta'][f'R{t}'] = paired_bootstrap(a, b, clusters=cluster)
            nw = max(sum(stats[k]['wrong'] for k in keys), 1)
            r['stats'][f'R{t}'] = {'flag_rows_mean': float(np.mean([stats[k][f'flag_rows_{t}'] for k in keys])),
                                   'wrong_winner_flagged': float(sum(stats[k][f'wrong_winner_flag_{t}'] for k in keys) / nw),
                                   'truth_flagged': float(np.mean([stats[k][f'truth_flag_{t}'] for k in keys]))}
        res['by_class'][c] = r
    res['w32'] = {f'R{t}': float(sum(W32.get(c, 0.0) * res['by_class'][c]['delta'][f'R{t}']['diff']
                                     for c in res['by_class'])) for t in args.thresholds}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for c, r in res['by_class'].items():
        print(f'== {c}: n={r["n"]} rows={r["rows_mean"]:.0f} with visible reference={r["ref_rows_mean"]:.1f} '
              f'wrong winner={r["wrong_share"]:.3f} real MRR={r["mrr"]["real"]:.4f}')
        for t in args.thresholds:
            x, s = r['delta'][f'R{t}'], r['stats'][f'R{t}']
            print(f'   R{t}: {x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}]  flagged rows {s["flag_rows_mean"]:.1f}  '
                  f'wrong winners flagged {s["wrong_winner_flagged"]:.3f}  truth flagged {s["truth_flagged"]:.3f}')
    print('w32 (no c2 popular):', {k: round(v, 4) for k, v in res['w32'].items()})


if __name__ == '__main__':
    main()
