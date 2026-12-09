"""Where the own-track MRR is lost, and the ceiling of each big lever, on out-of-fold lists (nothing is trained).

Reads the out-of-fold scores of a ranker (scripts/ltr_union_cv.py --dump-scores ... --dump-cols enc_cos,enc_tani; e.g.
the ens4 ranker runs/2251291/oof_D.parquet). The rows of a molecule are the rows of its export (top-200), so a truth
not among them was never exported (not retrieved, or cut before the top 200; the OOF cannot tell which).

Per molecule: production list as in weak_group_anatomy.production_list (60-row shortlist, identities deduplicated,
cut at 25, no library prefix = ltr_union_cv's cv_none); truth rank over all rows (deduplicated); tranche
a_absent / b_gt25 / c_2_25 / d_1; the MRR of the same list ordered by enc_cos alone; whether the truth's enc_cos
beats the leader's (only when the truth is in 2..25).

Per class and for the v3.2 mix (W_V32, unnormalised, as weighted_score / the other lessons): tranche shares, MRR and
the MRR each tranche contributes, and two oracle ceilings:
  ceil_ranker  every exported truth first (perfect ranker over the current candidates);
  ceil_cand    the current lists, plus every absent truth entering at the class's current median rank of the exported
               truths (rr = 1/median if <= 25, else 0): better candidates with the current ranker.

  base_model_sizing.py --scores runs/2251291/oof_D.parquet --out reports/lessons/base_model_sizing_<job>.json
  base_model_sizing.py --selftest      (runs tests/test_base_model_sizing.py with pytest)
Read-only on its inputs; refuses to overwrite --out."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.lbstats import weighted_score  # noqa: E402
from weak_group_anatomy import K, KEYS, W_V32, production_list, rr_in  # noqa: E402

TRANCHES = ('a_absent', 'b_gt25', 'c_2_25', 'd_1')


# ---------------------------------------------------------------- pure functions (tests/test_base_model_sizing.py)

def truth_rank(ids, scores, truth):
    """1-based rank of `truth` over all rows by descending score, identities deduplicated, None skipped; None if the
    truth is not among the rows."""
    if truth is None:
        return None
    seen, pos = set(), 0
    for i in np.argsort(-np.asarray(scores, float), kind='stable'):
        x = ids[i]
        if x is None or x in seen:
            continue
        seen.add(x)
        pos += 1
        if x == truth:
            return pos
    return None


def tranche(rank) -> str:
    if rank is None:
        return 'a_absent'
    if rank > K:
        return 'b_gt25'
    return 'd_1' if rank == 1 else 'c_2_25'


def ident_best(ids, vals) -> dict:
    """Identity -> max value over its rows (NaN counts as -inf); None identities dropped."""
    out = {}
    for x, v in zip(ids, np.asarray(vals, float)):
        if x is None:
            continue
        v = -np.inf if not np.isfinite(v) else float(v)
        out[x] = max(out.get(x, -np.inf), v)
    return out


def enc_beats_leader(ids, cv, enc, truth):
    """True/False: the truth's enc_cos is strictly above the production leader's; None if the truth is the leader or
    is not in the list."""
    lst = production_list(ids, cv)
    if not lst or truth not in lst or lst[0] == truth:
        return None
    best = ident_best(ids, enc)
    return bool(best[truth] > best[lst[0]])


def oracle_cand_rr(rr: float, tr: str, median_rank) -> float:
    if tr != 'a_absent' or median_rank is None or median_rank > K:
        return rr
    return 1.0 / median_rank


def molecule_record(g: pd.DataFrame) -> dict:
    ids = [x if isinstance(x, str) else None for x in g['ident'].tolist()]
    t = g['truth'].iat[0]
    truth = t if isinstance(t, str) else None
    cv = g['cv'].to_numpy(float)
    enc = g['enc_cos'].to_numpy(float) if 'enc_cos' in g else np.full(len(g), np.nan)
    rank = truth_rank(ids, cv, truth)
    rr = rr_in(production_list(ids, cv), truth)
    enc_scores = np.where(np.isfinite(enc), enc, -np.inf)
    return {'rr': rr, 'rank': rank, 'tranche': tranche(rank),
            'enc_rr': rr_in(production_list(ids, enc_scores), truth),
            'enc_beats_leader': enc_beats_leader(ids, cv, enc, truth) if tranche(rank) == 'c_2_25' else None}


def summarise_class(rec: pd.DataFrame) -> dict:
    n = len(rec)
    present = rec.loc[rec['tranche'] != 'a_absent', 'rank'].astype(float)
    med = float(present.median()) if len(present) else None
    c = rec[rec['tranche'] == 'c_2_25']['enc_beats_leader'].dropna()
    cand = [oracle_cand_rr(r, t, med) for r, t in zip(rec['rr'], rec['tranche'])]
    return {'n': n,
            'share': {t: float((rec['tranche'] == t).mean()) for t in TRANCHES},
            'mrr': float(rec['rr'].mean()),
            'mrr_from': {t: float(rec['rr'].where(rec['tranche'] == t, 0.0).sum() / n) for t in TRANCHES},
            'ceil_ranker': float((rec['tranche'] != 'a_absent').mean()),
            'median_rank_present': med,
            'ceil_cand': float(np.mean(cand)),
            'enc_beats_leader_in_c': float(c.astype(float).mean()) if len(c) else None,
            'n_c_with_enc': int(len(c)),
            'enc_only_mrr': float(rec['enc_rr'].mean())}


# ---------------------------------------------------------------- data

def build_records(scores: str) -> pd.DataFrame:
    import pyarrow.parquet as pq
    have = set(pq.read_schema(scores).names)
    cols = KEYS + ['cname', 'ident', 'truth', 'cv'] + [c for c in ('enc_cos',) if c in have]
    df = pd.read_parquet(scores, columns=cols)
    out = []
    for (v, s, mid), g in df.groupby(KEYS, sort=False):
        out.append({'key': f'{v}:{s}:{mid}', 'cname': g['cname'].iat[0], 'seed': int(s), **molecule_record(g)})
    return pd.DataFrame(out)


def v32_mix(by_class: dict, rec: pd.DataFrame) -> dict:
    """The per-class quantities mixed with W_V32 (unnormalised, as weighted_score); shares normalised."""
    w = {c: W_V32[c] for c in W_V32 if c in by_class}
    ws = sum(w.values())
    mix = lambda f: sum(w[c] * f(by_class[c]) for c in w)  # noqa: E731
    rr = dict(zip(rec['key'], rec['rr']))
    cls_of = dict(zip(rec['key'], rec['cname']))
    return {'weights': w,
            'share': {t: mix(lambda d: d['share'][t]) / ws for t in TRANCHES},
            'mrr': weighted_score(rr, cls_of, w),
            'mrr_from': {t: mix(lambda d: d['mrr_from'][t]) for t in TRANCHES},
            'ceil_ranker': mix(lambda d: d['ceil_ranker']),
            'ceil_cand': mix(lambda d: d['ceil_cand']),
            'enc_only_mrr': mix(lambda d: d['enc_only_mrr']),
            'enc_beats_leader_in_c': sum(w[c] * by_class[c]['share']['c_2_25'] * (by_class[c]['enc_beats_leader_in_c'] or 0)
                                         for c in w) / sum(w[c] * by_class[c]['share']['c_2_25'] for c in w)}


def summarise(rec: pd.DataFrame) -> dict:
    res = {'n': len(rec), 'by_class': {}, 'by_class_s34': {}}
    for c in sorted(rec['cname'].unique()):
        res['by_class'][c] = summarise_class(rec[rec['cname'] == c])
        s34 = rec[(rec['cname'] == c) & rec['seed'].isin([3, 4])]
        if len(s34):
            res['by_class_s34'][c] = summarise_class(s34)
    res['v32'] = v32_mix(res['by_class'], rec)
    res['v32_s34'] = v32_mix(res['by_class_s34'], rec[rec['seed'].isin([3, 4])])
    return res


def print_report(res: dict):
    print('| clase | n | a ausente | b >25 | c 2-25 | d 1 | MRR | MRR de c | MRR de d | techo ranker | techo cand '
          '(mediana) | enc>líder en c | MRR solo enc |\n' + '|---' * 13 + '|')
    rows = list(res['by_class'].items()) + [('v3.2', {**res['v32'], 'n': '', 'median_rank_present': None})]
    for c, d in rows:
        s, f = d['share'], d['mrr_from']
        e = d.get('enc_beats_leader_in_c')
        print(f"| {c} | {d['n']} | {s['a_absent']:.3f} | {s['b_gt25']:.3f} | {s['c_2_25']:.3f} | {s['d_1']:.3f} | "
              f"{d['mrr']:.4f} | {f['c_2_25']:.4f} | {f['d_1']:.4f} | {d['ceil_ranker']:.4f} | {d['ceil_cand']:.4f}"
              f" ({d['median_rank_present'] if d['median_rank_present'] is not None else '-'}) | "
              f"{'-' if e is None else f'{e:.3f}'} | {d['enc_only_mrr']:.4f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores')
    ap.add_argument('--out')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        import pytest
        sys.exit(pytest.main(['-q', str(Path(__file__).resolve().parents[1] / 'tests' / 'test_base_model_sizing.py')]))
    if not a.scores or not a.out:
        ap.error('--scores and --out are required')
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    rec = build_records(a.scores)
    res = summarise(rec)
    res['scores'] = a.scores
    print_report(res)
    out.write_text(json.dumps(res, indent=1))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
