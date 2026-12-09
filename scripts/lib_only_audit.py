"""Library-only rows and the "near-exact library match first" rule, measured on the production ranker's out-of-fold
scores (scripts/ltr_union_cv.py --dump-scores, e.g. runs/2250563/oof.parquet) joined row by row with the exports it
was computed from (in_pool, lib_matched come from the exports' cands.parquet; the OOF parquet keeps their row order).

  lib_only_audit.py --scores runs/2250563/oof.parquet --topn v2h=runs/2248731/topn v31=runs/2248346/topn \
      --out reports/lessons/lib_only_audit_<id>.json

Per molecule (production order = out-of-fold score, no library prefix, as ltr_union_cv's cv_none):
  - truth status: 'pool' (the truth has a mass-pool row), 'lib_only' (only a library-hit row outside the pool),
    'generated' (only generated rows) or 'absent'; its best library cosine and matched peaks;
  - the winner (rank 1) and its status / cosine when the truth loses;
  - the best library hit (highest cosine, then most matched peaks) and whether it is the truth.
Rules, paired against the production order with a cluster bootstrap (cluster = truth identity) per class and with
the v3.2 class weights: force the best library hit to rank 1 when lib_cos >= t and lib_matched >= m (any hit / only a
library-only hit), and the production numeric prefix gate (prior.json "prefix": t, casmi.gen_rank._gated_first).
Read-only on its inputs; refuses to overwrite --out."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.validation import paired_bootstrap  # noqa: E402
from ltr_offline_cv import list_rr  # noqa: E402

W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
BINS = ['>=0.98', '0.95-0.98', '0.90-0.95', '0.80-0.90', '<0.80']
THRESHOLDS = (0.999, 0.99, 0.98, 0.95, 0.90)
PEAKS = (4, 6, 10)
PREFIXES = (0.999, 0.99, 0.98, 0.95, 0.90)


def cos_bin(c: float) -> str:
    if c >= 0.98:
        return '>=0.98'
    if c >= 0.95:
        return '0.95-0.98'
    if c >= 0.90:
        return '0.90-0.95'
    if c >= 0.80:
        return '0.80-0.90'
    return '<0.80'


def ident_table(ids, lib_cos, lib_matched, in_pool, is_gen) -> dict:
    """{identity: {cos, matched, pool, lib, gen}} over the rows of one molecule: best library cosine (with the matched
    peaks of that row), whether any row is a mass-pool row, a library-hit row outside the pool, a generated row."""
    out = {}
    for i, c, m, p, g in zip(ids, np.nan_to_num(np.asarray(lib_cos, float)), np.nan_to_num(np.asarray(lib_matched, float)),
                             np.asarray(in_pool, float), np.asarray(is_gen, float)):
        if i is None:
            continue
        e = out.setdefault(i, {'cos': 0.0, 'matched': 0.0, 'pool': False, 'lib': False, 'gen': False})
        if c > e['cos'] or (c == e['cos'] and m > e['matched']):
            e['cos'], e['matched'] = float(c), float(m)
        if g > 0:
            e['gen'] = True
            continue
        if p > 0:
            e['pool'] = True
        if c > 0:
            e['lib'] = True
    return out


def truth_status(table: dict, truth) -> str:
    e = table.get(truth) if truth is not None else None
    if e is None:
        return 'absent'
    if e['pool']:
        return 'pool'
    if e['lib']:
        return 'lib_only'
    return 'generated' if e['gen'] else 'absent'


def best_hit(table: dict):
    """(identity, cos, matched, library_only) of the best library hit (highest cosine, then most matched peaks), or
    None when no identity has a library cosine > 0."""
    best = None
    for i, e in table.items():
        if e['cos'] <= 0:
            continue
        if best is None or (e['cos'], e['matched']) > (best[1], best[2]):
            best = (i, e['cos'], e['matched'], not e['pool'])
    return best


def forced_first(hit, t: float, m: float, lib_only_only: bool) -> list:
    """The prefix of the rule: [best hit] when its cosine >= t and matched peaks >= m (and, in the library-only
    variant, it has no pool row), else []."""
    if hit is None or hit[1] < t or hit[2] < m or (lib_only_only and not hit[3]):
        return []
    return [hit[0]]


def prefix_gate(first, table: dict, t: float, keep_unscored: bool = True) -> list:
    """casmi.gen_rank._gated_first with a numeric "prefix" t: the prefix structures (lib_cos >= tau, in cosine order)
    whose scored row has lib_cos >= t; a structure without a scored row is kept (keep_unscored=False: dropped, a
    stricter variant that is not in production)."""
    unscored = 1.0 if keep_unscored else -1.0
    return [i for i in first if (table[i]['cos'] if i in table and table[i]['cos'] > 0 else unscored) >= t]


def load(scores: str, specs) -> tuple:
    cols = ['variant', 'seed', 'molecule_id', 'cname', 'ident', 'smiles', 'truth', 'cv', 'lib_cos', 'is_generated']
    df = pd.read_parquet(scores, columns=cols)
    parts, firsts = [], {}
    for spec in specs:
        fam, _, d = spec.partition('=')
        c = pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles', 'in_pool', 'lib_matched'])
        parts.append(c)
        m = pd.read_parquet(Path(d) / 'molecules.parquet', columns=['seed', 'molecule_id', 'first'])
        for s, mid, f in zip(m['seed'], m['molecule_id'], m['first']):
            firsts[f'{fam}:{s}:{mid}'] = json.loads(f) if isinstance(f, str) else []
    c = pd.concat(parts, ignore_index=True)
    if len(c) != len(df) or not (c['smiles'].to_numpy() == df['smiles'].to_numpy()).all() \
            or not (c['molecule_id'].to_numpy() == df['molecule_id'].to_numpy()).all():
        sys.exit('the OOF scores and the exports are not row-aligned; refusing to guess a join')
    df['in_pool'] = c['in_pool'].to_numpy(float)
    df['lib_matched'] = c['lib_matched'].to_numpy(float)
    return df, firsts


def rule_names():
    names = [f'force_t{t}_m{m}_{v}' for v in ('any', 'libonly') for t in THRESHOLDS for m in PEAKS]
    return names + [f'prefix_{t}' for t in PREFIXES] + [f'prefixstrict_{t}' for t in PREFIXES]


def molecule_record(key, g, first) -> dict:
    ids = g['ident'].tolist()
    truth = g['truth'].iat[0] if isinstance(g['truth'].iat[0], str) else None
    cv = g['cv'].to_numpy(float)
    table = ident_table(ids, g['lib_cos'].to_numpy(float), g['lib_matched'].to_numpy(float),
                        g['in_pool'].to_numpy(float), g['is_generated'].to_numpy(float))
    order = np.argsort(-cv, kind='stable')
    winner = ids[int(order[0])] if len(order) else None
    hit = best_hit(table)
    te = table.get(truth, {'cos': 0.0, 'matched': 0.0})
    we = table.get(winner, {'cos': 0.0, 'matched': 0.0})
    rec = {'key': key, 'cname': g['cname'].iat[0], 'cluster': truth or key, 'status': truth_status(table, truth),
           'truth_cos': te['cos'], 'truth_matched': te['matched'], 'winner_status': truth_status(table, winner),
           'winner_cos': we['cos'], 'winner_matched': we['matched'],
           'hit_cos': hit[1] if hit else 0.0, 'hit_matched': hit[2] if hit else 0.0,
           'hit_libonly': bool(hit and hit[3]), 'hit_is_truth': bool(hit and truth is not None and hit[0] == truth),
           'hit_is_top1': bool(hit and hit[0] == winner),
           'hit_in_first': bool(hit and first and hit[0] == first[0]), 'n_first': len(first),
           'first0_missing': bool(first and first[0] not in table)}
    rr0 = list_rr([], ids, cv, truth)
    rec['rr'] = {'none': rr0}
    for v in ('any', 'libonly'):
        for t in THRESHOLDS:
            for m in PEAKS:
                f = forced_first(hit, t, m, v == 'libonly')
                rec['rr'][f'force_t{t}_m{m}_{v}'] = list_rr(f, ids, cv, truth) if f else rr0
    for t in PREFIXES:
        f = prefix_gate(first, table, t)
        rec['rr'][f'prefix_{t}'] = list_rr(f, ids, cv, truth) if f else rr0
        f = prefix_gate(first, table, t, keep_unscored=False)
        rec['rr'][f'prefixstrict_{t}'] = list_rr(f, ids, cv, truth) if f else rr0
    rec['n_first_unscored'] = sum(i not in table or table[i]['cos'] <= 0 for i in first)
    rec['first_unscored_is_truth'] = bool(truth is not None and truth in first and
                                          (truth not in table or table[truth]['cos'] <= 0))
    # library-only identities by cosine bin: how many are the answer (task 4a: decoy share of the training rows)
    lo = {}
    for i, e in table.items():
        if e['lib'] and not e['pool']:
            b = cos_bin(e['cos'])
            n, k = lo.get(b, (0, 0))
            lo[b] = (n + 1, k + int(i == truth))
    rec['libonly_idents'] = lo
    return rec


def summarise(recs: list, n_boot: int) -> dict:
    by = pd.DataFrame([{k: v for k, v in r.items() if k not in ('rr', 'libonly_idents')} for r in recs])
    by['rr'] = [r['rr']['none'] for r in recs]
    by['hit1'] = (by['rr'] == 1.0).astype(float)
    classes = sorted(by['cname'].unique())
    out = {'n_molecules': len(by), 'classes': classes}

    # 1. truth status per class
    sub = {}
    for c in classes:
        d = by[by['cname'] == c]
        sub[c] = {'n': len(d)}
        for s in ('pool', 'lib_only', 'generated', 'absent'):
            e = d[d['status'] == s]
            row = {'n': len(e), 'share': len(e) / len(d), 'mrr': float(e['rr'].mean()) if len(e) else None,
                   'hit1': float(e['hit1'].mean()) if len(e) else None}
            if len(e) and s in ('pool', 'lib_only'):
                q = e['truth_cos'].quantile([0.1, 0.5, 0.9])
                row.update(cos_p10=float(q.iloc[0]), cos_p50=float(q.iloc[1]), cos_p90=float(q.iloc[2]),
                           share_cos_ge098=float((e['truth_cos'] >= 0.98).mean()),
                           share_cos_gt0=float((e['truth_cos'] > 0).mean()))
                bins = e['truth_cos'].map(cos_bin)
                row['by_truth_cos'] = {}
                for b in BINS:
                    x = e[bins == b]
                    row['by_truth_cos'][b] = {'n': len(x), 'mrr': float(x['rr'].mean()) if len(x) else None,
                                              'hit1': float(x['hit1'].mean()) if len(x) else None}
            sub[c][s] = row
    out['truth_status'] = sub

    # 1b. the winner when the truth loses
    win = {}
    for c in classes:
        d = by[(by['cname'] == c) & (by['hit1'] == 0) & (by['status'] != 'absent')]
        w = {'n_lost': len(d), 'winner_status': d['winner_status'].value_counts().to_dict(), 'libonly_winner': {}}
        lo = d[d['winner_status'] == 'lib_only']
        for b in BINS:
            for mg, sel in (('m<6', lo['winner_matched'] < 6), ('m>=6', lo['winner_matched'] >= 6)):
                w['libonly_winner'][f'{b}|{mg}'] = int(((lo['winner_cos'].map(cos_bin) == b) & sel).sum())
        win[c] = w
    out['winner_when_truth_loses'] = win

    # 1c. the best library hit: answer or decoy, by cosine bin x matched peaks x library-only
    hits = {}
    for c in classes:
        d = by[(by['cname'] == c) & (by['hit_cos'] > 0)]
        h = {}
        for lo_flag, lo_name in ((True, 'libonly'), (False, 'inpool')):
            for b in BINS:
                for mg, sel in (('m<6', d['hit_matched'] < 6), ('m>=6', d['hit_matched'] >= 6)):
                    e = d[(d['hit_libonly'] == lo_flag) & (d['hit_cos'].map(cos_bin) == b) & sel]
                    if len(e):
                        h[f'{lo_name}|{b}|{mg}'] = {'n': len(e), 'answer': int(e['hit_is_truth'].sum()),
                                                    'decoy': int((~e['hit_is_truth']).sum()),
                                                    'ranker_top1': int(e['hit_is_top1'].sum()),
                                                    'answer_and_top1': int((e['hit_is_truth'] & e['hit_is_top1']).sum())}
        hits[c] = h
    out['best_hit'] = hits
    out['best_hit_checks'] = {'first0_missing_from_rows': int(by['first0_missing'].sum()),
                              'mols_with_prefix': int((by['n_first'] > 0).sum()),
                              'hit_equals_first0': int(by['hit_in_first'].sum()),
                              'by_class': {c: {'mols_with_prefix': int(((by['cname'] == c) & (by['n_first'] > 0)).sum()),
                                               'mols_with_unscored_prefix': int(((by['cname'] == c)
                                                                                 & (by['n_first_unscored'] > 0)).sum()),
                                               'unscored_prefix_is_truth': int(((by['cname'] == c)
                                                                                & by['first_unscored_is_truth']).sum())}
                                           for c in classes}}

    # 4a. library-only identities with lib_cos >= 0.8: share that are the answer
    lo = {}
    for c in classes:
        tot = {}
        for r in recs:
            if r['cname'] != c:
                continue
            for b, (n, k) in r['libonly_idents'].items():
                t = tot.setdefault(b, [0, 0])
                t[0] += n
                t[1] += k
        ge = [tot.get(b, [0, 0]) for b in BINS[:4]]
        n_ge, k_ge = sum(x[0] for x in ge), sum(x[1] for x in ge)
        lo[c] = {'by_bin': {b: {'n': tot.get(b, [0, 0])[0], 'truths': tot.get(b, [0, 0])[1]} for b in BINS},
                 'ge0.8': {'n': n_ge, 'truths': k_ge, 'share_truth': k_ge / n_ge if n_ge else None}}
    out['libonly_identities'] = lo

    # 2. rules
    cls_of = {r['key']: r['cname'] for r in recs}
    cluster = {r['key']: r['cluster'] for r in recs}
    base = {r['key']: r['rr']['none'] for r in recs}
    out['none'] = {'by_class': {c: float(np.mean([v for k, v in base.items() if cls_of[k] == c])) for c in classes},
                   'v32': weighted_score(base, cls_of, W_V32)}
    hit_info = {r['key']: r for r in recs}
    rules = {}
    for name in rule_names():
        alt = {r['key']: r['rr'][name] for r in recs}
        res = {'v32': weighted_score(alt, cls_of, W_V32),
               'v32_delta': class_weighted_bootstrap(base, alt, cls_of, W_V32, n=n_boot, clusters=cluster),
               'by_class': {}}
        for c in classes:
            keys = [k for k in alt if cls_of[k] == c]
            changed = [k for k in keys if alt[k] != base[k]]
            if name.startswith('force'):
                parts = name.split('_')
                t, m, v = float(parts[1][1:]), float(parts[2][1:]), parts[3]
                act = [k for k in keys if forced_first(_hit_tuple(hit_info[k]), t, m, v == 'libonly')]
                right = sum(hit_info[k]['hit_is_truth'] for k in act)
            else:
                act, right = changed, sum(alt[k] == 1.0 for k in changed)
            res['by_class'][c] = {'mrr': float(np.mean([alt[k] for k in keys])), 'activations': len(act),
                                  'right': int(right), 'wrong': int(len(act) - right), 'changed': len(changed),
                                  'up': sum(alt[k] > base[k] for k in keys), 'down': sum(alt[k] < base[k] for k in keys),
                                  'delta': paired_bootstrap({k: base[k] for k in keys}, {k: alt[k] for k in keys},
                                                            n=n_boot, clusters=cluster)}
        rules[name] = res
    out['rules'] = rules
    return out


def _hit_tuple(r):
    return ('h', r['hit_cos'], r['hit_matched'], r['hit_libonly']) if r['hit_cos'] > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--topn', nargs='+', required=True)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    df, firsts = load(a.scores, a.topn)
    print(f'{len(df)} rows', flush=True)
    recs = []
    for (fam, seed, mid), g in df.groupby(['variant', 'seed', 'molecule_id'], sort=False):
        key = f'{fam}:{seed}:{mid}'
        recs.append(molecule_record(key, g, firsts.get(key, [])))
    print(f'{len(recs)} molecules', flush=True)
    res = summarise(recs, a.n_boot)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print_report(res)
    print(f'-> {out}')


def print_report(res):
    print('\n## truth status (production order, no prefix)')
    print('| class | status | n | share | MRR | hit@1 | cos p50 | share cos>=0.98 |')
    for c, d in res['truth_status'].items():
        for s in ('pool', 'lib_only', 'generated', 'absent'):
            e = d[s]
            if e['n']:
                print(f'| {c} | {s} | {e["n"]} | {e["share"]:.3f} | {e["mrr"]:.4f} | {e["hit1"]:.4f} | '
                      f'{e.get("cos_p50", float("nan")):.3f} | {e.get("share_cos_ge098", float("nan")):.3f} |')
    print('\n## library-only identities, lib_cos >= 0.8: truths / all')
    for c, d in res['libonly_identities'].items():
        print(f'{c}: {d["ge0.8"]["truths"]} / {d["ge0.8"]["n"]}  by bin ' +
              ', '.join(f'{b} {x["truths"]}/{x["n"]}' for b, x in d['by_bin'].items()))
    print('\n## best library hit: answer / n (ranker top1)')
    for c, h in res['best_hit'].items():
        print(c, '; '.join(f'{k} {v["answer"]}/{v["n"]} (top1 {v["ranker_top1"]})' for k, v in h.items()))
    print('checks', res['best_hit_checks'])
    print('\n## winner when the truth loses')
    for c, w in res['winner_when_truth_loses'].items():
        print(c, w)
    print(f'\n## rules vs none (v3.2 none = {res["none"]["v32"]:.4f})')
    print('| rule | v3.2 Δ [IC95] | ' + ' | '.join(res['classes']) + ' |')
    for name, r in res['rules'].items():
        x = r['v32_delta']
        cells = []
        for c in res['classes']:
            e = r['by_class'][c]
            cells.append(f'{e["delta"]["diff"]:+.4f} [{e["delta"]["lo"]:+.4f},{e["delta"]["hi"]:+.4f}] '
                         f'a{e["activations"]} r{e["right"]} w{e["wrong"]}')
        print(f'| {name} | {x["diff"]:+.4f} [{x["lo"]:+.4f}, {x["hi"]:+.4f}] | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
