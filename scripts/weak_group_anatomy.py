"""Anatomy of the "weak group" (no library hit, positive-only spectra) on the production ranker's out-of-fold lists.

Reads the out-of-fold scores (scripts/ltr_union_cv.py --dump-scores, e.g. runs/2250563/oof.parquet) and, per export
(variant=topn dir), molecules.parquet (n_first = library hits with lib_cos >= tau = 0.8, the kernel's `first`, which
is what the partition diagnostic 'no_lib_hit' tests; lib_cos_max as a cross-check) and spectra.parquet (ionization
mode, adduct, collision energies of the query spectra).

Per molecule: production list = scored rows by out-of-fold score, first 60 rows, identity-deduplicated, cut at 25
(no library prefix, as ltr_union_cv's cv_none and the pfxnone production model). Strata = {lib hit, no hit} x {pos
only, neg only, both}. Truth anatomy: r1, r2_5, r6_25, scored_gt25 (truth among the scored rows but not in the
list), absent (not among the scored rows: never retrieved, or dropped before scoring; the OOF cannot tell which).

Reports per class and for the v3.2 mix (W_V32): stratum shares and MRR, the anatomy, the MRR of the reversed top 25,
spectra / ICEBERG ([M+H]+ with a collision energy) / feature coverage per stratum, the predicted leaderboard
contribution of each stratum (sum_k w_k * share_k * MRR_k) with a cluster bootstrap (cluster = truth identity), and
oracle upper bounds in v3.2 points.

  weak_group_anatomy.py --scores runs/2250563/oof.parquet --topn v2h=runs/2248731/topn v31=runs/2248346/topn \
      --out reports/lessons/weak_group_anatomy_<job>.json
Read-only on its inputs; refuses to overwrite --out."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.validation import paired_bootstrap  # noqa: E402

K = 25
SHORTLIST = 60
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
KEYS = ['variant', 'seed', 'molecule_id']
MODES = ('pos', 'neg', 'both')
STRATA = [f'{h}_{m}' for h in ('hit', 'nohit') for m in MODES]
BUCKETS = ('r1', 'r2_5', 'r6_25', 'scored_gt25', 'absent')
FEATS = {'enc': 'enc_cos', 'fs': 'fs_score', 'analog': 'analog_score', 'nb': 'nb_tani_max', 'lib': 'lib_cos'}
MH = '[M+H]+'


# ---------------------------------------------------------------- pure functions (tests/test_weak_group_anatomy.py)

def mode_stratum(modes) -> str:
    m = {str(x).lower() for x in modes}
    pos, neg = 'positive' in m, 'negative' in m
    return 'both' if pos and neg else 'pos' if pos else 'neg' if neg else 'none'


def production_list(idents, scores, k: int = K, shortlist: int = SHORTLIST) -> list:
    """The submitted list: rows by descending score (stable), first `shortlist` rows, identities deduplicated, None
    dropped, cut at k (ltr_offline_cv.list_rr without a prefix)."""
    order = np.argsort(-np.asarray(scores, float), kind='stable')[:shortlist]
    out, seen = [], set()
    for i in order:
        x = idents[i]
        if x is None or x in seen:
            continue
        seen.add(x)
        out.append(x)
        if len(out) == k:
            break
    return out


def rr_in(lst, truth) -> float:
    if truth is None:
        return 0.0
    for p, x in enumerate(lst, 1):
        if x == truth:
            return 1.0 / p
    return 0.0


def reversed_rr(lst, truth) -> float:
    """rr of the same list in reverse order (the public 'rank 1 or nothing' check)."""
    return rr_in(list(reversed(lst)), truth)


def bucket(rr: float, in_rows: bool) -> str:
    if rr >= 1.0:
        return 'r1'
    if rr >= 0.2:
        return 'r2_5'
    if rr > 0:
        return 'r6_25'
    return 'scored_gt25' if in_rows else 'absent'


def spectra_summary(g: pd.DataFrame) -> dict:
    """Query spectra of one molecule: mode stratum, counts, distinct finite collision energies, [M+H]+ present and
    [M+H]+ with a positive collision energy (what ICEBERG needs to score)."""
    modes = g['ionization_mode'].astype(str).str.lower().tolist()
    ces, mh, mh_ce = set(), False, False
    for a, ce in zip(g['adduct'].tolist(), g['collision_energy_ev'].tolist()):
        vals = [float(c) for c in (np.ravel(ce) if ce is not None else []) if c is not None and np.isfinite(c)]
        ces.update(vals)
        if a == MH:
            mh = True
            mh_ce = mh_ce or any(c > 0 for c in vals)
    return {'mode': mode_stratum(modes), 'n_spec': len(g), 'n_pos': modes.count('positive'),
            'n_neg': modes.count('negative'), 'n_ce': len(ces), 'has_mh': mh, 'has_mh_ce': mh_ce,
            'n_adducts': int(g['adduct'].nunique())}


def adduct_pattern(adducts) -> str:
    """Sorted distinct adducts of a molecule's spectra joined by '|' (missing adducts as '?')."""
    return '|'.join(sorted({a if isinstance(a, str) else '?' for a in adducts}))


def split_table(rec: pd.DataFrame, col: str, weights: dict, top: int = 8) -> dict:
    """Inside `rec` (one stratum), per value of `col` (the `top` most frequent under the weights): its weighted share,
    n, MRR, hit@1 share and absent share, each class weighted by weights[c] * (its molecules with that value / its
    molecules in rec)."""
    n_c = rec.groupby('cname').size()
    vals = rec[col].value_counts().index.tolist()
    out = {}
    for v in vals:
        e = rec[rec[col] == v]
        ws, agg = 0.0, {'mrr': 0.0, 'r1': 0.0, 'absent': 0.0}
        for c, w in weights.items():
            x = e[e['cname'] == c]
            if not len(x):
                continue
            wc = w * len(x) / n_c[c]
            ws += wc
            agg['mrr'] += wc * x['rr'].mean()
            agg['r1'] += wc * (x['bucket'] == 'r1').mean()
            agg['absent'] += wc * (x['bucket'] == 'absent').mean()
        if ws:
            out[str(v)] = {'n': int(e['cname'].isin(list(weights)).sum()), 'wshare': ws / sum(weights.values()),
                           **{k: a / ws for k, a in agg.items()}}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]['wshare'])[:top])


def stratum_contribution(rr: dict, cls_of: dict, mask: dict, weights: dict) -> float:
    """sum_k w_k * mean over class k of rr * [in stratum]: the stratum's share of the weighted score."""
    return weighted_score({k: v if mask.get(k) else 0.0 for k, v in rr.items()}, cls_of, weights)


# ---------------------------------------------------------------- data

def load(scores: str, topn: dict):
    have = set(pq.read_schema(scores).names)
    cols = KEYS + ['cname', 'ident', 'truth', 'cv'] + [c for c in list(FEATS.values()) + ['is_generated'] if c in have]
    df = pd.read_parquet(scores, columns=cols)
    mols, specs = [], []
    for v, d in topn.items():
        m = pd.read_parquet(Path(d) / 'molecules.parquet', columns=['seed', 'molecule_id', 'n_first', 'lib_cos_max',
                                                                    'n_cands'])
        m['variant'] = v
        mols.append(m)
        s = pd.read_parquet(Path(d) / 'spectra.parquet', columns=['seed', 'molecule_id', 'ionization_mode', 'adduct',
                                                                  'collision_energy_ev'])
        s['variant'] = v
        specs.append(s)
    return df, pd.concat(mols, ignore_index=True), pd.concat(specs, ignore_index=True)


def records(df, mols, specs) -> pd.DataFrame:
    sp = {(v, int(s), str(m)): spectra_summary(g) for (v, s, m), g in specs.groupby(KEYS, sort=False)}
    adducts = {(v, int(s), str(m)): adduct_pattern(g['adduct']) for (v, s, m), g in specs.groupby(KEYS, sort=False)}
    mo = {(v, int(s), str(m)): (int(n), float(c), int(nc)) for v, s, m, n, c, nc in
          mols[KEYS + ['n_first', 'lib_cos_max', 'n_cands']].itertuples(index=False)}
    out = []
    for (v, s, mid), g in df.groupby(KEYS, sort=False):
        key = (v, int(s), str(mid))
        ids = [x if isinstance(x, str) else None for x in g['ident'].tolist()]
        t = g['truth'].iat[0]
        truth = t if isinstance(t, str) else None
        cv = g['cv'].to_numpy(float)
        lst = production_list(ids, cv)
        rr = rr_in(lst, truth)
        in_rows = truth is not None and truth in set(ids)
        n_first, lcm, n_cands = mo.get(key, (0, 0.0, 0))
        r = {'key': ':'.join(map(str, key)), 'cname': g['cname'].iat[0], 'cluster': truth or ':'.join(map(str, key)),
             'has_truth': truth is not None, 'lib_hit': n_first > 0, 'lib_cos_max': lcm, 'n_rows': len(g),
             'n_cands': n_cands, 'rr': rr, 'rev_rr': reversed_rr(lst, truth),
             'rev_tail_rr': rr_in(lst[:1] + list(reversed(lst[1:])), truth), 'list_len': len(lst),
             'bucket': bucket(rr, in_rows), **sp.get(key, spectra_summary(specs.iloc[:0])),
             'adducts': adducts.get(key, '')}
        if in_rows and rr == 0.0:   # deduplicated rank over all scored rows
            seen, pos = set(), 0
            for i in np.argsort(-cv, kind='stable'):
                if ids[i] is None or ids[i] in seen:
                    continue
                seen.add(ids[i])
                pos += 1
                if ids[i] == truth:
                    break
            r['full_rank'] = pos
        for name, c in FEATS.items():
            if c in g:
                x = g[c].to_numpy(float)
                r[f'feat_{name}'] = float(np.mean(np.isfinite(x) & (x != 0)))
        if 'is_generated' in g and in_rows:
            sel = np.array([i == truth for i in ids])
            r['truth_gen'] = bool(np.nan_to_num(g['is_generated'].to_numpy(float)[sel]).min() > 0)
        out.append(r)
    rec = pd.DataFrame(out)
    rec['stratum'] = np.where(rec['lib_hit'], 'hit_', 'nohit_') + rec['mode']
    return rec


# ---------------------------------------------------------------- summaries

def _ci_mean(vals: dict, cluster: dict, n_boot: int) -> dict:
    b = paired_bootstrap({k: 0.0 for k in vals}, vals, n=n_boot, clusters=cluster)
    return {'mean': b['diff'], 'lo': b['lo'], 'hi': b['hi']}


def summarise(rec: pd.DataFrame, n_boot: int) -> dict:
    classes = sorted(rec['cname'].unique())
    rr = dict(zip(rec['key'], rec['rr']))
    cls_of = dict(zip(rec['key'], rec['cname']))
    cluster = dict(zip(rec['key'], rec['cluster']))
    wsum = sum(W_V32.values())
    res = {'n': len(rec), 'classes': classes, 'weights_v32': W_V32,
           'checks': {'no_truth_ident': int((~rec['has_truth']).sum()),
                      'libhit_vs_cosmax_disagree': int((rec['lib_hit'] != (rec['lib_cos_max'] >= 0.8)).sum()),
                      'mode_none': int((rec['mode'] == 'none').sum()),
                      'n_cands_at_1200': int((rec['n_cands'] >= 1200).sum()),
                      'mrr_by_class': rec.groupby('cname')['rr'].mean().round(4).to_dict()},
           'v32_total': weighted_score(rr, cls_of, W_V32)}

    # 1. shares and MRR per class x stratum, and the v3.2 mix
    strata = {}
    for c in classes:
        d = rec[rec['cname'] == c]
        strata[c] = {}
        for s in STRATA:
            e = d[d['stratum'] == s]
            row = {'n': len(e), 'share': len(e) / len(d)}
            if len(e):
                row['mrr'] = _ci_mean(dict(zip(e['key'], e['rr'])), cluster, n_boot)
            strata[c][s] = row
    res['strata'] = strata
    mix = {}
    for s in STRATA:
        mask = dict(zip(rec['key'], rec['stratum'] == s))
        share = sum(W_V32[c] * strata[c][s]['share'] for c in W_V32) / wsum
        contrib = class_weighted_bootstrap({k: 0.0 for k in rr}, {k: v if mask[k] else 0.0 for k, v in rr.items()},
                                           cls_of, W_V32, n=n_boot, clusters=cluster)
        wshare = sum(W_V32[c] * strata[c][s]['share'] for c in W_V32)
        mix[s] = {'share': share, 'contribution': contrib, 'mrr': contrib['diff'] / wshare if wshare else None,
                  'class_mix': {c: W_V32[c] * strata[c][s]['share'] / wshare if wshare else None for c in W_V32},
                  'class_contribution': {c: W_V32[c] * strata[c][s]['share'] * strata[c][s].get('mrr', {}).get('mean', 0.0)
                                         for c in W_V32}}
    res['v32_strata'] = mix

    # 2-3. anatomy and coverage per class x stratum (+ v3.2 mix)
    anat = {}
    num_cols = ['n_spec', 'n_pos', 'n_neg', 'n_ce', 'n_adducts', 'has_mh', 'has_mh_ce', 'n_rows', 'list_len'] + \
        [c for c in rec.columns if c.startswith('feat_')]
    for c in classes:
        anat[c] = {}
        for s in STRATA:
            e = rec[(rec['cname'] == c) & (rec['stratum'] == s)]
            if not len(e):
                continue
            row = {'n': len(e), 'buckets': {b: float((e['bucket'] == b).mean()) for b in BUCKETS},
                   'mrr': float(e['rr'].mean()), 'rev_mrr': float(e['rev_rr'].mean()),
                   'rev_tail_mrr': float(e['rev_tail_rr'].mean()),
                   'mrr_r1': float((e['rr'] * (e['bucket'] == 'r1')).mean()),
                   'mrr_r2_5': float((e['rr'] * (e['bucket'] == 'r2_5')).mean()),
                   'mrr_r6_25': float((e['rr'] * (e['bucket'] == 'r6_25')).mean()),
                   'coverage': {k: float(e[k].astype(float).mean()) for k in num_cols if k in e}}
            g = e[e['bucket'] == 'scored_gt25']
            if len(g) and 'full_rank' in g:
                row['scored_gt25_rank_q'] = {str(q): float(g['full_rank'].quantile(q)) for q in (0.25, 0.5, 0.75)}
            if 'truth_gen' in e:
                t = e['truth_gen'].dropna()
                row['truth_generated_share'] = float(t.astype(float).mean()) if len(t) else None
            anat[c][s] = row
    res['anatomy'] = anat
    anat_mix = {}
    for s in STRATA:
        ws = {c: W_V32[c] * strata[c][s]['share'] for c in W_V32 if c in anat and s in anat[c]}
        tot = sum(ws.values())
        if not tot:
            continue
        avg = lambda f: sum(ws[c] * f(anat[c][s]) for c in ws) / tot  # noqa: E731
        anat_mix[s] = {'buckets': {b: avg(lambda a: a['buckets'][b]) for b in BUCKETS},
                       **{k: avg(lambda a: a[k]) for k in ('mrr', 'rev_mrr', 'rev_tail_mrr', 'mrr_r1', 'mrr_r2_5',
                                                           'mrr_r6_25')},
                       'coverage': {k: avg(lambda a: a['coverage'].get(k, np.nan)) for k in num_cols}}
    res['anatomy_v32'] = anat_mix
    for s in STRATA:   # the reversed top 25 as a contribution, comparable to the public 0.127 -> 0.006
        ws = sum(W_V32[c] * strata[c][s]['share'] for c in W_V32)
        if s in anat_mix:
            anat_mix[s]['rev_contribution'] = anat_mix[s]['rev_mrr'] * ws
    rec = rec.assign(multi_spec=np.where(rec['n_spec'] >= 2, '2+', '1'),
                     mh=np.where(rec['has_mh_ce'], 'MH+CE', np.where(rec['has_mh'], 'MH no CE', 'no MH')))
    res['splits'] = {s: {col: split_table(rec[rec['stratum'] == s], col, W_V32)
                         for col in ('mh', 'multi_spec', 'adducts')} for s in ('nohit_pos', 'nohit_both', 'nohit_neg')}

    # 4. the weak group's predicted leaderboard contribution and what would explain 0.080
    s = 'nohit_pos'
    pred = mix[s]['contribution']['diff']
    res['weak_pred'] = {'contribution': mix[s]['contribution'], 'v32_total': res['v32_total'],
                        'scaled_to_0353': pred * 0.353 / res['v32_total'] if res['v32_total'] else None,
                        'measured': 0.080, 'by_class': mix[s]['class_contribution'],
                        # MRR each class would need in the stratum (others unchanged) to bring the prediction to 0.080
                        'mrr_needed_for_0080': {c: (strata[c][s].get('mrr', {}).get('mean', 0.0)
                                                    - (pred - 0.080) / (W_V32[c] * strata[c][s]['share']))
                                                if strata[c][s]['share'] else None for c in W_V32},
                        # share of the stratum each class would need (others' shares unchanged, its MRR unchanged)
                        'share_needed_for_0080': {c: (strata[c][s]['share'] - (pred - 0.080)
                                                      / (W_V32[c] * strata[c][s]['mrr']['mean']))
                                                  if strata[c][s]['share'] and strata[c][s]['mrr']['mean'] else None
                                                  for c in W_V32}}

    # 5. oracles in v3.2 points, per no-hit stratum
    orc = {}
    bk = dict(zip(rec['key'], rec['bucket']))
    st = dict(zip(rec['key'], rec['stratum']))
    for s in ('nohit_pos', 'nohit_both', 'nohit_neg'):
        orc[s] = {}
        for name, hit in (('r2_5_to_1', {'r2_5'}), ('r6_25_to_1', {'r6_25'}), ('top25_to_1', {'r2_5', 'r6_25'}),
                          ('scored_gt25_to_1', {'scored_gt25'}), ('absent_to_1', {'absent'}),
                          ('scored_gt25_to_2', {'scored_gt25'})):
            val = 0.5 if name.endswith('_to_2') else 1.0
            alt = {k: (max(v, val) if st[k] == s and bk[k] in hit and cls_of[k] in W_V32 else v) for k, v in rr.items()}
            orc[s][name] = class_weighted_bootstrap(rr, alt, cls_of, W_V32, n=n_boot, clusters=cluster)
        # mode coverage: each class's single-mode questions of the stratum scored like its no-hit dual-mode ones
        if s != 'nohit_both':
            orc[s]['as_if_both_modes'] = sum(W_V32[c] * strata[c][s]['share'] *
                                             (strata[c]['nohit_both'].get('mrr', {}).get('mean', 0.0)
                                              - strata[c][s].get('mrr', {}).get('mean', 0.0))
                                             for c in W_V32 if strata[c][s]['n'] and strata[c]['nohit_both']['n'])
    res['oracles_v32'] = orc
    return res


def print_report(res):
    print(f"\nchecks {json.dumps(res['checks'])}\nv3.2 total {res['v32_total']:.4f}")
    print('\n## 1. share | MRR per class x stratum')
    print('| class | ' + ' | '.join(STRATA) + ' |\n|---' * (len(STRATA) + 1) + '|')
    for c, d in res['strata'].items():
        cells = [f"{d[s]['share']:.3f} / {d[s]['mrr']['mean']:.3f}" if d[s]['n'] else '0' for s in STRATA]
        print(f'| {c} | ' + ' | '.join(cells) + ' |')
    print('| v3.2 | ' + ' | '.join(f"{res['v32_strata'][s]['share']:.3f} / {res['v32_strata'][s]['mrr'] or 0:.3f}"
                                    for s in STRATA) + ' |')
    print('\n## v3.2 contribution per stratum [IC95]')
    for s in STRATA:
        x = res['v32_strata'][s]['contribution']
        print(f"| {s} | {x['diff']:.4f} [{x['lo']:.4f}, {x['hi']:.4f}] | mix "
              + ', '.join(f'{c} {v:.2f}' for c, v in res['v32_strata'][s]['class_mix'].items() if v is not None) + ' |')
    print('\n## 2-3. anatomy (share r1 / r2-5 / r6-25 / scored>25 / absent; MRR; reversed MRR; reversed tail)')
    for s in STRATA:
        print(f'\n### {s}\n| class | n | r1 | r2-5 | r6-25 | >25 | absent | MRR | rev | rev tail | n_spec | n_ce | '
              'MH+CE | enc | fs | analog | truth gen | rank>25 p50 |\n' + '|---' * 18 + '|')
        rows = [(c, res['anatomy'][c][s]) for c in res['anatomy'] if s in res['anatomy'][c]]
        if s in res['anatomy_v32']:
            rows.append(('v3.2', {**res['anatomy_v32'][s], 'n': ''}))
        for c, a in rows:
            b, cv = a['buckets'], a['coverage']
            print(f"| {c} | {a['n']} | " + ' | '.join(f'{b[x]:.3f}' for x in BUCKETS)
                  + f" | {a['mrr']:.3f} | {a['rev_mrr']:.3f} | {a['rev_tail_mrr']:.3f} | {cv['n_spec']:.2f} | "
                  f"{cv['n_ce']:.2f} | {cv['has_mh_ce']:.2f} | {cv.get('feat_enc', np.nan):.2f} | "
                  f"{cv.get('feat_fs', np.nan):.2f} | {cv.get('feat_analog', np.nan):.2f} | "
                  f"{a.get('truth_generated_share') or float('nan'):.2f} | "
                  f"{a.get('scored_gt25_rank_q', {}).get('0.5', float('nan')):.0f} |")
    print('\n## reversed top 25 as a v3.2 contribution')
    for s, a in res['anatomy_v32'].items():
        print(f"| {s} | rev {a.get('rev_contribution', float('nan')):.4f} | base {res['v32_strata'][s]['contribution']['diff']:.4f} |")
    print('\n## splits inside the no-hit strata (v3.2-weighted share, n, MRR, r1, absent)')
    for s, d in res['splits'].items():
        for col, t in d.items():
            for v, x in t.items():
                print(f"| {s} | {col} | {v} | {x['wshare']:.3f} | {x['n']} | {x['mrr']:.3f} | {x['r1']:.3f} | "
                      f"{x['absent']:.3f} |")
    w = res['weak_pred']
    x = w['contribution']
    print(f"\n## 4. weak group predicted {x['diff']:.4f} [{x['lo']:.4f}, {x['hi']:.4f}]; scaled to 0.353 "
          f"{w['scaled_to_0353']:.4f}; measured 0.080")
    for c in W_V32:
        print(f"| {c} | contrib {w['by_class'][c]:.4f} | MRR needed {w['mrr_needed_for_0080'][c]} | "
              f"share needed {w['share_needed_for_0080'][c]} |")
    print('\n## 5. oracles (v3.2 points)')
    for s, d in res['oracles_v32'].items():
        for name, v in d.items():
            print(f'| {s} | {name} | ' + (f"{v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" if isinstance(v, dict)
                                          else f'{v:+.4f}') + ' |')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--topn', nargs='+', required=True, help='variant=export dir (molecules / spectra parquet)')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rec-out', default=None, help='parquet of the per-molecule records')
    a = ap.parse_args()
    out = Path(a.out)
    for p in (out, Path(a.rec_out) if a.rec_out else None):
        if p is not None and p.exists():
            sys.exit(f'{p} exists; refusing to overwrite')
    df, mols, specs = load(a.scores, dict(s.split('=', 1) for s in a.topn))
    print(f'{len(df):,} rows, {len(mols)} molecules, {len(specs)} spectra', flush=True)
    rec = records(df, mols, specs)
    del df
    print(f'{len(rec)} molecule records', flush=True)
    res = summarise(rec, a.n_boot)
    res['args'] = vars(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    if a.rec_out:
        rec.to_parquet(a.rec_out, index=False)
    print_report(res)
    print(f'-> {out}')


if __name__ == '__main__':
    main()
