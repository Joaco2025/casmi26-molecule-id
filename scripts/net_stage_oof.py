"""Harness check of the leader-safe test-test network post-process (casmi.net_stage) on the production out-of-fold
lists: is it harmless, and does it gain anything?

Base lists: the production ranker out of fold (ltr_union_cv.py --dump-scores parquet, runs/2250563/oof.parquet), one
row per identity (its best row), the top 25 by cv, exactly as scripts/slate_slots.py builds its base order. Each
holdout (variant, seed) is one "test set" for the network: its queries (data/artifacts/holdout_<variant>_s<seed>/
queries.parquet) are the test spectra; the train-library anchors come from our SpectralLibrary with the UNION of the
holdout's hidden library rows and hidden identities removed (in the real test no test structure has train spectra,
except class-1-like ones).

Arms (lineage constants, no tuning; only lam 0.35 vs 0.2):
  dl1        anchors + edit-mass rule + 2 steps, lam 0.35 (the lineage D-L1, rank 1 locked to the input)
  dl1_l020   the same with lam 0.2
  noanchor   no anchors, edit-mass rule + 2 steps, lam 0.35
  n1c        plain N-1c: no anchors, no mass rule, 1 step, lam 0.35 (rank 1 locked)

Reports per class n, base MRR, and per arm the paired delta per class and for the v3.2 weighted estimate (95 % cluster
bootstrap, clusters = truth identity), molecules with >= 1 edge / anchor, lists changed, and leak checks (questions of
the same holdout sharing a truth, edges between them, anchors equal to the question's own truth).

  net_stage_oof.py --scores runs/2250563/oof.parquet --library data/artifacts/library --out runs/<job>/net_oof.json"""
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi import net_stage as ns  # noqa: E402
from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402

KEYS = ['variant', 'seed', 'molecule_id']
MAX_OUT = 25
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
GUARD = ('v31:c1', 'v2h:c2', 'v2h:c1')      # c1 (both panels) and c2 popular
ARMS = {'dl1': dict(anchors=True, lam=0.35, steps=2, mass=True),
        'dl1_l020': dict(anchors=True, lam=0.20, steps=2, mass=True),
        'noanchor': dict(anchors=False, lam=0.35, steps=2, mass=True),
        'n1c': dict(anchors=False, lam=0.35, steps=1, mass=False)}


# ---------------------------------------------------------------- pure helpers

def top_lists(df: pd.DataFrame, k: int = MAX_OUT) -> dict:
    """{(variant, seed, mid): (smiles list, ident list, truth, cname)}: one row per identity (best cv), top k."""
    d = df[df['ident'].notna()].sort_values(KEYS + ['cv'], ascending=[True, True, True, False], kind='stable')
    d = d.drop_duplicates(KEYS + ['ident']).groupby(KEYS, sort=False).head(k)
    out = {}
    for key, g in d.groupby(KEYS, sort=False):
        out[key] = (g['smiles'].tolist(), g['ident'].tolist(), g['truth'].iat[0], g['cname'].iat[0])
    return out


def rr_of(order_smiles, smi2id: dict, truth) -> float:
    for pos, s in enumerate(order_smiles[:MAX_OUT], start=1):
        if smi2id[s] == truth:
            return 1.0 / pos
    return 0.0


def holdout_exclusions(path) -> tuple:
    ex = json.loads((Path(path) / 'exclusions.json').read_text())
    rows = sorted({int(x) for v in ex['rows'].values() for x in v})
    idents = {x for v in ex.get('lib_ik', {}).values() for x in v}
    return np.asarray(rows, np.int64), idents


# ---------------------------------------------------------------- one holdout

_LIB = {}


def run_holdout(job):
    (variant, seed), items, hold_dir, lib_dir = job
    from casmi.library import SpectralLibrary
    if 'lib' not in _LIB:
        _LIB['lib'] = SpectralLibrary.load(lib_dir, mmap=True)
    lib = _LIB['lib']
    t0 = time.time()
    lists = {mid: v[0] for mid, v in items.items()}
    queries = pd.read_parquet(Path(hold_dir) / 'queries.parquet')
    missing = set(lists) - set(queries['molecule_id'].astype(str))
    spectra = ns.build_spectra(queries, set(lists))
    graph = ns.spectral_graph(spectra)
    t_graph = time.time() - t0
    rows, idents = holdout_exclusions(hold_dir)
    t = time.time()
    index = ns.library_index(lib, exclude_rows=rows, exclude_idents=idents)
    t_index = time.time() - t
    t = time.time()
    anchors = ns.library_edges(spectra, index['spectra'])
    t_anchor = time.time() - t
    res = {'variant': variant, 'seed': int(seed), 'molecules': len(lists), 'missing_spectra': len(missing),
           'with_spectra': len(spectra), 'excluded_rows': int(rows.size), 'excluded_idents': len(idents),
           'library_groups': index['groups'], 't_graph': t_graph, 't_index': t_index, 't_anchor': t_anchor,
           'arms': {}, 'rr': {}}
    smi2id = {mid: dict(zip(v[0], v[1])) for mid, v in items.items()}
    truth = {mid: v[2] for mid, v in items.items()}
    res['rr']['base'] = {mid: rr_of(lists[mid], smi2id[mid], truth[mid]) for mid in lists}
    changed = {}
    for arm, c in ARMS.items():
        t = time.time()
        out, st = ns.rerank_network(lists, spectra, index if c['anchors'] else None, lam=c['lam'], steps=c['steps'],
                                    mass=c['mass'], graph=graph, anchors=anchors if c['anchors'] else None)
        st['seconds'] = time.time() - t
        res['arms'][arm] = st
        res['rr'][arm] = {mid: rr_of(out[mid], smi2id[mid], truth[mid]) for mid in lists}
        changed[arm] = {mid: out[mid] != lists[mid] for mid in lists}
    g, _, _ = graph
    edge_of = {mid: bool(g.get(mid)) for mid in lists}
    anc = anchors[0]
    anchor_of = {mid: bool(anc.get(mid)) for mid in lists}
    # leak checks
    tcount = pd.Series(list(truth.values())).value_counts()
    same_truth_q = sum(int(tcount[t] > 1) for t in truth.values())
    same_truth_edges = sum(1 for a, nb in g.items() for b, _ in nb if a < b and a in truth and b in truth
                           and truth[a] == truth[b])
    anchor_is_truth = {mid: any(e[0] == truth[mid] for e in anc.get(mid, [])) for mid in lists}
    res.update(same_truth_questions=same_truth_q, same_truth_edges=same_truth_edges,
               per_mol={mid: dict(edge=edge_of[mid], anchor=anchor_of[mid], anchor_is_truth=anchor_is_truth[mid],
                                  cname=items[mid][3], truth=truth[mid],
                                  **{f'chg_{a}': changed[a][mid] for a in ARMS})
                        for mid in lists},
               seconds=time.time() - t0)
    print(f'{variant} s{seed}: {len(lists)} molecules, edges {res["arms"]["dl1"]["edges"]}, with_edges '
          f'{res["arms"]["dl1"]["with_edges"]}, with_anchors {res["arms"]["dl1"]["with_anchors"]}, changed '
          + ' '.join(f'{a}={res["arms"][a]["lists_changed"]}' for a in ARMS)
          + f', graph {t_graph:.0f}s index {t_index:.0f}s anchors {t_anchor:.0f}s', flush=True)
    return res


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--holdouts', default='data/artifacts', help='dir with holdout_<variant>_s<seed>/')
    ap.add_argument('--variants', nargs='+', default=['v31', 'v2h'])
    ap.add_argument('--procs', type=int, default=5)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    df = pd.read_parquet(a.scores, columns=KEYS + ['cname', 'ident', 'smiles', 'truth', 'cv'])
    df = df[df['variant'].isin(a.variants)]
    df['molecule_id'] = df['molecule_id'].astype(str)
    lists = top_lists(df)
    del df
    jobs = {}
    for (v, s, mid), item in lists.items():
        jobs.setdefault((v, s), {})[mid] = item
    work = [((v, s), items, Path(a.holdouts) / f'holdout_{v}_s{s}', a.library) for (v, s), items in sorted(jobs.items())]
    print(f'{len(lists)} molecules in {len(work)} holdouts', flush=True)
    with get_context('fork').Pool(a.procs) as pool:
        results = pool.map(run_holdout, work, chunksize=1)

    rr, cls_of, cluster, per = {}, {}, {}, {}
    for r in results:
        for arm, d in r['rr'].items():
            for mid, x in d.items():
                rr.setdefault(arm, {})[f'{r["variant"]}:{r["seed"]}:{mid}'] = x
        for mid, p in r['per_mol'].items():
            key = f'{r["variant"]}:{r["seed"]}:{mid}'
            cls_of[key] = p['cname']
            cluster[key] = p['truth'] if isinstance(p['truth'], str) else key
            per[key] = p
    classes = sorted(set(cls_of.values()))
    rep = {'args': vars(a), 'arms': ARMS, 'weights_v32': W_V32, 'guard': GUARD, 'classes': {}, 'results': {},
           'holdouts': [{k: v for k, v in r.items() if k not in ('rr', 'per_mol')} for r in results]}
    print('\n| class | n | base MRR | >=1 edge | >=1 anchor | anchor = own truth | '
          + ' | '.join(f'changed {x}' for x in ARMS) + ' |\n' + '|---' * (6 + len(ARMS)) + '|')
    for c in classes:
        ks = [k for k in cls_of if cls_of[k] == c]
        x = {'n': len(ks), 'mrr': float(np.mean([rr['base'][k] for k in ks])),
             'edge': int(sum(per[k]['edge'] for k in ks)), 'anchor': int(sum(per[k]['anchor'] for k in ks)),
             'anchor_is_truth': int(sum(per[k]['anchor_is_truth'] for k in ks)),
             **{f'changed_{arm}': int(sum(per[k][f'chg_{arm}'] for k in ks)) for arm in ARMS}}
        rep['classes'][c] = x
        print(f"| {c} | {x['n']} | {x['mrr']:.4f} | {x['edge']} | {x['anchor']} | {x['anchor_is_truth']} | "
              + ' | '.join(str(x[f'changed_{arm}']) for arm in ARMS) + ' |', flush=True)
    rep['v32_base'] = weighted_score(rr['base'], cls_of, W_V32)
    print(f'\nv3.2 base {rep["v32_base"]:.4f}\n\n| arm | v3.2 Δ [IC95] | ' + ' | '.join(f'{c} Δ' for c in classes)
          + ' | stop |\n' + '|---' * (len(classes) + 3) + '|', flush=True)
    for arm in ARMS:
        b = class_weighted_bootstrap(rr['base'], rr[arm], cls_of, W_V32, n=a.n_boot, clusters=cluster)
        pc = {c: class_weighted_bootstrap(rr['base'], rr[arm], cls_of, {c: 1.0}, n=a.n_boot, clusters=cluster)
              for c in classes}
        stop = bool(b['hi'] < 0 or any(pc[c]['hi'] < 0 for c in GUARD if c in pc))
        rep['results'][arm] = {'v32_delta': b, 'class_delta': pc, 'stop': stop}
        print(f'| {arm} | {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}] | '
              + ' | '.join(f'{pc[c]["diff"]:+.4f} [{pc[c]["lo"]:+.4f}, {pc[c]["hi"]:+.4f}]' for c in classes)
              + f' | {stop} |', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    pd.DataFrame([{'key': k, 'cname': cls_of[k], **{f'rr_{arm}': rr[arm][k] for arm in rr},
                   **{c: per[k][c] for c in per[k] if c not in ('cname',)}} for k in cls_of]).to_parquet(
        Path(a.out).with_suffix('.parquet'), index=False)
    print(f'-> {a.out}', flush=True)


if __name__ == '__main__':
    main()
