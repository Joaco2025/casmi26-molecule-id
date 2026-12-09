"""First, cheap reading of the "second engine + reciprocal-rank fusion" bet (docs/gcons_apuesta_dos_motores.md).

Engine 1 is the production ranker out of fold (column `cv` of an ltr_union_cv.py --dump-scores parquet), cut as the
kernel cuts it (identities of the first SHORTLIST rows). Engine 2 is a list of the best `--m2` identities of the same
molecule ordered by ONE signal that already exists in the exports (encoder fingerprint similarity, analog propagation,
neighbour Tanimoto, fragment score), with no popularity. The two lists are fused by identity:

    s(c) = 1/(K + r1(c)) + w2/(K + r2(c))        (0 for the list where c is absent; ranks start at 1)

with the optional rules "rank 1 of engine 1 locked" and "leader of engine 2 at rank 2". Reports per-class MRR of each
engine alone, the v3.2 estimate and paired cluster-bootstrap deltas against engine 1 alone.

Caveat written here on purpose: these signals are also features of engine 1, so their errors are correlated with it.
A null result does not close the bet (an independent engine would still be untested); a positive one is a floor.

  rrf_two_engines.py --scores runs/2250563/oof.parquet --topn v31=runs/2248346/topn v2h=runs/2248731/topn \
      --out reports/lessons/rrf_two_engines.json"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402

SHORTLIST, MAX_OUT, K = 60, 25, 3
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
ENGINES = {'enc_tani': ['enc_tani'], 'enc_cos': ['enc_cos'], 'analog': ['analog_score'], 'nb_tani': ['nb_tani_max'],
           'frag': ['fs_score'], 'enc': ['enc_cos', 'enc_tani'], 'enc_analog': ['enc_cos', 'enc_tani', 'analog_score'],
           'enc_frag': ['enc_cos', 'enc_tani', 'fs_score']}
KEYS = ['variant', 'seed', 'molecule_id']


def ident_list(idents, score, m: int) -> list:
    """Identities by their best-scoring row, best first, at most m; rows without a finite score do not enter."""
    score = np.asarray(score, float)
    out, seen = [], set()
    for i in np.argsort(-np.where(np.isfinite(score), score, -np.inf), kind='stable'):
        if not np.isfinite(score[i]):
            break
        k = idents[i]
        if k is None or k in seen:
            continue
        seen.add(k)
        out.append(k)
        if len(out) == m:
            break
    return out


def rrf_order(l1: list, l2: list, w2: float, lock: bool = False, lead2: bool = False) -> list:
    """Fused identity order of the two lists. Ties keep engine 1's order, then engine 2's."""
    r1 = {k: i + 1 for i, k in enumerate(l1)}
    r2 = {k: i + 1 for i, k in enumerate(l2)}
    pool = list(l1) + [k for k in l2 if k not in r1]

    def s(k):
        return (1.0 / (K + r1[k]) if k in r1 else 0.0) + (w2 / (K + r2[k]) if k in r2 else 0.0)

    order = sorted(pool, key=lambda k: -s(k))      # stable: pool order breaks ties
    if lock and l1:
        order = [l1[0]] + [k for k in order if k != l1[0]]
    if lead2 and l2 and order and l2[0] != order[0]:
        order = [order[0], l2[0]] + [k for k in order[1:] if k != l2[0]]
    return order


def rr_of(order: list, truth) -> float:
    for pos, k in enumerate(order[:MAX_OUT], start=1):
        if k == truth:
            return 1.0 / pos
    return 0.0


def zsum(g: pd.DataFrame, cols: list) -> np.ndarray:
    """Sum of within-molecule z-scores of `cols`; NaN where any of them is missing."""
    tot = np.zeros(len(g))
    for c in cols:
        x = g[c].to_numpy(float)
        sd = np.nanstd(x) if np.isfinite(x).any() else np.nan
        tot = tot + (x - np.nanmean(x)) / (sd if sd and np.isfinite(sd) else 1.0) if np.isfinite(x).any() else tot + np.nan
    return tot


def molecule_rr(g: pd.DataFrame, engines: dict, configs: dict, m2: int) -> dict:
    """rr of one molecule under engine 1 alone ('base'), each engine 2 alone ('e2:<name>') and each config
    name -> (engine, w2, lock, lead2)."""
    idents = g['ident'].tolist()
    truth = g['truth'].iat[0]
    cv = g['cv'].to_numpy(float)
    head = np.argsort(-cv, kind='stable')[:SHORTLIST]
    l1 = ident_list([idents[i] for i in head], cv[head], SHORTLIST)
    out = {'base': rr_of(l1, truth)}
    l2 = {}
    for name, cols in engines.items():
        sig = g[cols[0]].to_numpy(float) if len(cols) == 1 else zsum(g, cols)
        l2[name] = ident_list(idents, sig, m2)
        out[f'e2:{name}'] = rr_of(l2[name], truth)
    for name, (eng, w2, lock, lead2) in configs.items():
        out[name] = rr_of(rrf_order(l1, l2[eng], w2, lock, lead2), truth)
    return out


def add_oof_engine(df: pd.DataFrame, name: str, other: pd.DataFrame) -> pd.DataFrame:
    """Adds column 'oof:<name>' = out-of-fold score (`cv`) of ANOTHER ranker on the same rows (joined by molecule and
    SMILES; NaN where the other dump lacks the row). A learned second engine, e.g. a ranker without popularity."""
    o = other[KEYS + ['smiles', 'cv']].drop_duplicates(KEYS + ['smiles']).rename(columns={'cv': f'oof:{name}'})
    out = df.merge(o, on=KEYS + ['smiles'], how='left')
    assert len(out) == len(df), 'the join with the other dump changed the number of rows'
    return out


def load(scores: str, topn: dict, sig_cols: list) -> pd.DataFrame:
    df = pd.read_parquet(scores, columns=KEYS + ['cname', 'ident', 'smiles', 'truth', 'cv'])
    df = df[df['variant'].isin(topn)]
    parts = []
    for v, d in topn.items():
        c = pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles'] + sig_cols)
        c = c.drop_duplicates(['seed', 'molecule_id', 'smiles'])
        c['variant'] = v
        parts.append(c)
    n = len(df)
    df = df.merge(pd.concat(parts, ignore_index=True), on=KEYS + ['smiles'], how='left')
    assert len(df) == n, 'the join with the exports changed the number of rows'
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--topn', nargs='+', required=True, help='variant=export dir (with cands.parquet)')
    ap.add_argument('--engines', nargs='*', default=list(ENGINES))
    ap.add_argument('--scores2', nargs='+', default=[], help='name=parquet: --dump-scores of other rankers on the same '
                    'rows; each one is an engine 2 ordered by its out-of-fold score')
    ap.add_argument('--w2', nargs='+', type=float, default=[0.3, 0.6, 1.0])
    ap.add_argument('--m2', type=int, default=40)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; refusing to overwrite')
    engines = {e: ENGINES[e] for e in args.engines}
    sig_cols = sorted({c for cols in engines.values() for c in cols})
    df = load(args.scores, dict(s.split('=', 1) for s in args.topn), sig_cols)
    for spec in args.scores2:
        name, path = spec.split('=', 1)
        df = add_oof_engine(df, name, pd.read_parquet(path, columns=KEYS + ['smiles', 'cv']))
        engines[name] = [f'oof:{name}']
        sig_cols.append(f'oof:{name}')
    print(f'{len(df)} rows; finite share per signal: '
          + ', '.join(f'{c} {np.isfinite(df[c].to_numpy(float)).mean():.3f}' for c in sig_cols), flush=True)
    configs = {}
    for e in engines:
        for w in args.w2:
            configs[f'{e}_w{w:g}_free'] = (e, w, False, False)
            configs[f'{e}_w{w:g}_lock'] = (e, w, True, False)
        configs[f'{e}_lead2'] = (e, 0.0, False, True)
        configs[f'{e}_w0.6_lock_lead2'] = (e, 0.6, True, True)
    names = ['base'] + [f'e2:{e}' for e in engines] + list(configs)
    rr = {c: {} for c in names}
    cls_of, cluster = {}, {}
    for (v, seed, mid), g in df.groupby(KEYS, sort=False):
        key = f'{v}:{seed}:{mid}'
        cls_of[key] = g['cname'].iat[0]
        cluster[key] = g['truth'].iat[0] if isinstance(g['truth'].iat[0], str) else key
        for c, x in molecule_rr(g, engines, configs, args.m2).items():
            rr[c][key] = x
    classes = sorted(set(cls_of.values()))

    def by_class(r):
        return {c: float(np.mean([x for k, x in r.items() if cls_of[k] == c])) for c in classes}

    rep = {'args': vars(args), 'n': len(cls_of), 'weights_v32': W_V32, 'alone': {}, 'configs': {}}
    print(f'{len(cls_of)} molecules\n\n| list alone | ' + ' | '.join(classes) + ' | v3.2 |')
    print('|---' * (len(classes) + 2) + '|')
    for c in ['base'] + [f'e2:{e}' for e in engines]:
        rep['alone'][c] = {'by_class': by_class(rr[c]), 'v32': weighted_score(rr[c], cls_of, W_V32)}
        print(f'| {c} | ' + ' | '.join(f'{rep["alone"][c]["by_class"][k]:.4f}' for k in classes)
              + f' | {rep["alone"][c]["v32"]:.4f} |', flush=True)
    print('\n| config | v3.2 Δ [IC95] | ' + ' | '.join(f'{k} Δ' for k in classes) + ' |')
    print('|---' * (len(classes) + 2) + '|')
    for c in configs:
        b = class_weighted_bootstrap(rr['base'], rr[c], cls_of, W_V32, n=args.n_boot, clusters=cluster)
        per = {k: class_weighted_bootstrap(rr['base'], rr[c], cls_of, {k: 1.0}, n=args.n_boot, clusters=cluster)
               for k in classes}
        rep['configs'][c] = {'by_class': by_class(rr[c]), 'v32_delta': b, 'class_delta': per}
        print(f'| {c} | {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}] | '
              + ' | '.join(f'{per[k]["diff"]:+.4f} [{per[k]["lo"]:+.4f}, {per[k]["hi"]:+.4f}]' for k in classes) + ' |',
              flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f'-> {args.out}', flush=True)


if __name__ == '__main__':
    main()
