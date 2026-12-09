"""Slate policies for ranks 2..25 with rank 1 locked: are the slots below the winner better spent on DIVERSE alternative
hypotheses than on the next same-family isomers?

Reads the production ranker out of fold (ltr_union_cv.py --dump-scores parquet: variant, seed, molecule_id, cname,
ident, smiles, truth, cv, is_generated, in_coconut) and the molecular formula of each candidate from the feature exports
(topn/cands.parquet). Per molecule the base order is the identity-deduplicated ranker order (best row per identity).
Rank 1 is ALWAYS the ranker's top candidate; each policy only reorders the first `pool` identities below it:

  rr_<fam>[_of]   round-robin by family (formula, gen = generated vs pool, coco = COCONUT member, combo = all three):
                  every round takes the best remaining member of each family, families ordered by their best remaining
                  member; `_of` puts rank 1's family last in every round ("others first")
  mmr_l<lambda>   greedy z(cv) - lambda * max Tanimoto (Morgan r2 2048) to the already picked identities
  reserved        rank 2 = best generated candidate, rank 3 = best candidate whose formula differs from rank 1's
  reverse         control: ranks 2..25 of the base order reversed
  oracle_200      upper bound: truth placed at rank 2 whenever it is in the (<=200) list but not at rank 1
  oracle_25       same, only when the truth is already within the top 25

Reports per class n, MRR, hit@1 and the MRR contributed by ranks 2-5 and 6-25, then per policy the paired delta vs the
base order per class and for the v3.2 weighted estimate, 95 % cluster bootstrap (clusters = truth identity).

  slate_slots.py --scores runs/2250563/oof.parquet --topn v31=runs/2248346/topn v2h=runs/2248731/topn \
      --out reports/lessons/slate_slots_<job>.json"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402

MAX_OUT = 25
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
GUARD = ('v31:c1', 'v2h:c2')      # c1 and c2 popular: a policy must not hurt them
KEYS = ['variant', 'seed', 'molecule_id']
FAMILIES = ('formula', 'gen', 'coco', 'combo')
LAMBDAS = (0.25, 0.5, 1.0)
NO_FP = np.zeros(32, np.uint64)


# ---------------------------------------------------------------- pure functions (tests/test_slate_slots.py)

def dedup_rows(idents, score) -> list:
    """Row indices best-first, one per identity (its best row); None identities dropped."""
    out, seen = [], set()
    for i in np.argsort(-np.asarray(score, float), kind='stable'):
        k = idents[i]
        if k is None or k in seen:
            continue
        seen.add(k)
        out.append(int(i))
    return out


def rr_at(order, truth, k: int = MAX_OUT) -> float:
    for pos, x in enumerate(order[:k], start=1):
        if x == truth:
            return 1.0 / pos
    return 0.0


def round_robin(fam, others_first: bool = False) -> list:
    """Permutation of positions 0..n-1 (base order) with 0 locked first, then rounds that take the best remaining
    member of each family; families ordered by their best remaining member (rank 1's family last with others_first)."""
    n = len(fam)
    if n == 0:
        return []
    queues = {}
    for p in range(1, n):
        queues.setdefault(fam[p], []).append(p)
    fams = sorted(queues, key=lambda f: queues[f][0])
    if others_first and fam[0] in queues:
        fams = [f for f in fams if f != fam[0]] + [fam[0]]
    out, r = [0], 0
    while len(out) < n:
        for f in fams:
            if r < len(queues[f]):
                out.append(queues[f][r])
        r += 1
    return out


def mmr(z, sim, lam: float, k: int = MAX_OUT) -> list:
    """Greedy maximal-marginal-relevance permutation: 0 locked, then up to k picks of argmax z - lam * max sim to the
    picked set; the rest in base order. Ties go to the better base position."""
    z = np.asarray(z, float)
    n = len(z)
    if n == 0:
        return []
    picked = [0]
    left = np.ones(n, bool)
    left[0] = False
    maxsim = np.asarray(sim[0], float).copy()
    while len(picked) < min(k, n):
        val = np.where(left, z - lam * maxsim, -np.inf)
        j = int(np.argmax(val))
        picked.append(j)
        left[j] = False
        maxsim = np.maximum(maxsim, sim[j])
    return picked + [p for p in range(n) if left[p]]


def reserved(gen, formula) -> list:
    """0 locked; rank 2 = best generated item (if any); rank 3 = best item whose formula differs from rank 1's (if
    any, not already placed); the rest in base order."""
    n = len(gen)
    if n == 0:
        return []
    out = [0]
    g = next((p for p in range(1, n) if gen[p]), None)
    if g is not None:
        out.append(g)
    f = next((p for p in range(1, n) if p not in out and formula[p] != formula[0]), None)
    if f is not None:
        out.append(f)
    return out + [p for p in range(1, n) if p not in out]


def reverse_tail(n: int, k: int = MAX_OUT) -> list:
    """Positions 1..k-1 (ranks 2..k) reversed, everything else in place."""
    m = min(n, k)
    return [0][:n] + list(range(m - 1, 0, -1)) + list(range(m, n))


def rank_contributions(ranks) -> dict:
    """Share of molecules with the truth at rank 1, in the list, and the MRR@25 contributed by rank 1, ranks 2-5 and
    6-25 (ranks start at 1; None = truth absent)."""
    n = len(ranks)
    r = np.array([np.nan if x is None else float(x) for x in ranks])
    inv = np.where(np.isfinite(r) & (r <= MAX_OUT), 1.0 / np.where(np.isfinite(r), r, 1.0), 0.0)
    return {'hit1': float(np.sum(r == 1) / n), 'r1': float(np.sum(inv[r == 1]) / n),
            'r2_5': float(np.sum(inv[(r >= 2) & (r <= 5)]) / n), 'r6_25': float(np.sum(inv[(r >= 6) & (r <= 25)]) / n),
            'in_list': float(np.sum(np.isfinite(r)) / n)}


# ---------------------------------------------------------------- data

def _fps(smiles):
    from casmi.fingerprints import morgan_packed
    return morgan_packed(smiles)


def fingerprints(smiles: list, procs: int) -> dict:
    chunks = [smiles[i:i + 5000] for i in range(0, len(smiles), 5000)]
    with Pool(procs) as p:
        arrs = p.map(_fps, chunks)
    return dict(zip(smiles, np.concatenate(arrs) if arrs else np.zeros((0, 32), np.uint64)))


def load(scores: str, topn: dict) -> pd.DataFrame:
    df = pd.read_parquet(scores, columns=KEYS + ['cname', 'ident', 'smiles', 'truth', 'cv', 'is_generated',
                                                 'in_coconut'])
    df = df[df['variant'].isin(topn)]
    parts = []
    for v, d in topn.items():
        c = pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles', 'formula'])
        c = c.drop_duplicates(['seed', 'molecule_id', 'smiles'])
        c['variant'] = v
        parts.append(c)
    n = len(df)
    df = df.merge(pd.concat(parts, ignore_index=True), on=KEYS + ['smiles'], how='left')
    assert len(df) == n, 'the join with the exports changed the number of rows'
    return df


def molecule(g: pd.DataFrame, pools: list, fp: dict, lambdas=LAMBDAS) -> tuple:
    """(truth rank in the deduplicated list or None, {policy: rr})."""
    idents = g['ident'].tolist()
    truth = g['truth'].iat[0]
    rows = dedup_rows(idents, g['cv'].to_numpy(float))
    order = [idents[i] for i in rows]
    rank = next((p for p, x in enumerate(order, 1) if x == truth), None)
    out = {'base': rr_at(order, truth), 'reverse': rr_at([order[i] for i in reverse_tail(len(order))], truth),
           'oracle_200': 1.0 if rank == 1 else (0.5 if rank else 0.0),
           'oracle_25': 1.0 if rank == 1 else (0.5 if rank and rank <= MAX_OUT else 0.0)}
    formula = g['formula'].fillna('?').to_numpy()
    gen = g['is_generated'].fillna(0).to_numpy(int)
    coco = g['in_coconut'].to_numpy(float)
    coco = np.where(np.isfinite(coco), (coco > 0.5).astype(int), -1)
    cv = g['cv'].to_numpy(float)
    smiles = g['smiles'].to_numpy()
    for pool in pools:
        pr = rows[:pool]
        po = order[:pool]
        rest = order[pool:]

        def rr_perm(perm):
            return rr_at([po[i] for i in perm] + rest, truth)
        fams = {'formula': [formula[i] for i in pr], 'gen': [gen[i] for i in pr], 'coco': [coco[i] for i in pr]}
        fams['combo'] = list(zip(fams['formula'], fams['gen'], fams['coco']))
        for f in FAMILIES:
            out[f'rr_{f}@{pool}'] = rr_perm(round_robin(fams[f]))
            out[f'rr_{f}_of@{pool}'] = rr_perm(round_robin(fams[f], others_first=True))
        out[f'reserved@{pool}'] = rr_perm(reserved(fams['gen'], fams['formula']))
        x = cv[pr]
        sd = x.std()
        z = (x - x.mean()) / (sd if sd > 0 else 1.0)
        a = np.stack([fp.get(smiles[i], NO_FP) for i in pr])
        inter = np.bitwise_count(a[:, None, :] & a[None, :, :]).sum(-1)
        union = np.bitwise_count(a[:, None, :] | a[None, :, :]).sum(-1)
        sim = np.divide(inter, union, out=np.zeros(inter.shape), where=union > 0)
        for lam in lambdas:
            out[f'mmr_l{lam:g}@{pool}'] = rr_perm(mmr(z, sim, lam))
    return rank, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--topn', nargs='+', required=True, help='variant=export dir (with cands.parquet)')
    ap.add_argument('--pools', nargs='+', type=int, default=[60, 200])
    ap.add_argument('--lambdas', nargs='+', type=float, default=list(LAMBDAS))
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; refusing to overwrite')
    df = load(args.scores, dict(s.split('=', 1) for s in args.topn))
    print(f'{len(df):,} rows; formula missing {df["formula"].isna().mean():.4f}; '
          f'in_coconut missing {df["in_coconut"].isna().mean():.4f}', flush=True)
    df = df.sort_values(KEYS + ['cv'], ascending=[True, True, True, False], kind='stable')
    head = df[df['ident'].notna()].drop_duplicates(KEYS + ['ident']).groupby(KEYS, sort=False).head(max(args.pools))
    smi = head['smiles'].dropna().unique().tolist()
    fp = fingerprints(smi, args.procs)
    print(f'{len(fp):,} fingerprints', flush=True)

    rr, cls_of, cluster, ranks = {}, {}, {}, {}
    for (v, seed, mid), g in df.groupby(KEYS, sort=False):
        key = f'{v}:{seed}:{mid}'
        cls_of[key] = g['cname'].iat[0]
        t = g['truth'].iat[0]
        cluster[key] = t if isinstance(t, str) else key
        ranks[key], res = molecule(g, args.pools, fp, args.lambdas)
        for c, x in res.items():
            rr.setdefault(c, {})[key] = x
    classes = sorted(set(cls_of.values()))

    rep = {'args': vars(args), 'n': len(cls_of), 'weights_v32': W_V32, 'guard': GUARD, 'classes': {}, 'policies': {}}
    print(f'{len(cls_of)} molecules\n\n| class | n | MRR | hit@1 | in 200 | r1 | r2-5 | r6-25 |\n|---|---|---|---|---|---|---|---|')
    for c in classes:
        ks = [k for k in cls_of if cls_of[k] == c]
        con = rank_contributions([ranks[k] for k in ks])
        rep['classes'][c] = {'n': len(ks), 'mrr': float(np.mean([rr['base'][k] for k in ks])), **con}
        x = rep['classes'][c]
        print(f"| {c} | {x['n']} | {x['mrr']:.4f} | {x['hit1']:.4f} | {x['in_list']:.3f} | {x['r1']:.4f} | "
              f"{x['r2_5']:.4f} | {x['r6_25']:.4f} |", flush=True)
    rep['v32_base'] = weighted_score(rr['base'], cls_of, W_V32)
    print(f'\nv3.2 base {rep["v32_base"]:.4f}\n\n| policy | v3.2 Δ [IC95] | ' + ' | '.join(f'{k} Δ' for k in classes)
          + ' | safe |\n' + '|---' * (len(classes) + 3) + '|', flush=True)
    for name in [c for c in rr if c != 'base']:
        b = class_weighted_bootstrap(rr['base'], rr[name], cls_of, W_V32, n=args.n_boot, clusters=cluster)
        per = {k: class_weighted_bootstrap(rr['base'], rr[name], cls_of, {k: 1.0}, n=args.n_boot, clusters=cluster)
               for k in classes}
        safe = bool(b['lo'] > 0 and all(per[k]['diff'] >= 0 for k in GUARD if k in per))
        rep['policies'][name] = {'v32_delta': b, 'class_delta': per, 'safe': safe}
        print(f'| {name} | {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}] | '
              + ' | '.join(f'{per[k]["diff"]:+.4f} [{per[k]["lo"]:+.4f}, {per[k]["hi"]:+.4f}]' for k in classes)
              + f' | {safe} |', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f'-> {args.out}', flush=True)


if __name__ == '__main__':
    main()
