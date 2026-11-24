"""Offline fusion on an exported top-N (scripts/export_topn_v31.py): does a new per-candidate signal help when it
re-orders the top candidates of the base ranker? No frames are recomputed, so one run takes seconds.

  fuse_eval.py --topn runs/X/topn --scores ice=runs/Y/iceberg/scores.parquet:ice_ent judge=runs/Z/judge.parquet:judge \
      --lams 0.25 0.5 1 2 --combos "ice:1+judge:0.5" --top 50 --tag r1

A signal is a parquet with (seed, molecule_id, smiles, <column>). For each molecule the first `--top` candidates by
base rank get  z(base) + sum_k lam_k * z(signal_k)  (z within those rows; a missing signal counts as its mean), the
rest keep the base order below them; the list is rebuilt with export_topn_v31.offline_rr (library prefix first).
Reports per-class MRR, lb_v31 and the paired cluster bootstrap against the base order; reports/fuse_<tag>.json."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.validation import CLASS_KEYS_V31, LB_WEIGHTS_V31, paired_bootstrap_by_class  # noqa: E402
from export_topn_v31 import offline_rr  # noqa: E402


def zscore(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros(len(x))
    sd = x[ok].std()
    out = (x - x[ok].mean()) / sd if sd > 0 else np.zeros(len(x))
    return np.where(ok, out, 0.0)


def fused_scores(base_rank, base_score, signals, lams, top: int, lock_first: bool = False, member=None) -> np.ndarray:
    """Scores over a molecule's rows (any order): rows with base_rank < top get z(base) + sum lam * z(signal); the
    others stay below them in base order."""
    base_rank = np.asarray(base_rank)
    head = base_rank < top
    if member is not None:   # members-first: the head is the first `top` members (base order), whatever their rank
        member = np.asarray(member, bool)
        pos = np.full(len(base_rank), len(base_rank))
        idx = np.flatnonzero(member)
        pos[idx[np.argsort(base_rank[idx], kind="stable")]] = np.arange(len(idx))
        head = member & (pos < top)
    out = -1e6 - base_rank.astype(float)
    if head.any():
        f = zscore(np.asarray(base_score, float)[head])
        for sig, lam in zip(signals, lams):
            f = f + lam * zscore(np.asarray(sig, float)[head])
        if lock_first:   # leader-safe: the base rank 1 stays first, the signals only re-order ranks 2..top
            f = np.where(base_rank[head] == 0, f.max() + 1.0, f)
        out[head] = f
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--scores', nargs='+', required=True, help='name=parquet:column')
    ap.add_argument('--lams', nargs='+', type=float, default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument('--combos', nargs='*', default=[], help='e.g. "ice:1+judge:0.5"')
    ap.add_argument('--top', type=int, default=50)
    ap.add_argument('--lock-first', action='store_true', help='the base rank 1 never moves (leader-safe)')
    ap.add_argument('--members-first', action='store_true',
                    help='COCONUT members (in_coconut of the export) form the head, above every other row')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()
    rep_path = Path('reports') / f'fuse_{args.tag}.json'
    if rep_path.exists():
        raise SystemExit(f'{rep_path} exists; refusing to overwrite')
    topn = Path(args.topn)
    cands = pd.read_parquet(topn / 'cands.parquet')
    mols = pd.read_parquet(topn / 'molecules.parquet')
    names = []
    for spec in args.scores:
        name, _, rest = spec.partition('=')
        path, _, col = rest.rpartition(':')
        s = pd.read_parquet(path, columns=['seed', 'molecule_id', 'smiles', col]).rename(columns={col: name})
        s = s.drop_duplicates(['seed', 'molecule_id', 'smiles'])
        cands = cands.merge(s, on=['seed', 'molecule_id', 'smiles'], how='left')
        names.append(name)
        head = cands['base_rank'] < args.top
        print(f'signal {name}: coverage of the top {args.top} rows {cands.loc[head, name].notna().mean():.3f}; '
              f'median rank of the truth by this signal among covered top rows: '
              f'{_truth_rank(cands[head], name):.1f} (by base: {_truth_rank(cands[head], "base_score"):.1f})', flush=True)
    configs = {'base': ([], [])}
    for n in names:
        for lam in args.lams:
            configs[f'{n}@{lam:g}'] = ([n], [lam])
    for combo in args.combos:
        parts = [p.split(':') for p in combo.split('+')]
        configs[combo] = ([p[0] for p in parts], [float(p[1]) for p in parts])
    groups = {k: g for k, g in cands.groupby(['seed', 'molecule_id'], sort=False)}
    rr = {c: {} for c in configs}
    cls_of, cluster = {}, {}
    for m in mols.itertuples(index=False):
        key = f'{m.seed}:{m.molecule_id}'
        cls_of[key] = CLASS_KEYS_V31[int(m.cls)]
        cluster[key] = m.truth if isinstance(m.truth, str) else key
        first = json.loads(m.first)
        g = groups.get((m.seed, m.molecule_id))
        for c, (sigs, lams) in configs.items():
            if g is None:
                rr[c][key] = offline_rr(first, [], [], [], m.truth)
                continue
            sc = fused_scores(g['base_rank'].to_numpy(), g['base_score'].to_numpy(), [g[s].to_numpy() for s in sigs],
                              lams, args.top, args.lock_first,
                              (g["in_coconut"].to_numpy(float) > 0) if args.members_first else None)
            rr[c][key] = offline_rr(first, g['ident'].tolist(), sc, g['excluded'].to_numpy(), m.truth)
    check = float(np.mean([abs(rr['base'][f'{m.seed}:{m.molecule_id}'] - m.rr_base) > 1e-9
                           for m in mols.itertuples(index=False)]))
    print(f'base order reproduces the exported rr in {1 - check:.4f} of the molecules', flush=True)
    present = [k for k in ('c1', 'c2p', 'c2q', 'c3') if k in set(cls_of.values())]
    report = {'tag': args.tag, 'args': vars(args), 'n': len(mols), 'results': {}}
    print('\n| config | ' + ' | '.join(present) + ' | lb_v31 | vs base [IC95] | by class vs base |')
    print('|---' * (len(present) + 4) + '|')
    for c in configs:
        m = {k: float(np.mean([v for kk, v in rr[c].items() if cls_of[kk] == k])) for k in present}
        m['lb_v31'] = weighted_score(rr[c], cls_of, LB_WEIGHTS_V31)
        e = {'metrics': m}
        txt = bc_txt = '-'
        if c != 'base':
            b = class_weighted_bootstrap(rr['base'], rr[c], cls_of, LB_WEIGHTS_V31, n=args.n_boot, clusters=cluster)
            bc = paired_bootstrap_by_class(rr['base'], rr[c], cls_of, n=args.n_boot, clusters=cluster)
            e['vs_base'] = {'lb_v31': b, 'by_class': bc}
            txt = f'{b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}]'
            bc_txt = ', '.join(f'{k} {v["diff"]:+.3f} [{v["lo"]:+.3f}, {v["hi"]:+.3f}]' for k, v in sorted(bc.items()))
        report['results'][c] = e
        print(f'| {c} | ' + ' | '.join(f'{m[k]:.4f}' for k in present) + f' | {m["lb_v31"]:.4f} | {txt} | {bc_txt} |',
              flush=True)
    rep_path.write_text(json.dumps(report, indent=1, default=str))


def _truth_rank(head: pd.DataFrame, col: str) -> float:
    ranks = []
    for _, g in head.groupby(['seed', 'molecule_id'], sort=False):
        t = g['is_truth'].to_numpy()
        v = g[col].to_numpy(float)
        if t.any() and np.isfinite(v[t][0]):
            ranks.append(int((v[np.isfinite(v)] > v[t][0]).sum()))
    return float(np.median(ranks)) if ranks else float('nan')


if __name__ == '__main__':
    main()
