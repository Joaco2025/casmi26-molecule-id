"""How much two rankers' submission lists move, by METRIC IDENTITY (casmi.metric.identity), not by SMILES string.

  visible  submissions of infer.py --local on the visible test (name=csv ...; the first is the reference): rank-1
           identity changes, top-25 identity-set changes, |rank change| of the reference's rank-1 identity; with
           --labels (molecule_id, smiles: the visible test molecules are byte copies of train rows, see
           scripts/diagnose_test_vs_harness.py describe -> visible_test_labels.parquet) MRR@25 / hit@1 of each and
           the paired bootstrap of the delta vs the reference, and the right/wrong split of the changed leaders. The
           labels only SCORE the files; nothing here feeds a ranker. With --dumps name=dir (gen_rank.DUMP_DIR jsonl of
           that run: the first 60 scored rows per molecule), whether the molecule has identity twins among those rows
           and whether a changed leader belongs to such a twin group.
  harness  two scripts/eval_infer_v31.py outputs (molecules.parquet with the top25 identity column): per class
           rank-1 / set change rates and MRR of both (in-sample when both models saw these molecules).
"""
import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

K = 25


def ident_map(smiles, workers=8) -> dict:
    from casmi.metric import identity
    smiles = list(dict.fromkeys(s for s in smiles if isinstance(s, str)))
    if workers <= 1:
        return dict(zip(smiles, map(identity, smiles)))
    with get_context('fork').Pool(workers) as p:
        return dict(zip(smiles, p.map(identity, smiles, chunksize=200)))


def read_sub(path) -> dict:
    s = pd.read_csv(path)
    return {m: str(x).split(';') for m, x in zip(s['molecule_id'], s['smiles'])}


def id_lists(sub: dict, imap: dict) -> dict:
    """{molecule: identities of the list, first occurrence order, None dropped, cut at K}."""
    out = {}
    for m, lst in sub.items():
        seen = []
        for s in lst:
            i = imap.get(s)
            if i is not None and i not in seen:
                seen.append(i)
        out[m] = seen[:K]
    return out


def rr(lst, truth) -> float:
    return 1.0 / (lst.index(truth) + 1) if truth in lst[:K] else 0.0


def paired_ci(a, b, n_boot=10000, seed=0) -> dict:
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    bs = d[idx].mean(1)
    return {'diff': float(d.mean()), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5))}


def compare_lists(ref: dict, new: dict) -> dict:
    mids = sorted(set(ref) & set(new))
    top1 = [m for m in mids if (ref[m][:1] or [None])[0] != (new[m][:1] or [None])[0]]
    sets = [m for m in mids if set(ref[m]) != set(new[m])]
    moves, absent = [], 0
    for m in mids:
        if not ref[m]:
            continue
        lead = ref[m][0]
        if lead in new[m]:
            moves.append(new[m].index(lead))
        else:
            absent += 1
    mv = np.asarray(moves, float)
    return {'n': len(mids), 'top1_changed': len(top1), 'top25_set_changed': len(sets),
            'ref_leader_mean_abs_rank_change': float(mv.mean()) if len(mv) else None,
            'ref_leader_rank_change_hist': {int(k): int(v) for k, v in zip(*np.unique(mv, return_counts=True))},
            'ref_leader_absent_from_new_top25': absent, 'top1_changed_ids': top1}


def twins_in_head(dump_dir, imap) -> dict:
    """{molecule: list of identity groups (sets of row positions) with >= 2 rows among the dumped head rows}."""
    out = {}
    for f in sorted(Path(dump_dir).glob('dump_*.jsonl')):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            ids = [imap.get(s) for s in r['smiles']]
            grp = {}
            for pos, i in enumerate(ids):
                if i is not None:
                    grp.setdefault(i, []).append(pos)
            out[r['molecule_id']] = {i: p for i, p in grp.items() if len(p) > 1}
    return out


def cmd_visible(a):
    subs = {}
    for spec in a.subs:
        name, _, path = spec.partition('=')
        subs[name] = read_sub(path)
    dumps = dict(s.partition('=')[::2] for s in a.dumps)
    smiles = [s for sub in subs.values() for lst in sub.values() for s in lst]
    for d in dumps.values():
        for f in Path(d).glob('dump_*.jsonl'):
            for line in f.read_text().splitlines():
                smiles += json.loads(line)['smiles']
    labels = pd.read_parquet(a.labels) if a.labels else None
    if labels is not None:
        smiles += labels['smiles'].tolist()
    imap = ident_map(smiles, a.workers)
    lists = {n: id_lists(s, imap) for n, s in subs.items()}
    twins = {n: twins_in_head(d, imap) for n, d in dumps.items()}
    names = list(lists)
    ref = names[0]
    res = {'ref': ref, 'subs': a.subs, 'dumps': a.dumps, 'labels': a.labels, 'by_sub': {}, 'vs_ref': {}}
    truth = {}
    if labels is not None:
        truth = {m: imap.get(s) for m, s in zip(labels['molecule_id'], labels['smiles'])}
        truth = {m: t for m, t in truth.items() if t is not None and m in lists[ref]}
    lab = sorted(truth)
    for n in names:
        b = {'n': len(lists[n])}
        if lab:
            r = [rr(lists[n][m], truth[m]) for m in lab]
            pos = [lists[n][m].index(truth[m]) + 1 if truth[m] in lists[n][m] else 0 for m in lab]
            b.update(n_labeled=len(lab), mrr=float(np.mean(r)), hit1=float(np.mean([x == 1.0 for x in r])),
                     truth_rank_hist={int(k): int(v) for k, v in zip(*np.unique(pos, return_counts=True))})
        res['by_sub'][n] = b
    for n in names[1:]:
        c = compare_lists(lists[ref], lists[n])
        ch = c.pop('top1_changed_ids')
        if lab:
            ra = [rr(lists[ref][m], truth[m]) for m in lab]
            rb = [rr(lists[n][m], truth[m]) for m in lab]
            c['mrr_delta'] = paired_ci(ra, rb)
            c['hit1_delta'] = paired_ci([x == 1.0 for x in ra], [x == 1.0 for x in rb])
            split = {'right_to_wrong': 0, 'wrong_to_right': 0, 'wrong_to_wrong': 0, 'unlabeled': 0}
            for m in ch:
                if m not in truth:
                    split['unlabeled'] += 1
                    continue
                was, now = lists[ref][m][:1] == [truth[m]], lists[n][m][:1] == [truth[m]]
                split['right_to_wrong' if was else 'wrong_to_right' if now else 'wrong_to_wrong'] += 1
            c['top1_changed_split'] = split
        for dn, tw in twins.items():
            with_tw = [m for m in ch if tw.get(m)]
            lead_in = [m for m in ch if tw.get(m) and ((lists[ref][m][:1] or [None])[0] in tw[m]
                                                      or (lists[n][m][:1] or [None])[0] in tw[m])]
            c[f'top1_changed_twins_in_head[{dn}]'] = {
                'with_twins': len(with_tw), 'without_twins': len(ch) - len(with_tw),
                'old_or_new_leader_is_a_twin_group': len(lead_in),
                'all_molecules_with_twins_in_head': sum(bool(v) for v in tw.values()), 'molecules_dumped': len(tw)}
        c['top1_changed_molecules'] = ch[:400]
        res['vs_ref'][n] = c
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != 'vs_ref'}, indent=1, default=str))
    for n, c in res['vs_ref'].items():
        print(n, json.dumps({k: v for k, v in c.items() if k != 'top1_changed_molecules'}, default=str), flush=True)


def cmd_harness(a):
    from casmi.validation import CLASS_KEYS_V31
    A = pd.read_parquet(Path(a.a) / 'molecules.parquet')
    B = pd.read_parquet(Path(a.b) / 'molecules.parquet')
    m = A.merge(B, on=['seed', 'molecule_id'], suffixes=('_a', '_b'))
    la, lb = m['top25_a'].map(json.loads), m['top25_b'].map(json.loads)
    m['top1_changed'] = [(x[:1] or [None])[0] != (y[:1] or [None])[0] for x, y in zip(la, lb)]
    m['set_changed'] = [set(x) != set(y) for x, y in zip(la, lb)]
    res = {'a': a.a, 'b': a.b, 'n': int(len(m)), 'by_class': {}}
    for c, g in m.groupby('cls_a'):
        res['by_class'][CLASS_KEYS_V31.get(int(c), str(c))] = {
            'n': int(len(g)), 'top1_changed': int(g['top1_changed'].sum()),
            'top1_change_rate': float(g['top1_changed'].mean()), 'set_change_rate': float(g['set_changed'].mean()),
            'mrr_a_in_sample': float(g['rr_base_a'].mean()), 'mrr_b_in_sample': float(g['rr_base_b'].mean())}
    res['all'] = {'top1_change_rate': float(m['top1_changed'].mean()), 'set_change_rate': float(m['set_changed'].mean())}
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    v = sp.add_parser('visible')
    v.add_argument('--subs', nargs='+', required=True, help='name=submission.csv; the first is the reference')
    v.add_argument('--labels', default='')
    v.add_argument('--dumps', nargs='*', default=[], help='name=dump dir (gen_rank.DUMP_DIR of that run)')
    v.add_argument('--workers', type=int, default=8)
    v.add_argument('--out', required=True)
    h = sp.add_parser('harness')
    h.add_argument('--a', required=True)
    h.add_argument('--b', required=True)
    h.add_argument('--out', required=True)
    a = ap.parse_args()
    {'visible': cmd_visible, 'harness': cmd_harness}[a.cmd](a)


if __name__ == '__main__':
    main()
