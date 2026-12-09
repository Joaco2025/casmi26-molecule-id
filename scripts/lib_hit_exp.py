"""Library-hit experiments on the out-of-fold order of the ens4 ranker (reports/lessons/lib_features_2026-12-02.md).

  gate  Experiment 1, no retraining: in the molecules whose best library cosine (molecules.parquet lib_cos_max, the
        export's own honest library search) is >= tau, the PubChem-only candidates (not COCONUT, not generated, no
        library spectrum matched: in_coconut 0, is_generated 0, lib_cos 0) go to the end of the list in stable order.
        `in_train` is not used (it would leak the harness truths). Paired v3.2 delta per tau on --seeds only.

        lib_hit_exp.py gate --oof runs/2251291/oof_D.parquet --topn v2h=runs/2251286/topn v31=runs/2251282/topn \
            --taus 0.90 0.95 --seeds 0 1 2 --ref reports/lessons/enc_swap_D_2251291.json --out x.json

  pair  Paired comparison of two ltr_union_cv.py outputs (per-molecule rr of the out-of-fold order, 'rr'): v3.2,
        per class and the strata 'hit080' (best library cosine >= 0.80) / 'not_hit080' as contributions to v3.2.

        lib_hit_exp.py pair --a ref.json --b cand.json --topn v2h=... v31=... --seeds 0 1 2 --out y.json

Only the requested seeds are bootstrapped and printed (seeds 3-4 stay unread until a confirmation run)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi.lbstats import class_weighted_bootstrap  # noqa: E402
from casmi.validation import CLASS_KEYS_V31  # noqa: E402
from head_rr_pair import W_V32  # noqa: E402
from ltr_offline_cv import list_rr  # noqa: E402

KEYS = ['variant', 'seed', 'molecule_id']
HIT_TAU = 0.80


def pubchem_only(in_coconut, is_generated, lib_cos) -> np.ndarray:
    """Rows whose only provenance is the PubChem pool: not COCONUT, not generated, no matched library spectrum."""
    return ((np.nan_to_num(np.asarray(in_coconut, float)) == 0) & (np.nan_to_num(np.asarray(is_generated, float)) == 0)
            & (np.nan_to_num(np.asarray(lib_cos, float)) == 0))


def gate_scores(score, key, only_pc, best: dict, tau: float) -> np.ndarray:
    """Scores with the PubChem-only rows of the molecules whose best library cosine is >= tau moved below every other
    row of their molecule (a constant offset, so their relative order is kept)."""
    score = np.asarray(score, float)
    gated = np.fromiter((best.get(k, 0.0) >= tau for k in key), bool, len(score))
    offset = 2.0 * float(np.nanmax(np.abs(score))) + 1.0 if len(score) else 0.0
    return np.where(gated & np.asarray(only_pc, bool), score - offset, score)


def mol_key(df: pd.DataFrame) -> np.ndarray:
    return (df['variant'].astype(str) + ':' + df['seed'].astype(str) + ':' + df['molecule_id'].astype(str)).to_numpy()


def rr_by_molecule(df: pd.DataFrame, scores) -> dict:
    """{variant:seed:molecule_id: rr@25 of the order by `scores`} with list_rr (no library prefix)."""
    d = df[KEYS + ['ident', 'truth']].copy()
    d['_s'] = np.asarray(scores, float)
    out = {}
    for (v, s, m), g in d.groupby(KEYS, sort=False):
        t = g['truth'].iat[0]
        out[f'{v}:{s}:{m}'] = list_rr([], g['ident'].tolist(), g['_s'].to_numpy(), t if isinstance(t, str) else None)
    return out


def _seed(k: str) -> int:
    return int(k.split(':')[1])


def pair_report(ra: dict, rb: dict, cname: dict, truth: dict, seeds=None, strata=None, n_boot: int = 2000) -> dict:
    """B - A: v3.2 (W_V32) and per class with a cluster bootstrap by truth identity; each stratum (and its complement
    'not_<name>') as its contribution to v3.2 (B replaced by A outside the stratum, so strata add up to the total),
    with per-class n, contribution and mean delta inside the stratum."""
    keys = sorted(k for k in set(ra) & set(rb) if seeds is None or _seed(k) in set(seeds))
    ra, rb = {k: ra[k] for k in keys}, {k: rb[k] for k in keys}
    clu = {k: (truth.get(k) if isinstance(truth.get(k), str) else k) for k in keys}
    cls = {k: cname[k] for k in keys}
    classes = sorted(set(cls.values()))

    def block(b):
        rep = {'v32': class_weighted_bootstrap(ra, b, cls, W_V32, n=n_boot, clusters=clu), 'by_class': {}}
        for c in classes:
            ks = [k for k in keys if cls[k] == c]
            rep['by_class'][c] = {'n': len(ks), 'a': float(np.mean([ra[k] for k in ks])),
                                  'b': float(np.mean([b[k] for k in ks])),
                                  'd': class_weighted_bootstrap(ra, b, cls, {c: 1.0}, n=n_boot, clusters=clu)}
        return rep

    rep = {'n': len(keys), 'seeds': sorted(set(seeds)) if seeds is not None else 'all', **block(rb), 'strata': {}}
    for name, members in (strata or {}).items():
        for nm, inside in ((name, set(members)), (f'not_{name}', set(keys) - set(members))):
            b = {k: (rb[k] if k in inside else ra[k]) for k in keys}
            st = block(b)
            for c, r in st['by_class'].items():
                ks = [k for k in keys if cls[k] == c and k in inside]
                r['n'] = len(ks)
                r['diff_in'] = float(np.mean([rb[k] - ra[k] for k in ks])) if ks else 0.0
            st['n'] = sum(k in inside for k in keys)
            rep['strata'][nm] = st
    return rep


def load_molecules(topn_specs) -> pd.DataFrame:
    parts = []
    for spec in topn_specs:
        fam, _, d = spec.partition('=')
        m = pd.read_parquet(Path(d) / 'molecules.parquet')
        if 'lib_cos_max' not in m.columns:
            sys.exit(f'{d}/molecules.parquet lacks lib_cos_max')
        m = m[['seed', 'molecule_id', 'cls', 'truth', 'lib_cos_max']].copy()
        m['variant'] = fam
        m['cname'] = fam + ':' + m['cls'].map(lambda c: CLASS_KEYS_V31.get(int(c), str(c)))
        parts.append(m)
    m = pd.concat(parts, ignore_index=True)
    m['key'] = mol_key(m)
    return m


def print_report(title: str, rep: dict) -> None:
    v = rep['v32']
    print(f'== {title}: n={rep["n"]} seeds={rep["seeds"]}  v3.2 {v["diff"]:+.4f} [{v["lo"]:+.4f}, {v["hi"]:+.4f}]')
    for c, r in rep['by_class'].items():
        d = r['d']
        print(f'  {c:<9} n {r["n"]:>5}  a {r["a"]:.4f}  b {r["b"]:.4f}  {d["diff"]:+.4f} [{d["lo"]:+.4f}, {d["hi"]:+.4f}]')
    for s, st in rep['strata'].items():
        v = st['v32']
        print(f'  stratum {s:<12} n {st["n"]:>5}  contribution to v3.2 {v["diff"]:+.4f} [{v["lo"]:+.4f}, {v["hi"]:+.4f}]  '
              + ' '.join(f'{c}:{r["n"]}/{r["diff_in"]:+.4f}' for c, r in st['by_class'].items()))


def cmd_gate(args) -> dict:
    oof = pd.read_parquet(args.oof, columns=KEYS + ['cname', 'ident', 'smiles', 'truth', 'cv'])
    parts = []
    for spec in args.topn:
        fam, _, d = spec.partition('=')
        c = pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles', 'is_truth', 'lib_cos',
                                                                 'in_coconut', 'is_generated'])
        o = oof[oof['variant'] == fam]
        if len(o) != len(c) or not ((o['seed'].to_numpy() == c['seed'].to_numpy()).all()
                                    and (o['molecule_id'].to_numpy() == c['molecule_id'].to_numpy()).all()
                                    and (o['smiles'].to_numpy() == c['smiles'].to_numpy()).all()):
            sys.exit(f'{fam}: the oof rows are not the export rows in order ({len(o)} vs {len(c)})')
        parts.append(c[['lib_cos', 'in_coconut', 'is_generated', 'is_truth']].reset_index(drop=True))
        print(f'{fam}: {len(c)} rows aligned with the oof order', flush=True)
    if sum(map(len, parts)) != len(oof):
        sys.exit('the oof table has rows of families not given in --topn')
    side = pd.concat(parts, ignore_index=True)
    oof = oof.reset_index(drop=True)
    mols = load_molecules(args.topn)
    best = dict(zip(mols['key'], mols['lib_cos_max']))
    cname, truth = dict(zip(mols['key'], mols['cname'])), dict(zip(mols['key'], mols['truth']))
    key = mol_key(oof)
    only_pc = pubchem_only(side['in_coconut'], side['is_generated'], side['lib_cos'])
    base = rr_by_molecule(oof, oof['cv'])
    out = {'oof': args.oof, 'topn': args.topn, 'seeds': args.seeds, 'taus': args.taus,
           'definition': 'PubChem-only = in_coconut 0 & is_generated 0 & lib_cos 0; gate on molecules.lib_cos_max',
           'checks': {}, 'by_tau': {}}
    if args.ref:
        ref = json.loads(Path(args.ref).read_text())['rr']
        diff = [k for k in base if k in ref and abs(base[k] - ref[k]) > 1e-9]
        out['checks']['ref_parity'] = {'n_common': sum(k in ref for k in base), 'n_differ': len(diff)}
        print(f'parity of the recomputed rr with {args.ref}: {len(diff)} of {out["checks"]["ref_parity"]["n_common"]} '
              f'differ', flush=True)
    # honesty check: truths with a library match by class (c2b / c2'' hide the truth's spectra: expect ~0)
    t = side['is_truth'].astype(bool).to_numpy()
    tc = pd.Series(side['lib_cos'].to_numpy()[t] > 0).groupby(oof['cname'].to_numpy()[t]).mean()
    out['checks']['truth_rows_with_lib_cos_gt0_by_class'] = {k: float(v) for k, v in tc.items()}
    print('share of truth rows with lib_cos > 0 by class:', {k: round(float(v), 3) for k, v in tc.items()}, flush=True)
    strata = {'hit080': set(mols.loc[mols['lib_cos_max'] >= HIT_TAU, 'key'])}
    keep_seed = np.isin(oof['seed'].to_numpy(), args.seeds)
    for tau in args.taus:
        g = gate_scores(oof['cv'].to_numpy(), key, only_pc, best, tau)
        rr = rr_by_molecule(oof, g)
        rep = pair_report(base, rr, cname, truth, args.seeds, strata, args.n_boot)
        gated_rows = (g != oof['cv'].to_numpy()) & keep_seed
        gm = mols[(mols['lib_cos_max'] >= tau) & mols['seed'].isin(args.seeds)]
        rep['gate'] = {
            'molecules_gated_by_class': gm['cname'].value_counts().sort_index().to_dict(),
            'rows_demoted': int(gated_rows.sum()),
            'truths_demoted_by_class': pd.Series(oof['cname'].to_numpy()[gated_rows & t]).value_counts().to_dict(),
            'molecules_rr_changed': int(sum(abs(rr[k] - base[k]) > 1e-12 for k in rr if _seed(k) in set(args.seeds))),
            'molecules_rr_up': int(sum(rr[k] > base[k] + 1e-12 for k in rr if _seed(k) in set(args.seeds))),
            'molecules_rr_down': int(sum(rr[k] < base[k] - 1e-12 for k in rr if _seed(k) in set(args.seeds)))}
        out['by_tau'][str(tau)] = rep
        print_report(f'gate tau {tau}', rep)
        print(f'  gate: {json.dumps(rep["gate"])}', flush=True)
    return out


def perm_reports(rr: dict, rr_perm: dict, cname: dict, truth: dict, seeds=None, n_boot: int = 2000) -> dict:
    """Per permuted group: pair_report(intact, permuted), i.e. permuted - intact (negative = the group helps)."""
    return {g: pair_report(rr, rp, cname, truth, seeds, None, n_boot) for g, rp in rr_perm.items()}


def cmd_perm(args) -> dict:
    run = json.loads(Path(args.run).read_text())
    mols = load_molecules(args.topn)
    cname, truth = dict(zip(mols['key'], mols['cname'])), dict(zip(mols['key'], mols['truth']))
    rep = perm_reports(run['rr'], run['rr_perm'], cname, truth, args.seeds, args.n_boot)
    for g, r in rep.items():
        print_report(f'permute {g} ({run["perm_groups"][g]}) - intact', r)
    return {'run': args.run, 'groups': run['perm_groups'], 'by_group': rep}


def gate_rr(ra: dict, rb: dict, hit) -> dict:
    """Gated ranker, per molecule present in both: the reference's rr (A) when the molecule is in `hit`, the
    candidate's (B) otherwise. Exact: a molecule's list depends only on its own scores."""
    hit = set(hit)
    return {k: (ra[k] if k in hit else rb[k]) for k in ra if k in rb}


def cmd_gatepair(args) -> dict:
    """Gated ranker (B below --tau, A at or above) against A, for each (A, B) pair given."""
    mols = load_molecules(args.topn)
    cname, truth = dict(zip(mols['key'], mols['cname'])), dict(zip(mols['key'], mols['truth']))
    hit = set(mols.loc[mols['lib_cos_max'] >= args.tau, 'key'])
    sel = mols[mols['seed'].isin(args.seeds)]
    sides = {'hit': sel[sel['lib_cos_max'] >= args.tau]['cname'].value_counts().sort_index().to_dict(),
             'not_hit': sel[sel['lib_cos_max'] < args.tau]['cname'].value_counts().sort_index().to_dict()}
    print(f'molecules per side of the gate (best lib_cos >= {args.tau}), seeds {args.seeds}: {json.dumps(sides)}')
    out = {'tau': args.tau, 'seeds': args.seeds, 'molecules_by_side': sides, 'pairs': {}}
    for spec in args.pairs:
        name, _, rest = spec.partition('=')
        fa, _, fb = rest.partition(',')
        ra, rb = json.loads(Path(fa).read_text())['rr'], json.loads(Path(fb).read_text())['rr']
        g = gate_rr(ra, rb, hit)
        rep = pair_report(ra, g, cname, truth, args.seeds, {f'hit{int(round(args.tau * 100)):03d}': hit}, args.n_boot)
        rep = {'a': fa, 'b': fb, **rep}
        print_report(f'{name}: gated (B below {args.tau}, A above) - A', rep)
        out['pairs'][name] = rep
    return out


def cmd_pair(args) -> dict:
    a, b = json.loads(Path(args.a).read_text()), json.loads(Path(args.b).read_text())
    mols = load_molecules(args.topn)
    cname, truth = dict(zip(mols['key'], mols['cname'])), dict(zip(mols['key'], mols['truth']))
    strata = {'hit080': set(mols.loc[mols['lib_cos_max'] >= HIT_TAU, 'key'])}
    rep = pair_report(a['rr'], b['rr'], cname, truth, args.seeds, strata, args.n_boot)
    rep = {'a': args.a, 'b': args.b, **rep}
    print_report(f'{Path(args.b).name} - {Path(args.a).name}', rep)
    return rep


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gate')
    g.add_argument('--oof', required=True)
    g.add_argument('--taus', nargs='+', type=float, default=[0.90, 0.95])
    g.add_argument('--ref', default=None)
    p = sub.add_parser('pair')
    p.add_argument('--a', required=True)
    p.add_argument('--b', required=True)
    q = sub.add_parser('gatepair')
    q.add_argument('--pairs', nargs='+', required=True, help='name=A.json,B.json (A reference, B candidate)')
    q.add_argument('--tau', type=float, default=HIT_TAU)
    r = sub.add_parser('perm')
    r.add_argument('--run', required=True, help='ltr_union_cv.py output with rr_perm (--permute --perm-groups)')
    for s in (g, p, q, r):
        s.add_argument('--topn', nargs='+', required=True)
        s.add_argument('--seeds', nargs='+', type=int, required=True)
        s.add_argument('--n-boot', type=int, default=2000)
        s.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        sys.exit(f'{args.out} exists; refusing to overwrite')
    rep = {'gate': cmd_gate, 'pair': cmd_pair, 'gatepair': cmd_gatepair, 'perm': cmd_perm}[args.cmd](args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1, default=float))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
