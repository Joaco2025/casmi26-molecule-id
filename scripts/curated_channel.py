"""Curated natural-product channel, read in the harness (E4 resources, data/external/SOURCES.md).

The public notebook lineage uses a small curated NP pool as its primary channel and PubChem as a gated secondary one.
This script (1) builds membership sets by InChIKey first block for LOTUS, PubChemLite, ChEBI and LIPID MAPS plus
per-structure LOTUS counts, and (2) measures on the production ranker's out-of-fold scores how often truths, rank-1
answers and top-25 candidates are curated, and what curated-first reorders would do (paired cluster bootstrap per
class and v3.2-weighted, rank 1 locked and free).

  curated_channel.py build --external data/external --out data/artifacts/curated_e4_v1
  curated_channel.py analyze --scores runs/2250563/oof.parquet --curated data/artifacts/curated_e4_v1 \
      --candidates data/artifacts/candidates.parquet --out reports/lessons/curated_channel_<job>.json

Caveat: harness truths always come from train (public spectral libraries), which are themselves biased towards
curated, well-documented compounds; a curated flag therefore looks better here than on the hidden test."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

KEYS = ['variant', 'seed', 'molecule_id']
MAX_OUT = 25
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
SETS = ['in_lotus', 'in_pcl', 'in_chebi', 'in_lmsd', 'in_coconut', 'cur4', 'cur5']
SRC = {'lotus': 'lotus/260413_frozen.csv.gz', 'pcl': 'pubchemlite/PubChemLite_exposomics_20260925.csv',
       'chebi': 'chebi/chebi.sdf.gz', 'lmsd': 'lipidmaps/lipidmaps_ids_cc0.tsv'}


# ---------------------------------------------------------------- membership sets
def ik14_of(key):
    """First block of an InChIKey (upper case), None for anything that is not a 14-letter block."""
    if not isinstance(key, str):
        return None
    b = key.strip().split('-')[0].upper()
    return b if len(b) == 14 and b.isalpha() else None


def chebi_ik14(path) -> set:
    """InChIKey first blocks of a (gzipped) ChEBI SDF: the line after each '> <INCHIKEY>' tag."""
    out, take = set(), False
    with gzip.open(path, 'rt', errors='replace') as f:
        for line in f:
            if take:
                k = ik14_of(line)
                if k:
                    out.add(k)
                take = False
            elif line.startswith('> ') and '<INCHIKEY>' in line.upper():
                take = True
    return out


def lotus_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per first block: number of distinct references (reference_doi) and organisms (organism_name)."""
    d = pd.DataFrame({'ik14': df['structure_inchikey'].map(ik14_of), 'ref': df['reference_doi'],
                      'org': df['organism_name']}).dropna(subset=['ik14'])
    g = d.groupby('ik14')
    return pd.DataFrame({'lotus_refs': g['ref'].nunique(), 'lotus_orgs': g['org'].nunique()}).reset_index()


def membership_table(sets: dict, lotus: pd.DataFrame) -> pd.DataFrame:
    """One row per first block in any source: in_lotus, in_pcl, in_chebi, in_lmsd, lotus_refs, lotus_orgs."""
    lot = set(lotus['ik14'])
    keys = sorted(lot | set().union(*sets.values()))
    t = pd.DataFrame({'ik14': keys})
    t['in_lotus'] = t['ik14'].isin(lot)
    for name in ('pcl', 'chebi', 'lmsd'):
        t[f'in_{name}'] = t['ik14'].isin(sets.get(name, set()))
    t = t.merge(lotus, on='ik14', how='left')
    for c in ('lotus_refs', 'lotus_orgs'):
        t[c] = t[c].fillna(0).astype('int32')
    return t[['ik14', 'in_lotus', 'in_pcl', 'in_chebi', 'in_lmsd', 'lotus_refs', 'lotus_orgs']]


def build(external: Path, out: Path):
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    lot_raw = pd.read_csv(external / SRC['lotus'], usecols=['structure_inchikey', 'organism_name', 'reference_doi'])
    lot = lotus_counts(lot_raw)
    pcl_raw = pd.read_csv(external / SRC['pcl'], usecols=['FirstBlock'])
    pcl = set(pcl_raw['FirstBlock'].map(ik14_of).dropna())
    chebi = chebi_ik14(external / SRC['chebi'])
    lm_raw = pd.read_csv(external / SRC['lmsd'], sep='\t', usecols=['inchi_key'])
    lmsd = set(lm_raw['inchi_key'].map(ik14_of).dropna())
    t = membership_table({'pcl': pcl, 'chebi': chebi, 'lmsd': lmsd}, lot)
    out.mkdir(parents=True)
    t.to_parquet(out / 'curated.parquet', index=False)
    info = {'sources': {k: str(external / v) for k, v in SRC.items()},
            'raw_rows': {'lotus_triplets': len(lot_raw), 'pcl': len(pcl_raw), 'lmsd': len(lm_raw)},
            'ik14': {'lotus': len(lot), 'pcl': len(pcl), 'chebi': len(chebi), 'lmsd': len(lmsd), 'union': len(t)},
            'columns': list(t.columns)}
    (out / 'build.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1), flush=True)


# ---------------------------------------------------------------- reorders
def identity_rows(g: pd.DataFrame, flag_cols: list) -> pd.DataFrame:
    """Rows collapsed to identities, best cv first; flags are OR-ed over the rows of an identity."""
    g = g.sort_values('cv', ascending=False, kind='stable')
    agg = g.groupby('ident', sort=False)[flag_cols].any() if flag_cols else None
    first = g.drop_duplicates('ident')[['ident', 'cv'] + [c for c in g.columns if c not in flag_cols + ['ident', 'cv']]]
    first = first.reset_index(drop=True)
    if flag_cols:
        first = first.join(agg, on='ident')
    return first


def zscore(x) -> np.ndarray:
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def _lock(order: np.ndarray, lock: bool) -> np.ndarray:
    if not lock or len(order) == 0:
        return order
    return np.concatenate([[0], order[order != 0]])


def hard_order(curated, lock: bool) -> np.ndarray:
    """Curated identities first, each group in its original order."""
    f = np.asarray(curated, bool)
    idx = np.arange(len(f))
    return _lock(np.concatenate([idx[f], idx[~f]]), lock)


def soft_order(z, bonus, lock: bool) -> np.ndarray:
    """Order by z + bonus (stable)."""
    s = np.asarray(z, float) + np.asarray(bonus, float)
    return _lock(np.argsort(-s, kind='stable'), lock)


def gate_order(z, curated, m: float, lock: bool) -> np.ndarray:
    """Gated channel: a non-curated identity stays above the best curated one only if its z exceeds the latter's
    by more than m; everything else keeps its original order below the best curated one."""
    z, f = np.asarray(z, float), np.asarray(curated, bool)
    if not f.any():
        return _lock(np.arange(len(z)), lock)
    b = int(np.flatnonzero(f)[np.argmax(z[f])])
    above = [i for i in range(len(z)) if not f[i] and z[i] > z[b] + m]
    head = above + [b]
    seen = set(head)
    rest = [i for i in range(len(z)) if i not in seen]
    return _lock(np.array(head + rest), lock)


def rr(order_ident, truth, k: int = MAX_OUT) -> float:
    for r, i in enumerate(order_ident[:k]):
        if i == truth:
            return 1.0 / (r + 1)
    return 0.0


# ---------------------------------------------------------------- analysis
def load_flags(df: pd.DataFrame, curated: Path, candidates: str) -> pd.DataFrame:
    from casmi.metric import std_ik14
    smi = df['smiles'].drop_duplicates()
    std = dict(zip(smi, map(std_ik14, smi)))
    df['ik14_std'] = df['smiles'].map(std)
    t = pd.read_parquet(curated / 'curated.parquet')
    want = set(df['ik14_std'].dropna()) | set(df['ident'].dropna())
    coco = set()
    for b in pq.ParquetFile(candidates).iter_batches(columns=['ik14', 'in_coconut'], batch_size=2_000_000):
        d = b.to_pandas()
        coco.update(d.loc[d['in_coconut'] & d['ik14'].isin(want), 'ik14'])
    t = t[t['ik14'].isin(want)].set_index('ik14')
    for c in ('in_lotus', 'in_pcl', 'in_chebi', 'in_lmsd'):
        s = set(t.index[t[c].to_numpy()])
        df[c] = df['ik14_std'].isin(s) | df['ident'].isin(s)
    df['in_coconut'] = df['ik14_std'].isin(coco) | df['ident'].isin(coco)
    refs = t['lotus_refs']
    df['lotus_refs'] = np.maximum(df['ik14_std'].map(refs).fillna(0).to_numpy(),
                                  df['ident'].map(refs).fillna(0).to_numpy())
    df['cur4'] = df['in_lotus'] | df['in_pcl'] | df['in_chebi'] | df['in_lmsd']
    df['cur5'] = df['cur4'] | df['in_coconut']
    df['np'] = df['in_lotus'] | df['in_coconut']
    return df


def configs(lams=(0.25, 0.5, 1.0, 2.0), margins=(0.5, 1.0, 2.0)) -> dict:
    """name -> (kind, flag column, parameter); every one is run locked and free."""
    c = {}
    for f in ('cur4', 'cur5', 'in_lotus'):
        c[f'hard_{f}'] = ('hard', f, None)
        for lam in lams:
            c[f'soft_{f}_l{lam:g}'] = ('soft', f, lam)
    for lam in lams:
        c[f'lineage_l{lam:g}'] = ('lineage', 'np', lam)
    for f in ('cur4', 'cur5'):
        for m in margins:
            c[f'gate_{f}_m{m:g}'] = ('gate', f, m)
    return c


def molecule_orders(u: pd.DataFrame, cfg: dict) -> dict:
    """rr of every config (locked and free) for one molecule's identity rows."""
    ids = u['ident'].to_numpy()
    truth = u['truth'].iat[0]
    z = zscore(u['cv'].to_numpy(float))
    out = {'base': rr(ids, truth)}
    for name, (kind, f, p) in cfg.items():
        fl = u[f].to_numpy(bool)
        for lock in (False, True):
            if kind == 'hard':
                o = hard_order(fl, lock)
            elif kind == 'soft':
                o = soft_order(z, p * fl, lock)
            elif kind == 'lineage':
                o = soft_order(z, p * (1.0 * fl + 0.5 * np.log1p(u['lotus_refs'].to_numpy(float))), lock)
            else:
                o = gate_order(z, fl, p, lock)
            out[f'{name}_{"lock" if lock else "free"}'] = rr(ids[o], truth)
    return out


def analyze(args):
    from casmi.lbstats import class_weighted_bootstrap, weighted_score
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    df = pd.read_parquet(args.scores, columns=KEYS + ['cname', 'ident', 'smiles', 'truth', 'cv'])
    df = df.sort_values(KEYS + ['cv'], ascending=[True, True, True, False], kind='stable')
    df = df.groupby(KEYS, sort=False).head(args.top).reset_index(drop=True)
    print(f'{len(df):,} rows, {df.groupby(KEYS).ngroups:,} molecules', flush=True)
    df = load_flags(df, Path(args.curated), args.candidates)
    flag_cols = SETS + ['np']
    print('row-level flag shares: ' + ', '.join(f'{c} {df[c].mean():.3f}' for c in flag_cols), flush=True)
    cfg = configs()
    rrs, cls_of, cluster, mem = {}, {}, {}, []
    for (v, seed, mid), g in df.groupby(KEYS, sort=False):
        key = f'{v}:{seed}:{mid}'
        u = identity_rows(g[['ident', 'cv', 'truth', 'lotus_refs'] + flag_cols], flag_cols)
        u['lotus_refs'] = g.groupby('ident')['lotus_refs'].max().reindex(u['ident']).to_numpy()
        truth = u['truth'].iat[0]
        cls_of[key] = g['cname'].iat[0]
        cluster[key] = truth if isinstance(truth, str) else key
        for c, x in molecule_orders(u, cfg).items():
            rrs.setdefault(c, {})[key] = x
        ids = u['ident'].to_numpy()
        hit = ids == truth
        rec = {'key': key, 'cname': cls_of[key], 'truth_in': bool(hit.any()), 'top1_ok': bool(len(ids) and hit[0])}
        top = u.head(MAX_OUT)
        for c in SETS:
            rec[f'truth_{c}'] = bool(u.loc[hit, c].any()) if hit.any() else np.nan
            rec[f'top1_{c}'] = bool(u[c].iat[0]) if len(u) else np.nan
            rec[f'top25_{c}'] = float(top[c].mean()) if len(top) else np.nan
        mem.append(rec)
    mem = pd.DataFrame(mem)
    classes = sorted(set(cls_of.values()))

    rep = {'args': vars(args), 'n': len(cls_of), 'weights_v32': W_V32, 'membership': {}, 'wrong_top1': {},
           'base': {}, 'configs': {}}
    for c in classes:
        g = mem[mem['cname'] == c]
        gi = g[g['truth_in']]
        rep['membership'][c] = {
            'n': int(len(g)), 'truth_in_top': int(len(gi)),
            **{f'truth_{s}': float(gi[f'truth_{s}'].astype(float).mean()) if len(gi) else None for s in SETS},
            **{f'top1_{s}': float(g[f'top1_{s}'].astype(float).mean()) for s in SETS},
            **{f'top25_{s}': float(g[f'top25_{s}'].mean()) for s in SETS}}
        w = gi[~gi['top1_ok']]
        rep['wrong_top1'][c] = {'n': int(len(w)), **{
            f'{s}_{k}': float(x.mean()) if len(w) else None for s in ('cur4', 'cur5') for k, x in (
                ('truth_cur_winner_not', w[f'truth_{s}'].astype(bool) & ~w[f'top1_{s}'].astype(bool)),
                ('winner_cur_truth_not', w[f'top1_{s}'].astype(bool) & ~w[f'truth_{s}'].astype(bool)),
                ('both', w[f'truth_{s}'].astype(bool) & w[f'top1_{s}'].astype(bool)))}}

    def by_class(r):
        return {k: float(np.mean([x for m, x in r.items() if cls_of[m] == k])) for k in classes}

    rep['base'] = {'by_class': by_class(rrs['base']), 'v32': weighted_score(rrs['base'], cls_of, W_V32)}
    print('\n| set | ' + ' | '.join(classes) + ' |\n' + '|---' * (len(classes) + 1) + '|')
    for s in SETS:
        for k in ('truth', 'top1', 'top25'):
            print(f'| {k}_{s} | ' + ' | '.join(f'{rep["membership"][c][f"{k}_{s}"]:.3f}'
                                                if rep['membership'][c][f'{k}_{s}'] is not None else '-'
                                                for c in classes) + ' |')
    print(json.dumps(rep['wrong_top1'], indent=1), flush=True)
    print(f'\nbase v3.2 {rep["base"]["v32"]:.4f} ' + json.dumps(rep['base']['by_class']), flush=True)
    print('\n| config | v3.2 Δ [IC95] | ' + ' | '.join(f'{k} Δ' for k in classes) + ' |')
    print('|---' * (len(classes) + 2) + '|')
    for c in [k for k in rrs if k != 'base']:
        b = class_weighted_bootstrap(rrs['base'], rrs[c], cls_of, W_V32, n=args.n_boot, clusters=cluster)
        per = {k: class_weighted_bootstrap(rrs['base'], rrs[c], cls_of, {k: 1.0}, n=args.n_boot, clusters=cluster)
               for k in classes}
        rep['configs'][c] = {'by_class': by_class(rrs[c]), 'v32_delta': b, 'class_delta': per}
        print(f'| {c} | {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}] | '
              + ' | '.join(f'{per[k]["diff"]:+.4f} [{per[k]["lo"]:+.4f}, {per[k]["hi"]:+.4f}]' for k in classes)
              + ' |', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(f'-> {out}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--external', default='data/external')
    b.add_argument('--out', required=True)
    a = sub.add_parser('analyze')
    a.add_argument('--scores', required=True)
    a.add_argument('--curated', required=True)
    a.add_argument('--candidates', required=True)
    a.add_argument('--top', type=int, default=50)
    a.add_argument('--n-boot', type=int, default=1000)
    a.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.cmd == 'build':
        build(Path(args.external), Path(args.out))
    else:
        analyze(args)


if __name__ == '__main__':
    main()
