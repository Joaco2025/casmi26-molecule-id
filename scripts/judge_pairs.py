"""Truth-vs-leader pairs of an out-of-fold ranker list and how often a judge prefers the truth (cut A of
reports/lessons/judge_hard_negatives_2026-12-01.md).

  judge_pairs.py rows --scores runs/2251291/oof_D.parquet --ice v31=a.parquet,b.parquet v2h=... \
      --classes v31:c2p v2h:c2 --seeds 0 1 2 --out runs/$ID/pairs
      -> out/pairs.parquet (one row per molecule whose truth is in 2..25: truth and leader SMILES, ICEBERG scores)
         out/rows.parquet  (variant, seed, molecule_id, smiles: the rows to score with judge_score.py --rows)
  judge_pairs.py measure --pairs runs/$ID/pairs/pairs.parquet --judge v31=s31.parquet v2h=s2h.parquet \
      --cols J512 JHN --out reports/lessons/x.json

Pairs follow scripts/base_model_sizing.py: truth rank over all rows (identities deduplicated) in 2..25, leader = first
identity of the production list (weak_group_anatomy.production_list); each identity is represented by its row with
the best ranker score. A judge prefers the truth when its score is strictly higher than the leader's; pairs with a
missing score are dropped for that judge. ICEBERG coverage = both SMILES have a finite ICEBERG score."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from base_model_sizing import tranche, truth_rank  # noqa: E402
from weak_group_anatomy import KEYS, production_list  # noqa: E402


def pair_of_molecule(g: pd.DataFrame):
    """{'rank', 'truth_smiles', 'leader_smiles'} when the truth is in 2..25, else None. `g`: rows of one molecule with
    ident, smiles, cv, truth."""
    ids = [x if isinstance(x, str) else None for x in g['ident'].tolist()]
    t = g['truth'].iat[0]
    truth = t if isinstance(t, str) else None
    cv = g['cv'].to_numpy(float)
    rank = truth_rank(ids, cv, truth)
    if tranche(rank) != 'c_2_25':
        return None
    leader = production_list(ids, cv)[0]
    best = {}
    for i in np.argsort(-cv, kind='stable'):
        if ids[i] is not None and ids[i] not in best:
            best[ids[i]] = g['smiles'].iat[i]
    return {'rank': int(rank), 'truth_smiles': best[truth], 'leader_smiles': best[leader]}


def _share_ci(x: np.ndarray, n_boot: int, rng) -> tuple:
    if len(x) == 0:
        return None, None
    b = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def prefer_table(pairs: pd.DataFrame, cols, n_boot: int = 2000, seed: int = 0) -> dict:
    """{class | 'pooled': {'all' | 'ice' | 'no_ice': {'n', col: {'n_scored', 'share', 'ci95'}}}}; `pairs` holds cname,
    ice_cov and per judge col the columns <col>_t (truth) and <col>_l (leader)."""
    rng = np.random.default_rng(seed)
    out = {}
    groups = [(c, pairs[pairs['cname'] == c]) for c in sorted(pairs['cname'].unique())] + [('pooled', pairs)]
    for name, g in groups:
        out[name] = {}
        for stratum, m in (('all', np.ones(len(g), bool)), ('ice', g['ice_cov'].to_numpy(bool)),
                           ('no_ice', ~g['ice_cov'].to_numpy(bool))):
            h = g[m]
            rec = {'n': int(len(h))}
            for col in cols:
                t, ld = h[f'{col}_t'].to_numpy(float), h[f'{col}_l'].to_numpy(float)
                ok = np.isfinite(t) & np.isfinite(ld)
                share, ci = _share_ci((t[ok] > ld[ok]).astype(float), n_boot, rng)
                rec[col] = {'n_scored': int(ok.sum()), 'share': share, 'ci95': ci}
            out[name][stratum] = rec
    return out


def cmd_rows(a):
    from iceberg_fuse_oof import load_ice
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    df = pd.read_parquet(a.scores, columns=KEYS + ['cname', 'ident', 'smiles', 'truth', 'cv'])
    df = df[df['cname'].isin(a.classes) & df['seed'].astype(int).isin(a.seeds)]
    ice = load_ice(dict(s.split('=', 1) for s in a.ice))
    recs = []
    for (v, s, mid), g in df.groupby(KEYS, sort=False):
        p = pair_of_molecule(g)
        if p is None:
            continue
        ic = ice.get((v, s, mid), {})
        it, il = ic.get(p['truth_smiles'], np.nan), ic.get(p['leader_smiles'], np.nan)
        recs.append({'variant': v, 'seed': s, 'molecule_id': mid, 'cname': g['cname'].iat[0], **p,
                     'ice_t': float(it), 'ice_l': float(il), 'ice_cov': bool(np.isfinite(it) and np.isfinite(il))})
    pairs = pd.DataFrame(recs)
    out.mkdir(parents=True)
    pairs.to_parquet(out / 'pairs.parquet', index=False)
    rows = pd.concat([pairs[['variant', 'seed', 'molecule_id', c]].rename(columns={c: 'smiles'})
                      for c in ('truth_smiles', 'leader_smiles')], ignore_index=True)
    rows.to_parquet(out / 'rows.parquet', index=False)
    n_mol = df.groupby(['cname'] + KEYS, sort=False).ngroups
    print(f'molecules {n_mol}, pairs {len(pairs)}; by class {pairs["cname"].value_counts().to_dict()}; '
          f'ICEBERG coverage {pairs["ice_cov"].mean():.3f}', flush=True)


def cmd_measure(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    pairs = pd.read_parquet(a.pairs)
    pairs['molecule_id'] = pairs['molecule_id'].astype(str)
    sc = []
    for spec in a.judge:
        v, p = spec.split('=', 1)
        s = pd.read_parquet(p, columns=['seed', 'molecule_id', 'smiles'] + a.cols)
        sc.append(s.drop_duplicates(['seed', 'molecule_id', 'smiles']).assign(variant=v))
    s = pd.concat(sc, ignore_index=True)
    s['molecule_id'] = s['molecule_id'].astype(str)
    s['seed'] = s['seed'].astype(pairs['seed'].dtype)
    for side, col in (('t', 'truth_smiles'), ('l', 'leader_smiles')):
        r = s.rename(columns={'smiles': col, **{c: f'{c}_{side}' for c in a.cols}})
        pairs = pairs.merge(r, on=['variant', 'seed', 'molecule_id', col], how='left', validate='many_to_one')
    pairs['ICE_t'], pairs['ICE_l'] = pairs['ice_t'], pairs['ice_l']
    cols = a.cols + ['ICE']
    rep = {'args': vars(a), 'n_pairs': int(len(pairs)), 'table': prefer_table(pairs, cols)}
    for name, d in rep['table'].items():
        for stratum, r in d.items():
            print(f'{name:10s} {stratum:7s} n={r["n"]:4d} ' + ' '.join(
                f'{c}={r[c]["share"]:.3f}[{r[c]["ci95"][0]:.3f},{r[c]["ci95"][1]:.3f}](n{r[c]["n_scored"]})'
                if r[c]['share'] is not None else f'{c}=-' for c in cols), flush=True)
    out.write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('rows')
    r.add_argument('--scores', required=True)
    r.add_argument('--ice', nargs='+', required=True, help='variant=a.parquet[,b.parquet]')
    r.add_argument('--classes', nargs='+', default=['v31:c2p', 'v2h:c2'])
    r.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    r.add_argument('--out', required=True)
    m = sub.add_parser('measure')
    m.add_argument('--pairs', required=True)
    m.add_argument('--judge', nargs='+', required=True, help='variant=scores.parquet (judge_score.py --rows)')
    m.add_argument('--cols', nargs='+', required=True)
    m.add_argument('--out', required=True)
    a = ap.parse_args()
    cmd_rows(a) if a.cmd == 'rows' else cmd_measure(a)


if __name__ == '__main__':
    main()
