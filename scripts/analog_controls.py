"""Controls for the analog-propagation gain on class 2b (diagnostic only; nothing here feeds the ranker).

(a) per 2b molecule: truth rank, rank-1 candidate vs the analog neighbours, analog_score of truth vs rank-1,
    max Tanimoto(truth, neighbours), in_coconut / in_train flags of truth and rank-1 (never used as features);
    asserts that no neighbour has the truth identity; Tanimoto(truth, neighbour) == 1 is only reported (count + ids).
(b) NEGATIVE CONTROL: neighbour sets are permuted among 2b queries of similar precursor mass (blocks of --block
    molecules sorted by mass) and the molecules are re-ranked. If c2b stays far above honest, the analog gain is
    "resembles the library" and not spectral analogy.
(d) per-molecule reciprocal ranks of every config go to --out (rr_<config>.json); prints the c2b rr histogram.
"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.analogs import AnalogIndex, analog_score  # noqa: E402
from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.diagnostics import permute_in_blocks, truth_rank  # noqa: E402
from casmi.fingerprints import morgan_packed, tanimoto_matrix  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity, std_ik14  # noqa: E402
from casmi.ranker import RankWeights, _pool, analog_neighbours, molecule_mass, rank_molecule  # noqa: E402
from casmi.validation import Holdout, reciprocal_ranks  # noqa: E402

_S = {}
RANK_BINS = [('1', 1, 1), ('2', 2, 2), ('3', 3, 3), ('4-5', 4, 5), ('6-10', 6, 10), ('11-25', 11, 25)]
RR_EDGES = [0.0, 1e-9, 0.05, 0.1, 0.2, 0.5, 0.999999, 1.01]


class FixedNeighbours:
    """Stands in for AnalogIndex: returns precomputed neighbours (so they can be permuted between molecules)."""

    def __init__(self, df):
        self.df = df

    def query(self, spectra, mode, lib, exclude_ik=None):
        return self.df


def _neighbours(item):
    mid, group = item
    return mid, analog_neighbours(group, _S['analogs'], _S['lib'], _S['h'].exclude_lib_ik.get(mid))


def _rank(task):
    cfg, mid, neigh_mid = task
    h, g, w = _S['h'], _S['groups'][mid], _S['weights'][cfg]
    analogs = FixedNeighbours(_S['neigh'][neigh_mid]) if w.analog != 0 else None
    try:
        out = rank_molecule(g, _S['lib'], _S['idx'], tau=_S['tau'], exclude_rows=h.exclude_rows.get(mid),
                            exclude_ik14=h.exclude_ik14.get(mid), exclude_ident=h.exclude_ident.get(mid),
                            weights=w, analogs=analogs, exclude_lib_ik=h.exclude_lib_ik.get(mid))
    except Exception as exc:  # noqa: BLE001 - diagnostic run must finish; the failure is reported
        print(f'rank failed {mid}: {exc!r}', file=sys.stderr, flush=True)
        out = []
    return cfg, mid, out


def _flags(pool, smiles):
    """(in_coconut, in_train) of a SMILES via its std ik14 row in the mass pool; None when not in the pool."""
    key = std_ik14(smiles)
    rows = pool[pool['ik14'] == key] if key is not None else pool.iloc[:0]
    if not len(rows):
        return None, None
    return bool(rows['in_coconut'].iloc[0]), (bool(rows['in_train'].iloc[0]) if 'in_train' in rows else None)


def molecule_diag(mid, group, truth, ranked, neigh, idx, exclude_ik14) -> dict:
    """Control (a) numbers for one molecule given its analog=w ranked list and neighbour table."""
    t_id = identity(truth)
    n_ids = [identity(s) for s in neigh['smiles']]
    n_ik14 = {std_ik14(s) for s in neigh['smiles']}
    top = ranked[0] if ranked else None
    row = {'molecule_id': mid, 'truth_rank': truth_rank(ranked, truth), 'n_neigh': int(len(neigh)),
           'truth_is_neighbour': bool(t_id is not None and t_id in n_ids),
           'truth_ik14_is_neighbour': bool(std_ik14(truth) in n_ik14),
           'rank1_is_neighbour': bool(top is not None and identity(top) in n_ids),
           'rank1_is_truth': bool(top is not None and identity(top) == t_id)}
    pool = _pool(idx, molecule_mass(group), exclude_ik14)
    row['truth_in_coconut'], row['truth_in_train'] = _flags(pool, truth)
    row['rank1_in_coconut'], row['rank1_in_train'] = _flags(pool, top) if top else (None, None)
    if len(neigh):
        n_fps = morgan_packed(neigh['smiles'].tolist())
        mcos = neigh['mcos'].to_numpy(float)
        cand = morgan_packed([truth] + ([top] if top else []))
        t = tanimoto_matrix(n_fps, cand)
        sc = analog_score(cand, n_fps, mcos)
        row['max_tanimoto_truth'] = float(t[:, 0].max())
        row['analog_score_truth'] = float(sc[0])
        row['analog_score_rank1'] = float(sc[1]) if top else None
        row['max_tanimoto_rank1'] = float(t[:, 1].max()) if top else None
        row['mean_mcos'] = float(mcos.mean())
    else:
        row.update(max_tanimoto_truth=0.0, analog_score_truth=0.0, analog_score_rank1=None,
                   max_tanimoto_rank1=None, mean_mcos=0.0)
    return row


def rank_hist(ranks) -> dict:
    ranks = list(ranks)
    out = {name: int(sum(lo <= r <= hi for r in ranks if r is not None)) for name, lo, hi in RANK_BINS}
    out['>25_or_absent'] = int(sum(r is None for r in ranks))
    return out


def rr_hist(rr) -> dict:
    h, _ = np.histogram(np.asarray(list(rr), float), bins=RR_EDGES)
    names = ['0', '(0,0.05)', '[0.05,0.1)', '[0.1,0.2)', '[0.2,0.5)', '[0.5,1)', '1']
    return {n: int(v) for n, v in zip(names, h)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdout', default='data/artifacts/holdout_v2_s0_reduced')
    ap.add_argument('--candidates', default='data/artifacts/candidates_reduced.parquet')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', nargs='+', default=['pop=1,coconut=0,lib=2,analog=0', 'pop=1,coconut=0,lib=2,analog=3',
                                                      'pop=1,coconut=0,lib=2,analog=10'])
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--block', type=int, default=10)
    ap.add_argument('--perm-seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default='controls')
    ap.add_argument('--out', default='runs/analog_controls')
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    h = Holdout.load(args.holdout)
    q = h.queries[h.queries['cls'] == 4]
    groups = {m: g for m, g in q.groupby('molecule_id', sort=True)}
    truth = {m: g['truth_smiles'].iat[0] for m, g in groups.items()}
    _S.update(h=h, idx=CandidateIndex(args.candidates), lib=SpectralLibrary.load(args.library, mmap=True),
              analogs=AnalogIndex.load(args.analogs, mmap=True), groups=groups, tau=args.tau,
              weights={s: RankWeights.parse(s) for s in args.weights})
    ctx = mp.get_context('fork')
    with ctx.Pool(args.workers) as pool:
        _S['neigh'] = dict(pool.map(_neighbours, list(groups.items()), chunksize=1))
    print(f'2b molecules={len(groups)} neighbours computed; mean n_neigh='
          f'{np.mean([len(v) for v in _S["neigh"].values()]):.1f}', flush=True)

    mids = sorted(groups, key=lambda m: molecule_mass(groups[m]) or 0.0)
    runs = {}   # run name -> {mid: ranked}
    tasks, names = [], []
    for spec in args.weights:
        tasks += [(spec, m, m) for m in mids]
        names.append(spec)
    analog_specs = [s for s in args.weights if _S['weights'][s].analog != 0]
    for seed in args.perm_seeds:
        perm = permute_in_blocks(mids, block=args.block, seed=seed)
        for spec in analog_specs:
            tag = f'{spec}|perm{seed}'
            tasks += [((spec, tag), m, perm[m]) for m in mids]
    # tasks for permuted runs carry (spec, run-name); normalise
    norm = []
    for (cfg, m, nm) in tasks:
        norm.append((cfg[0], m, nm, cfg[1]) if isinstance(cfg, tuple) else (cfg, m, nm, cfg))
    with ctx.Pool(args.workers) as pool:
        res = pool.map(_rank, [(c, m, nm) for c, m, nm, _ in norm], chunksize=4)
    for (c, m, nm, run), (_, _, ranked) in zip(norm, res):
        runs.setdefault(run, {})[m] = ranked

    summary = {'holdout': args.holdout, 'molecules': len(mids), 'block': args.block, 'runs': {}}
    rr_saved = {}
    for run, ranked in runs.items():
        rr = reciprocal_ranks({m: ranked[m] for m in mids}, truth)
        rr_saved[run] = rr
        ranks = [truth_rank(ranked[m], truth[m]) for m in mids]
        summary['runs'][run] = {'c2b': float(np.mean(list(rr.values()))), 'recall25': float(np.mean([r is not None for r in ranks])),
                                'truth_rank_hist': rank_hist(ranks), 'rr_hist': rr_hist(rr.values())}
        print(f'[{run}] c2b={summary["runs"][run]["c2b"]:.4f} recall25={summary["runs"][run]["recall25"]:.3f} '
              f'rank_hist={summary["runs"][run]["truth_rank_hist"]} rr_hist={summary["runs"][run]["rr_hist"]}', flush=True)
    for spec in analog_specs:
        vals = [summary['runs'][f'{spec}|perm{s}']['c2b'] for s in args.perm_seeds]
        summary['runs'][spec]['perm_c2b_mean'] = float(np.mean(vals))
        print(f'[{spec}] c2b real={summary["runs"][spec]["c2b"]:.4f} permuted(seeds {args.perm_seeds})='
              f'{[round(v, 4) for v in vals]} mean={np.mean(vals):.4f} honest={summary["runs"][args.weights[0]]["c2b"]:.4f}',
              flush=True)

    summary['diag'] = {}
    for spec in analog_specs:
        rows = [molecule_diag(m, groups[m], truth[m], runs[spec][m], _S['neigh'][m], _S['idx'], h.exclude_ik14.get(m))
                for m in mids]
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f'diag_{spec.replace(",", "_").replace("=", "")}.csv', index=False)
        d = {'truth_is_neighbour': int(df['truth_is_neighbour'].sum()),
             'truth_ik14_is_neighbour': int(df['truth_ik14_is_neighbour'].sum()),
             'tanimoto_eq_1': int((df['max_tanimoto_truth'] >= 0.9999).sum()),
             'tanimoto_eq_1_molecules': df.loc[df['max_tanimoto_truth'] >= 0.9999, 'molecule_id'].tolist(),
             'rank1_is_neighbour': float(df['rank1_is_neighbour'].mean()),
             'rank1_is_truth': float(df['rank1_is_truth'].mean()),
             'truth_in_coconut': float(df['truth_in_coconut'].astype(float).mean()),
             'rank1_in_coconut': float(df['rank1_in_coconut'].astype(float).mean()),
             'truth_in_train': float(df['truth_in_train'].astype(float).mean()),
             'rank1_in_train': float(df['rank1_in_train'].astype(float).mean()),
             'max_tanimoto_truth_median': float(df['max_tanimoto_truth'].median()),
             'max_tanimoto_rank1_median': float(df['max_tanimoto_rank1'].median()),
             'analog_score_truth_median': float(df['analog_score_truth'].median()),
             'analog_score_rank1_median': float(df['analog_score_rank1'].median()),
             'rank1_beats_truth_score': float((df['analog_score_rank1'] > df['analog_score_truth']).mean())}
        wrong = df[~df['rank1_is_truth']]
        d['wrong_rank1_is_neighbour'] = float(wrong['rank1_is_neighbour'].mean()) if len(wrong) else None
        summary['diag'][spec] = d
        print(f'[diag {spec}] {json.dumps(d)}', flush=True)

    for run, rr in rr_saved.items():
        (out_dir / f'rr_{run.replace(",", "_").replace("=", "").replace("|", "_")}.json').write_text(json.dumps(rr))
    rep = Path('reports') / f'analog_controls_{dt.date.today().isoformat()}_{args.tag}.json'
    rep.write_text(json.dumps(summary, indent=2))
    print('wrote', rep, flush=True)
    for spec, d in summary['diag'].items():   # asserts last, so the numbers are saved even if one trips
        assert d['truth_is_neighbour'] == 0, f'{spec}: {d["truth_is_neighbour"]} neighbours with the truth identity'
    print('assertion passed: no neighbour has the truth identity (Tanimoto == 1 is only reported: isomer fingerprint collisions are not leaks)')


if __name__ == '__main__':
    main()
