"""Training rows for the LightGBM LambdaRank reranker: the top `k_max` rule-ranked candidates of every holdout
molecule with their per-candidate features and an identity label, plus recall@K of the candidate frame.

Writes (DIR = --out): rows_<variant>.parquet, fps_<variant>.npy (Morgan packed, row-aligned with the rows),
molecules_<variant>.parquet (one row per molecule) and recall.json (merged across runs of different variants).
`in_train` is never written.
"""
import argparse
import json
import logging
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import BASE_FEATURES, RankWeights, candidate_frame  # noqa: E402
from casmi.validation import CLASS_KEYS, Holdout  # noqa: E402

log = logging.getLogger(__name__)
RECALL_KS = [25, 100, 200, 300, 500, 1000]
K_CHOICES = [100, 200, 300, 500]
_STATE = {}


def _formula(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return CalcMolFormula(mol) if mol is not None else None


def seed_of(path) -> int:
    m = re.search(r'_s(\d+)/?$', str(path))
    return int(m.group(1)) if m else 0


def molecule_rows(group, holdout, mid, lib, idx, weights, analogs, tau, k_max):
    """(rows, summary) for one molecule. rows: first `k_max` of the rule-ordered frame + label / in_first;
    rows.attrs['fps'] is their (n, 32) packed Morgan array (row-aligned). summary: truth_rank (0-based in the FULL
    frame, -1 if absent), truth_in_first, n_frame, first (list)."""
    truth = group['truth_smiles'].iat[0]
    cls = int(group['cls'].iat[0])
    first, frame = candidate_frame(group, lib, idx, tau, holdout.exclude_rows.get(mid), holdout.exclude_ik14.get(mid),
                                   weights, analogs, holdout.exclude_lib_ik.get(mid))
    truth_ident, truth_formula = identity(truth), _formula(truth)
    label = np.zeros(len(frame), np.int8)
    if truth_ident is not None:   # identity only where the truth can live: same formula, or outside the mass pool
        check = np.flatnonzero(((frame['formula'] == truth_formula) | (frame['in_pool'] == 0)).to_numpy())
        smiles = frame['smiles'].to_numpy()
        for i in check:
            if identity(smiles[i]) == truth_ident:
                label[i] = 1
    hit = np.flatnonzero(label)
    truth_rank = int(hit[0]) if len(hit) else -1
    first_set = set(first)
    rows = frame.iloc[:k_max][['smiles', 'fp_row'] + BASE_FEATURES].copy()
    rows['label'] = label[:k_max]
    rows['in_first'] = rows['smiles'].isin(first_set).astype(np.int8)
    rows.insert(0, 'cls', cls)
    rows.insert(0, 'truth_ident', truth_ident)
    rows.insert(0, 'molecule_id', mid)
    rows.attrs['fps'] = frame.attrs['fps'][rows['fp_row'].to_numpy()]
    rows['fp_row'] = np.arange(len(rows))
    summ = {'molecule_id': mid, 'cls': cls, 'truth_ident': truth_ident, 'truth_rank': truth_rank,
            'truth_in_first': bool(truth_ident is not None and any(identity(s) == truth_ident for s in first)),
            'n_frame': int(len(frame)), 'first': list(first)}
    return rows, summ


def recall_at_k(ranks, k) -> float:
    """Fraction of molecules whose truth sits in the first k frame positions (k=None: anywhere in the frame)."""
    r = np.asarray(ranks, int)
    if len(r) == 0:
        return 0.0
    return float(np.mean((r >= 0) if k is None else ((r >= 0) & (r < k))))


def recall_table(molecules: pd.DataFrame) -> dict:
    """{class key or 'all': {str(K): recall, ..., 'all_frame': recall anywhere, 'n': molecules}}."""
    out = {}
    groups = {CLASS_KEYS[c]: d for c, d in molecules.groupby('cls')}
    groups['all'] = molecules
    for key, d in groups.items():
        t = {str(k): recall_at_k(d['truth_rank'], k) for k in RECALL_KS}
        t['frame'] = recall_at_k(d['truth_rank'], None)
        t['n'] = int(len(d))
        out[key] = t
    return out


def choose_k(table: dict) -> int:
    """Smallest K in {100,200,300,500} with recall@K >= recall@1000 - 0.01 in c2 and c2b; else 500."""
    for k in K_CHOICES:
        if all(table[c][str(k)] >= table[c]['1000'] - 0.01 - 1e-9 for c in ('c2', 'c2b')):
            return k
    return 500


def _work(mid):
    try:
        group = _STATE['groups'][mid]
        rows, summ = molecule_rows(group, _STATE['holdout'], mid, _STATE['lib'], _STATE['idx'], _STATE['weights'],
                                   _STATE['analogs'], _STATE['tau'], _STATE['k_max'])
        return rows, rows.attrs['fps'], summ
    except Exception as exc:   # one molecule must not sink hours of work
        log.warning('molecule %s failed: %r', mid, exc)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--variant-tag', choices=['std', 'honest'], required=True)
    ap.add_argument('--analogs', default=None)
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--k-max', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    weights = RankWeights.parse(args.weights)
    if args.analogs is None and weights.analog != 0:
        ap.error('a nonzero analog weight requires --analogs')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lib = SpectralLibrary.load(args.library, mmap=True)
    idx = CandidateIndex(args.candidates)
    analogs = AnalogIndex.load(args.analogs, mmap=True) if args.analogs else None

    all_rows, all_fps, all_mols = [], [], []
    for path in args.holdouts:
        h, seed, t0 = Holdout.load(path), seed_of(path), time.time()
        groups = {m: g for m, g in h.queries.groupby('molecule_id', sort=False)}
        _STATE.update(groups=groups, holdout=h, lib=lib, idx=idx, weights=weights, analogs=analogs, tau=args.tau,
                      k_max=args.k_max)
        ids = list(groups)
        with mp.get_context('fork').Pool(args.workers) as pool:
            results = pool.map(_work, ids, chunksize=1)
        _STATE.clear()
        done = [r for r in results if r is not None]
        print(f'{path}: {len(done)}/{len(ids)} molecules in {time.time() - t0:.0f}s', flush=True)
        for rows, fps, summ in done:
            rows.insert(0, 'seed', seed)
            rows.insert(0, 'variant', args.variant_tag)
            all_rows.append(rows.drop(columns='fp_row'))
            all_fps.append(fps)
            all_mols.append({'variant': args.variant_tag, 'seed': seed, **summ, 'first': ';'.join(summ['first'])})

    rows = pd.concat(all_rows, ignore_index=True)
    cols = ['variant', 'seed', 'molecule_id', 'cls', 'truth_ident'] + BASE_FEATURES + ['label', 'in_first', 'smiles']
    rows[cols].to_parquet(out / f'rows_{args.variant_tag}.parquet', index=False)
    np.save(out / f'fps_{args.variant_tag}.npy', np.concatenate(all_fps))
    mols = pd.DataFrame(all_mols)
    mols.to_parquet(out / f'molecules_{args.variant_tag}.parquet', index=False)

    path = out / 'recall.json'
    rec = json.loads(path.read_text()) if path.exists() else {}
    rec[args.variant_tag] = recall_table(mols)
    if 'std' in rec:
        rec['K'] = choose_k(rec['std'])
    path.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == '__main__':
    main()
