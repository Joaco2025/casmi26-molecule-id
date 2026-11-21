"""Training rows for the LightGBM LambdaRank reranker: the top `k_max` rule-ranked candidates of every holdout
molecule with their per-candidate features and an identity label, plus recall@K of the candidate frame.

Writes (DIR = --out): rows_<variant>.parquet, fps_<variant>.npy (Morgan packed, row-aligned with the rows),
molecules_<variant>.parquet (one row per molecule) and recall.json (merged across runs of different variants).
`in_train` is never written.

`--enc-pred P.parquet [...] --data DIR --out NEW` instead copies an existing dataset DIR into NEW adding the encoder
similarity columns enc_cos / enc_tani (casmi.ltr.encoder_features) without recomputing any frame: the stored
fps_<variant>.npy gives the candidate fingerprints. Molecules without predictions (no non-empty spectrum) get 0.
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
    except Exception as exc:   # reported by run(), which fails the whole variant: a silent drop would bias recall
        log.warning('molecule %s failed: %r', mid, exc)
        return mid, repr(exc)


class BuildError(RuntimeError):
    """Some molecule's worker failed; nothing may be written for the variant (recall would be inflated)."""


EARLY_ABORT = 20   # abort when the first this-many molecules of a holdout all failed (systematic bug)


def collect(holdout_paths, variant, lib, idx, weights, analogs, tau, k_max, workers):
    """Run every molecule of every holdout; returns (rows list, fps list, molecule summaries) or raises BuildError
    listing the failed (seed, molecule_id) with the first exception."""
    all_rows, all_fps, all_mols, failed = [], [], [], []
    for path in holdout_paths:
        h, seed, t0 = Holdout.load(path), seed_of(path), time.time()
        groups = {m: g for m, g in h.queries.groupby('molecule_id', sort=False)}
        _STATE.update(groups=groups, holdout=h, lib=lib, idx=idx, weights=weights, analogs=analogs, tau=tau,
                      k_max=k_max)
        ids, results = list(groups), []
        try:
            if workers > 1:
                with mp.get_context('fork').Pool(workers) as pool:
                    for r in pool.imap(_work, ids, chunksize=1):
                        results.append(r)
                        if len(results) == EARLY_ABORT and all(len(x) == 2 for x in results):
                            break
            else:
                for m in ids:
                    results.append(_work(m))
                    if len(results) == EARLY_ABORT and all(len(x) == 2 for x in results):
                        break
        finally:
            _STATE.clear()
        done = [r for r in results if len(r) == 3]
        failed += [(seed, r[0], r[1]) for r in results if len(r) == 2]
        if len(results) < len(ids):
            failed.append((seed, '*', f'first {len(results)} molecules all failed; aborted'))
        print(f'{path}: {len(done)}/{len(ids)} molecules in {time.time() - t0:.0f}s', flush=True)
        for rows, fps, summ in done:
            rows.insert(0, 'seed', seed)
            rows.insert(0, 'variant', variant)
            slim = rows.drop(columns='fp_row')
            slim.attrs = {}   # attrs['fps'] is a numpy array: pd.concat compares attrs and would raise
            all_rows.append(slim)
            all_fps.append(fps)
            all_mols.append({'variant': variant, 'seed': seed, **summ, 'first': ';'.join(summ['first'])})
        if len(results) < len(ids):
            break
    if failed:
        raise BuildError(f'{len(failed)} molecule(s) failed (seed, molecule_id): '
                         f'{[(s, m) for s, m, _ in failed][:50]}; first error: {failed[0][2]}')
    return all_rows, all_fps, all_mols


def concat_rows(frames) -> pd.DataFrame:
    """pd.concat of per-molecule frames, ignoring attrs (numpy attrs make pandas' attrs comparison ambiguous)."""
    frames = [f.copy() for f in frames]
    for f in frames:
        f.attrs = {}
    return pd.concat(frames, ignore_index=True)


def load_enc_pred(paths) -> dict:
    """{(seed, molecule_id): probs float32 (2048,)} from predict_encoder.py parquets; the seed is read from the
    `source` path (.../holdout_v2_s<seed>/queries.parquet), so one prediction serves both variants of that seed."""
    import pyarrow.parquet as pq
    out = {}
    for path in paths:
        t = pq.read_table(path)
        probs = t.column('probs').combine_chunks()
        width = len(probs.values) // len(probs) if len(probs) else 0
        mat = probs.values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(probs), width)
        for src, mid, p in zip(t.column('source').to_pylist(), t.column('molecule_id').to_pylist(), mat):
            key = (seed_of(Path(src).parent), mid)
            if key in out:
                raise ValueError(f'duplicate prediction for seed {key[0]} molecule {mid}')
            out[key] = p
    return out


def add_enc_features(rows: pd.DataFrame, fps: np.ndarray, probs: dict) -> pd.DataFrame:
    """Copy of `rows` plus enc_cos / enc_tani; `fps` is row-aligned (n, 32) packed Morgan. Rows of a molecule with
    no entry in `probs` ({(seed, molecule_id): (2048,)}) get 0 (the same value rank_molecule uses at inference)."""
    from casmi.ltr import encoder_features
    if len(fps) != len(rows):
        raise ValueError(f'fps rows ({len(fps)}) != dataset rows ({len(rows)})')
    out = rows.copy()
    cos, tani = np.zeros(len(rows)), np.zeros(len(rows))
    groups = rows.groupby(['variant', 'seed', 'molecule_id'], sort=False).indices
    for (_, seed, mid), idx in groups.items():
        p = probs.get((int(seed), mid))
        if p is not None:
            f = encoder_features(fps[idx], p)
            cos[idx], tani[idx] = f['enc_cos'], f['enc_tani']
    out['enc_cos'], out['enc_tani'] = cos, tani
    return out


def write_enc_dataset(src, dst, probs: dict) -> None:
    """Dataset dir `src` -> new dir `dst` (must not exist) with enc_* columns added to rows_<variant>.parquet;
    fps_<variant>.npy is symlinked, molecules_<variant>.parquet and recall.json are copied."""
    import os
    import shutil
    src, dst = Path(src).resolve(), Path(dst).resolve()
    if src == dst:
        raise ValueError('the output must be a new directory, never the input dataset')
    dst.mkdir(parents=True)   # FileExistsError if it exists: never overwrite an artifact
    for v in ('std', 'honest'):
        rows = pd.read_parquet(src / f'rows_{v}.parquet')
        fps = np.load(src / f'fps_{v}.npy', mmap_mode='r')
        out = add_enc_features(rows, fps, probs)
        missing = out['enc_cos'].eq(0) & out['enc_tani'].eq(0)
        n_mol = rows.groupby(['variant', 'seed', 'molecule_id'], sort=False).ngroups
        print(f'{v}: {len(out)} rows, {n_mol} molecules, {int(missing.sum())} rows with zero enc features', flush=True)
        out.to_parquet(dst / f'rows_{v}.parquet', index=False)
        os.symlink(src / f'fps_{v}.npy', dst / f'fps_{v}.npy')
        shutil.copy2(src / f'molecules_{v}.parquet', dst / f'molecules_{v}.parquet')
    if (src / 'recall.json').exists():
        shutil.copy2(src / 'recall.json', dst / 'recall.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--holdouts', nargs='+')
    ap.add_argument('--variant-tag', choices=['std', 'honest'])
    ap.add_argument('--enc-pred', nargs='+', help='predict_encoder.py parquets: add enc_* to the dataset in --data')
    ap.add_argument('--data', help='existing dataset dir (only with --enc-pred)')
    ap.add_argument('--analogs', default=None)
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--k-max', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    if args.enc_pred:
        if not args.data:
            ap.error('--enc-pred requires --data')
        write_enc_dataset(args.data, args.out, load_enc_pred(args.enc_pred))
        return
    if not args.holdouts or not args.variant_tag:
        ap.error('--holdouts and --variant-tag are required (unless --enc-pred)')
    weights = RankWeights.parse(args.weights)
    if args.analogs is None and weights.analog != 0:
        ap.error('a nonzero analog weight requires --analogs')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lib = SpectralLibrary.load(args.library, mmap=True)
    idx = CandidateIndex(args.candidates)
    analogs = AnalogIndex.load(args.analogs, mmap=True) if args.analogs else None

    try:
        all_rows, all_fps, all_mols = collect(args.holdouts, args.variant_tag, lib, idx, weights, analogs, args.tau,
                                              args.k_max, args.workers)
    except BuildError as exc:
        print(f'ERROR: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

    rows = concat_rows(all_rows)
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
