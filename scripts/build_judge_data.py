"""Training lists of the isomer judge: for every library identity outside the exclusions, the truth plus decoys of
the candidate pool in its mass window (same formula first), with the per-peak fragment annotations of each candidate
against up to `--n-spec` library spectra of the identity.

  build_judge_data.py --library data/artifacts/library --candidates data/artifacts/candidates.parquet \
      --excl data/artifacts/encoder_excl_v31.json --out runs/$ID/judge_data --workers 64

Identities are processed in mass-sorted chunks; each chunk reads its slice of the pool once and writes one shard
`shard_XXXXX.npz` (never overwritten: an existing shard is skipped):
  ik (n,) str, is_val (n,) bool, rows (n, S) int64 library rows (-1 pad), n_spec (n,), n_cand (n,), n_same (n,),
  fp (n, C, 32) uint64 packed Morgan bits (candidate 0 = truth), ann (n, S, C, 64) uint8 (casmi.judge_data).
With --hard-tani N (hard-negative lists, scripts/mine_judge_lists.py) the decoys are the N same-formula rows nearest
to the truth by Tanimoto plus a random pool of the window, and the shards also hold tier (n, C) int8 and same (n, C).
No popularity, database flag or `in_train` enters the lists; decoys that share the truth's identity are dropped."""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.encoder_data import N_PEAKS, encoder_rows, split_of  # noqa: E402
from casmi.fingerprints import morgan_packed, tanimoto_one_to_many  # noqa: E402
from casmi.fragscore import FragScorer  # noqa: E402
from casmi.judge_data import (TIER_PAD, TIER_TRUTH, UNEXPLAINED, peak_annotations, select_decoys,  # noqa: E402
                              select_decoys_tiered)
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity, std_ik14  # noqa: E402

G = {}


def _seed(ik: str, seed: int) -> int:
    return int(hashlib.sha1(f'{seed}|{ik}'.encode()).hexdigest()[:12], 16)


def pool_slice(pf, starts, lo: int, hi: int):
    """Rows [lo, hi) of the mass-sorted pool as (smiles, formula, mono_mass, ik14) numpy arrays."""
    if hi <= lo:
        return (np.array([], object),) * 2 + (np.array([], float), np.array([], object))
    g0 = int(np.searchsorted(starts, lo, 'right') - 1)
    g1 = int(np.searchsorted(starts, hi - 1, 'right') - 1)
    t = pf.read_row_groups(list(range(g0, g1 + 1)), columns=['smiles', 'formula', 'mono_mass', 'ik14'])
    t = t.slice(lo - int(starts[g0]), hi - lo)
    return (t['smiles'].to_numpy(zero_copy_only=False), t['formula'].to_numpy(zero_copy_only=False),
            t['mono_mass'].to_numpy(), t['ik14'].to_numpy(zero_copy_only=False))


def build_identity(ik, smiles, formula, mass, lib_rows, pool, lib, scorer, n_cand, n_spec, ppm, max_window, seed,
                   hard_tani: int = 0):
    """One list, or None when the window has no decoy. Returns dict of per-identity arrays. With hard_tani > 0 the
    decoys are the tiers of casmi.judge_data.select_decoys_tiered and the dict also holds 'tier' and 'same'."""
    rng = np.random.default_rng(_seed(ik, seed))
    p_smiles, p_formula, p_mass, p_ik14 = pool
    lo = np.searchsorted(p_mass, mass * (1 - ppm * 1e-6), 'left')
    hi = np.searchsorted(p_mass, mass * (1 + ppm * 1e-6), 'right')
    win = np.arange(lo, hi)
    win = win[p_ik14[lo:hi] != std_ik14(smiles)]
    if len(win) == 0:
        return None
    same = win[p_formula[win] == formula]
    other = win[p_formula[win] != formula]
    need_other = max(0, (n_cand - 1) - len(same))
    if len(same) > max_window:
        same = rng.choice(same, max_window, replace=False)
    if len(other) > max(need_other, 1) * 4:
        other = rng.choice(other, max(need_other, 1) * 4, replace=False)
    win = np.concatenate([same, other]) if need_other else same
    truth_fp = morgan_packed([smiles])
    fps = morgan_packed(p_smiles[win].tolist())
    tani = tanimoto_one_to_many(truth_fp[0], fps)
    if hard_tani > 0:
        sel, tier = select_decoys_tiered(p_formula[win], tani, formula, n_cand - 1, hard_tani, rng)
    else:
        sel = select_decoys(p_formula[win], tani, formula, n_cand - 1, rng)
        tier = np.zeros(len(sel), np.int8)
    sel, tier = np.asarray(sel, np.int64), np.asarray(tier, np.int8)
    ok = np.array([bool(fps[i].any()) and identity(p_smiles[win[i]]) != ik for i in sel], bool)
    sel, tier = sel[ok], tier[ok]
    if len(sel) == 0:
        return None
    lib_rows = np.asarray(lib_rows, np.int64)
    if len(lib_rows) > n_spec:
        lib_rows = np.sort(rng.choice(lib_rows, n_spec, replace=False))
    mz = np.asarray(lib.mz[lib_rows], np.float32)[:, :N_PEAKS]
    mask = np.arange(mz.shape[1])[None, :] < np.asarray(lib.npk)[lib_rows][:, None]
    meta = lib.meta.iloc[lib_rows]
    cands = [smiles] + p_smiles[win[sel]].tolist()
    ann = peak_annotations(scorer, cands, mz, mask, meta['adduct'].tolist(), meta['mode'].tolist())
    same = p_formula[win[sel]] == formula
    out = {'rows': lib_rows, 'fp': np.concatenate([truth_fp, fps[sel]]), 'ann': ann.transpose(1, 0, 2),
           'n_same': int(same.sum())}
    if hard_tani > 0:
        out['tier'] = np.concatenate([[TIER_TRUTH], tier]).astype(np.int8)
        out['same'] = np.concatenate([[True], same]).astype(bool)
    return out


def pack(items, n_cand, n_spec) -> dict:
    n = len(items)
    out = {'ik': np.array([it['ik'] for it in items], dtype=str),
           'is_val': np.array([split_of(it['ik']) == 'val' for it in items], bool),
           'rows': np.full((n, n_spec), -1, np.int64), 'n_spec': np.zeros(n, np.int16),
           'n_cand': np.zeros(n, np.int16), 'n_same': np.zeros(n, np.int16),
           'fp': np.zeros((n, n_cand, 32), np.uint64),
           'ann': np.full((n, n_spec, n_cand, N_PEAKS), UNEXPLAINED, np.uint8)}
    tiered = 'tier' in items[0]
    if tiered:   # hard-negative lists (--hard-tani): candidate tiers and same-formula flags, padding -1 / False
        out['tier'] = np.full((n, n_cand), TIER_PAD, np.int8)
        out['same'] = np.zeros((n, n_cand), bool)
    for i, it in enumerate(items):
        s, c = it['ann'].shape[:2]
        out['rows'][i, :s], out['n_spec'][i], out['n_cand'][i], out['n_same'][i] = it['rows'], s, c, it['n_same']
        out['fp'][i, :c] = it['fp']
        out['ann'][i, :s, :c, :it['ann'].shape[2]] = it['ann']
        if tiered:
            out['tier'][i, :c], out['same'][i, :c] = it['tier'], it['same']
    return out


def _work(ci):
    a = G['args']
    path = Path(a.out) / f'shard_{ci:05d}.npz'
    if path.exists():
        return ci, -1, 0.0
    t0 = time.time()
    if 'pf' not in G:
        G['pf'] = pq.ParquetFile(a.candidates)
        G['scorer'] = FragScorer(max_cuts=a.max_cuts, cache_size=2000)
    idents = G['chunks'][ci]
    m_lo, m_hi = idents[0][3] * (1 - a.ppm * 1e-6), idents[-1][3] * (1 + a.ppm * 1e-6)
    lo, hi = int(np.searchsorted(G['mass'], m_lo, 'left')), int(np.searchsorted(G['mass'], m_hi, 'right'))
    pool = pool_slice(G['pf'], G['starts'], lo, hi)
    items = []
    for ik, smiles, formula, mass, lib_rows in idents:
        try:
            it = build_identity(ik, smiles, formula, mass, lib_rows, pool, G['lib'], G['scorer'], a.n_cand, a.n_spec,
                                a.ppm, a.max_window, a.seed, a.hard_tani)
        except Exception as e:   # one bad structure must not lose the shard
            print(f'skip {ik}: {type(e).__name__}: {e}', flush=True)
            it = None
        if it is not None:
            it['ik'] = ik
            items.append(it)
    if items:
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, **pack(items, a.n_cand, a.n_spec))
        os.replace(tmp, path)
    return ci, len(items), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--excl', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-cand', type=int, default=24, help='list size, truth included')
    ap.add_argument('--n-spec', type=int, default=3)
    ap.add_argument('--ppm', type=float, default=10.0)
    ap.add_argument('--max-window', type=int, default=300, help='same-formula rows fingerprinted per identity')
    ap.add_argument('--max-cuts', type=int, default=3)
    ap.add_argument('--chunk', type=int, default=300)
    ap.add_argument('--limit', type=int, default=0, help='random subset of identities (smoke)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hard-tani', type=int, default=0,
                    help='hard-negative lists: this many same-formula decoys nearest by Tanimoto, the rest a random '
                    'pool of the window for scripts/mine_judge_lists.py; shards also hold tier and same (0 = default '
                    'lists)')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lib = SpectralLibrary.load(args.library, mmap=True)
    excl = set(json.loads(Path(args.excl).read_text())['ik'])
    rows = encoder_rows(lib, excl)
    meta = lib.meta.iloc[rows['row'].to_numpy()]
    first = meta.drop_duplicates('ik')
    by_ik = rows.groupby('ik', sort=False)['row'].apply(lambda s: s.to_numpy(np.int64))
    idents = [(ik, smi, f, float(m), by_ik[ik]) for ik, smi, f, m in
              zip(first['ik'], first['smiles'], first['formula'], first['struct_mass'])]
    if args.limit:
        pick = np.random.default_rng(args.seed).choice(len(idents), min(args.limit, len(idents)), replace=False)
        idents = [idents[i] for i in pick]
    idents.sort(key=lambda t: t[3])
    G['chunks'] = [idents[s:s + args.chunk] for s in range(0, len(idents), args.chunk)]
    pf = pq.ParquetFile(args.candidates)
    G['mass'] = pq.read_table(args.candidates, columns=['mono_mass'])['mono_mass'].to_numpy()
    sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]
    G['starts'] = np.concatenate([[0], np.cumsum(sizes)])
    G['lib'], G['args'] = lib, args
    del pf
    print(f'identities {len(idents)} chunks {len(G["chunks"])} pool rows {len(G["mass"])} excluded {len(excl)} '
          f'({time.time() - t0:.0f}s)', flush=True)
    done = kept = 0
    with Pool(args.workers) as pool:
        for ci, n, sec in pool.imap_unordered(_work, range(len(G['chunks']))):
            done += 1
            kept += max(n, 0)
            if done % 50 == 0 or done == len(G['chunks']):
                print(f'chunks {done}/{len(G["chunks"])} lists {kept} last {sec:.0f}s total {time.time() - t0:.0f}s',
                      flush=True)
    (out / 'meta.json').write_text(json.dumps({'args': vars(args), 'identities': len(idents), 'lists': kept,
                                               'seconds': time.time() - t0}, indent=1))


if __name__ == '__main__':
    main()
