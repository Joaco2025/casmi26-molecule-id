"""Training set of the de novo generator (casmi/generator.py): (Morgan-2048 bits, formula) -> canonical SMILES.

Structures come from the candidate pool (PubChem ∪ COCONUT ∪ train): every COCONUT/train row plus a deterministic
hash sample of PubChem sized so the total is about --target rows. Each is canonicalised (stereo-free, one fragment,
net neutral, ELEMENTS only), fingerprinted with casmi.fingerprints.morgan_packed (same as inference) and dropped when
it is a class 2/2b/3 truth of the local holdouts or one of their neighbours (std InChIKey14, metric identity or
Morgan Tanimoto >= --threshold): the class-3 evaluation stays honest.

Also writes calib.npz: quantiles of the encoder's predicted probability on true-on / true-off bits, measured on the
class 2/2b molecules only (class 3 is reserved for evaluation).

Output dir: tokens.npy (n, max_len) uint8, fps.npy (n, 256) uint8, formula.npy (n, E) int16, is_np.npy bool,
split.npy uint8 (1 = validation), vocab.json, calib.npz, meta.json; shards/ holds the per-row-group intermediates.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi import generator as G  # noqa: E402
from casmi.fingerprints import morgan_packed, tanimoto_matrix  # noqa: E402
from casmi.metric import identity, std_ik14  # noqa: E402

TRUTH_CLASSES = (2, 3, 4)
_CHUNK = 256


@dataclass
class TruthSet:
    fps: np.ndarray        # (n, 32) uint64
    ik14: set
    ident: set

    @classmethod
    def from_smiles(cls, smiles):
        smiles = [s for s in dict.fromkeys(smiles) if isinstance(s, str)]
        return cls(morgan_packed(smiles), {k for k in map(std_ik14, smiles) if k},
                   {k for k in map(identity, smiles) if k})

    @classmethod
    def from_holdouts(cls, paths, classes=TRUTH_CLASSES):
        from casmi.validation import Holdout
        smi = []
        for p in paths:
            q = Holdout.load(p).queries
            smi += q.loc[q['cls'].isin(classes), 'truth_smiles'].drop_duplicates().tolist()
        return cls.from_smiles(smi)


def keep_row(key: str, rate: float) -> bool:
    """Deterministic Bernoulli(rate) by hash of the key."""
    return int(hashlib.sha1(str(key).encode()).hexdigest()[:12], 16) / 16 ** 12 < rate


def process_smiles(smiles, truths: TruthSet, threshold: float = 0.85) -> dict:
    can, n_invalid, seen = [], 0, set()
    for s in smiles:
        c = G.canonical_smiles(s)
        if c is None:
            n_invalid += 1
        elif c not in seen:
            seen.add(c)
            can.append(c)
    fps = morgan_packed(can) if can else np.zeros((0, 32), np.uint64)
    keep = np.ones(len(can), bool)
    for s in range(0, len(can), _CHUNK):
        sim = tanimoto_matrix(fps[s:s + _CHUNK], truths.fps).max(1) if len(truths.fps) else np.zeros(0)
        for j, t in enumerate(sim):
            i = s + j
            if t >= threshold:
                keep[i] = False
            elif t >= 0.5 and identity(can[i]) in truths.ident:
                keep[i] = False
    for i, c in enumerate(can):
        if keep[i] and std_ik14(c) in truths.ik14:
            keep[i] = False
    n_excluded = int(len(can) - keep.sum())
    formula = [G.formula_vector(c) if k else None for c, k in zip(can, keep)]
    keep &= np.array([f is not None for f in formula], bool) if can else keep
    idx = np.flatnonzero(keep)
    return {'smiles': [can[i] for i in idx], 'fps': G.pack_u8(fps[idx]) if len(idx) else np.zeros((0, 256), np.uint8),
            'formula': np.stack([formula[i] for i in idx]) if len(idx) else np.zeros((0, len(G.ELEMENTS)), np.int16),
            'n_excluded': n_excluded,
            'n_invalid': n_invalid}


def calibration_quantiles(probs: np.ndarray, fps: np.ndarray, n_q: int = 1001):
    """probs (n, 2048) predicted, fps (n, 32) true packed bits -> (q_on, q_off) quantiles, each (n_q,) float32."""
    from casmi.ltr import unpack_bits
    bits = unpack_bits(fps).astype(bool)
    p = np.asarray(probs, np.float32)
    qs = np.linspace(0, 1, n_q)
    return np.quantile(p[bits], qs).astype(np.float32), np.quantile(p[~bits], qs).astype(np.float32)


# ---------------------------------------------------------------- pipeline

W = {}


def _shard(i):
    import pyarrow.parquet as pq
    out = W['out'] / 'shards' / f'{i:04d}'
    if (out / 'done').exists():
        return json.loads((out / 'done').read_text())
    t0 = time.time()
    tab = pq.ParquetFile(W['candidates']).read_row_group(i, columns=['smiles', 'ik14', 'in_coconut', 'in_train'])
    df = tab.to_pandas()
    is_np = (df['in_coconut'] | df['in_train']).to_numpy()
    pub = np.array([keep_row(k, W['rate']) for k in df['ik14']], bool) & ~is_np
    df = df[is_np | pub]
    res_s, res_f, res_m, res_np = [], [], [], []
    n_exc = n_inv = 0
    for flag in (True, False):
        smi = df.loc[(df['in_coconut'] | df['in_train']) == flag, 'smiles'].tolist()
        for s in range(0, len(smi), 20000):
            r = process_smiles(smi[s:s + 20000], W['truths'], W['threshold'])
            res_s += r['smiles']; res_f.append(r['fps']); res_m.append(r['formula'])
            res_np += [flag] * len(r['smiles'])
            n_exc += r['n_excluded']; n_inv += r['n_invalid']
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'smiles': res_s, 'is_np': res_np}).to_parquet(out / 'smiles.parquet', index=False)
    np.save(out / 'fps.npy', np.concatenate(res_f) if res_f else np.zeros((0, 256), np.uint8))
    np.save(out / 'formula.npy', np.concatenate(res_m) if res_m else np.zeros((0, len(G.ELEMENTS)), np.int16))
    stats = {'group': i, 'n_in': int(len(df)), 'n_kept': len(res_s), 'n_excluded': n_exc, 'n_invalid': n_inv,
             'sec': round(time.time() - t0, 1)}
    (out / 'done').write_text(json.dumps(stats))
    return stats


def _encode(args):
    smiles, tokens, max_len = args
    vocab = G.Vocab(tokens)
    out = np.zeros((len(smiles), max_len), np.uint8)
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        ids = vocab.encode(s, max_len)
        if ids is not None:
            out[i], ok[i] = ids, True
    return out, ok


def calibrate(holdouts, enc_pred_paths):
    from casmi.validation import Holdout, load_enc_pred, seed_of
    enc = load_enc_pred(enc_pred_paths)
    probs, smi = [], []
    for p in holdouts:
        seed = seed_of(p)
        t = Holdout.load(p).queries.groupby('molecule_id').agg(cls=('cls', 'first'), smi=('truth_smiles', 'first'))
        for mid, cls, s in t.itertuples():
            if int(cls) in (2, 4) and (seed, mid) in enc:
                probs.append(enc[(seed, mid)]); smi.append(s)
    fps = morgan_packed(smi)
    q_on, q_off = calibration_quantiles(np.stack(probs), fps)
    return q_on, q_off, len(smi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--holdouts', nargs='+', default=[f'data/artifacts/holdout_v2_s{i}' for i in range(5)])
    ap.add_argument('--enc-pred', nargs='+', default=[f'data/artifacts/enc_pred_2247113/s{i}.parquet' for i in range(5)])
    ap.add_argument('--target', type=int, default=6_000_000, help='approximate number of selected rows')
    ap.add_argument('--threshold', type=float, default=0.85)
    ap.add_argument('--max-len', type=int, default=152)
    ap.add_argument('--min-count', type=int, default=100, help='min token frequency to enter the vocabulary')
    ap.add_argument('--val-rate', type=float, default=0.002)
    ap.add_argument('--limit-groups', type=int, default=0, help='smoke: only the first N row groups')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    import pyarrow.parquet as pq
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    q_on, q_off, n_cal = calibrate(args.holdouts, args.enc_pred)
    np.savez(out / 'calib.npz', q_on=q_on, q_off=q_off, n_mol=n_cal)
    print(f'calibration on {n_cal} class-2/2b molecules: on-bit median {q_on[500]:.3f}, '
          f'off-bit p99 {q_off[990]:.3f}', flush=True)

    truths = TruthSet.from_holdouts(args.holdouts)
    print(f'truths (classes {TRUTH_CLASSES}): {len(truths.fps)} structures', flush=True)
    pf = pq.ParquetFile(args.candidates)
    flags = pq.read_table(args.candidates, columns=['in_coconut', 'in_train']).to_pandas()
    n_np = int((flags['in_coconut'] | flags['in_train']).sum())
    n_all = len(flags)
    del flags
    rate = max(0.0, min(1.0, (args.target - n_np) / max(1, n_all - n_np)))
    groups = list(range(pf.num_row_groups))[:args.limit_groups or None]
    print(f'pool {n_all} rows ({n_np} COCONUT/train); PubChem rate {rate:.4f}; {len(groups)} row groups', flush=True)

    W.update(out=out, candidates=args.candidates, rate=rate, truths=truths, threshold=args.threshold)
    stats = []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for s in pool.imap_unordered(_shard, groups):
            stats.append(s)
            if len(stats) % 10 == 0:
                print(f'  {len(stats)}/{len(groups)} groups, {time.time() - t0:.0f}s', flush=True)

    # ---- merge, dedupe, vocabulary, tokens
    smi, isnp, fps, form = [], [], [], []
    for i in groups:
        d = out / 'shards' / f'{i:04d}'
        df = pd.read_parquet(d / 'smiles.parquet')
        smi += df['smiles'].tolist(); isnp.append(df['is_np'].to_numpy(bool))
        fps.append(np.load(d / 'fps.npy')); form.append(np.load(d / 'formula.npy'))
    isnp, fps, form = np.concatenate(isnp), np.concatenate(fps), np.concatenate(form)
    _, first = np.unique(np.asarray(smi, dtype=object).astype(str), return_index=True)
    first = np.sort(first)
    smi = [smi[i] for i in first]
    isnp, fps, form = isnp[first], fps[first], form[first]
    vocab = G.Vocab.build(smi, min_count=args.min_count)
    if len(vocab.tokens) > 255:
        sys.exit(f'vocabulary too large for uint8: {len(vocab.tokens)}')
    parts = [(smi[s:s + 50000], vocab.tokens, args.max_len) for s in range(0, len(smi), 50000)]
    with mp.get_context('fork').Pool(args.workers) as pool:
        enc = pool.map(_encode, parts)
    tokens = np.concatenate([e[0] for e in enc]) if enc else np.zeros((0, args.max_len), np.uint8)
    ok = np.concatenate([e[1] for e in enc]) if enc else np.zeros(0, bool)
    smi_ok = [s for s, k in zip(smi, ok) if k]
    split = np.array([keep_row('val:' + s, args.val_rate) for s in smi_ok], np.uint8)
    np.save(out / 'tokens.npy', tokens[ok])
    np.save(out / 'fps.npy', fps[ok])
    np.save(out / 'formula.npy', form[ok])
    np.save(out / 'is_np.npy', isnp[ok])
    np.save(out / 'split.npy', split)
    pd.DataFrame({'smiles': smi_ok}).to_parquet(out / 'smiles.parquet', index=False)
    (out / 'vocab.json').write_text(vocab.to_json())
    size = sum(f.stat().st_size for f in out.glob('*') if f.is_file())
    meta = {'n': int(ok.sum()), 'n_np': int(isnp[ok].sum()), 'n_val': int(split.sum()), 'n_too_long_or_rare': int((~ok).sum()),
            'vocab_size': len(vocab.tokens), 'max_len': args.max_len, 'pubchem_rate': rate, 'n_truths': len(truths.fps),
            'threshold': args.threshold, 'n_excluded': int(sum(s['n_excluded'] for s in stats)),
            'n_invalid': int(sum(s['n_invalid'] for s in stats)), 'calib_n_mol': n_cal,
            'bytes_final': int(size), 'sec': round(time.time() - t0)}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
