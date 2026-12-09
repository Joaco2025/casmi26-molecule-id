"""Torch-free data side of the isomer judge (casmi/judge.py).

The judge reads a spectrum together with ONE candidate structure. Each peak token carries a candidate-specific
annotation: the lowest penalty of an in-silico fragment ion of the candidate (casmi.fragscore) that explains the peak,
quantized to uint8 steps of 0.05 (UNEXPLAINED = 255). Nothing here uses popularity, databases or `in_train`."""
import numpy as np

from casmi.fragscore import _carriers, _match

UNEXPLAINED = 255
PEN_STEP = 0.05
PEN_SCALE = 10.0     # model input = penalty / PEN_SCALE
BASE_TAU = 5.0       # same decay as fragscore.SCORE_TAU


def peak_annotations(scorer, smiles_list, mz, mask, adducts, modes) -> np.ndarray:
    """(n_candidates, n_spectra, n_peaks) uint8. `mz`/`mask` are token arrays (m/z ascending within the mask, as
    `token_arrays`/`library_tokens` produce); padding and peaks no fragment ion explains get UNEXPLAINED, and so does
    every peak of a candidate without a fragment table (unparsable or too large)."""
    mz = np.asarray(mz)
    mask = np.asarray(mask, bool)
    out = np.full((len(smiles_list), mz.shape[0], mz.shape[1]), UNEXPLAINED, np.uint8)
    peaks = [np.ascontiguousarray(mz[s][mask[s]], np.float64) for s in range(mz.shape[0])]
    cars = [_carriers(a, m) for a, m in zip(adducts, modes)]
    for i, smi in enumerate(smiles_list):
        for s, (pk, car) in enumerate(zip(peaks, cars)):
            if pk.size == 0:
                continue
            t = scorer.ions(smi, car)
            if t is None:
                break
            best = _match(pk, t[0], t[1], scorer.ppm, scorer.abs_tol)
            q = np.full(pk.size, UNEXPLAINED, np.uint8)
            ex = np.isfinite(best)
            q[ex] = np.minimum(np.rint(best[ex] / PEN_STEP), UNEXPLAINED - 1).astype(np.uint8)
            out[i, s, np.flatnonzero(mask[s])] = q
    return out


def annotation_inputs(ann):
    """(explained flag, scaled penalty) float32 arrays of the same shape as `ann`; unexplained peaks get (0, 0)."""
    ann = np.asarray(ann)
    expl = ann != UNEXPLAINED
    pen = np.where(expl, ann.astype(np.float32) * (PEN_STEP / PEN_SCALE), 0.0).astype(np.float32)
    return expl.astype(np.float32), pen


def annotation_baseline(ann, it, mask) -> np.ndarray:
    """Untrained reference score per candidate (last axis = peaks): sum of it*exp(-penalty/BASE_TAU) over the
    explained peaks divided by the total intensity of the masked peaks (0 when the spectrum is empty)."""
    ann = np.asarray(ann)
    w = np.where(np.asarray(mask, bool), np.asarray(it, np.float64), 0.0)
    w = np.broadcast_to(w, ann.shape)
    expl = ann != UNEXPLAINED
    num = np.where(expl, w * np.exp(-ann.astype(np.float64) * PEN_STEP / BASE_TAU), 0.0).sum(-1)
    den = w.sum(-1)
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)


def _pick(cands: np.ndarray, tani: np.ndarray, k: int, rng) -> np.ndarray:
    """k of `cands`: the k//2 nearest to the truth by Tanimoto (hard) and the rest at random."""
    if len(cands) <= k:
        return cands
    order = cands[np.argsort(-tani[cands], kind='stable')]
    hard, rest = order[:k // 2], order[k // 2:]
    return np.concatenate([hard, rng.choice(rest, k - len(hard), replace=False)])


def select_decoys(formulas, tani, truth_formula, n: int, rng) -> np.ndarray:
    """Indices of up to `n` decoys from a mass window: rows with the truth's formula first (half hard, half random);
    other formulas only fill what the same-formula rows cannot."""
    formulas = np.asarray(formulas, dtype=object)
    same = np.flatnonzero(formulas == truth_formula)
    if len(same) >= n:
        return _pick(same, tani, n, rng)
    other = np.flatnonzero(formulas != truth_formula)
    return np.concatenate([same, _pick(other, tani, n - len(same), rng)]).astype(np.int64)


TIER_PAD, TIER_TRUTH, TIER_TANI, TIER_POOL, TIER_MINED, TIER_RANDOM = -1, 0, 1, 2, 3, 4


def select_decoys_tiered(formulas, tani, truth_formula, n: int, n_hard: int, rng):
    """(indices, tiers) of up to `n` decoys from a mass window for hard-negative lists: first the `n_hard` rows with
    the truth's formula nearest to the truth by Tanimoto, in that order (TIER_TANI); then the pool (TIER_POOL), at
    random among the remaining same-formula rows, other formulas only filling what those cannot."""
    formulas = np.asarray(formulas, dtype=object)
    tani = np.asarray(tani, float)
    same = np.flatnonzero(formulas == truth_formula)
    hard = same[np.argsort(-tani[same], kind='stable')][:max(0, min(n_hard, n))]
    k = n - len(hard)
    rest = np.setdiff1d(same, hard)
    if len(rest) >= k:
        pool = rng.choice(rest, k, replace=False) if k > 0 else rest[:0]
    else:
        other = np.flatnonzero(formulas != truth_formula)
        fill = rng.choice(other, min(k - len(rest), len(other)), replace=False) if len(other) else other
        pool = np.concatenate([rng.permutation(rest), fill])
    idx = np.concatenate([hard, pool]).astype(np.int64)
    tier = np.concatenate([np.full(len(hard), TIER_TANI), np.full(len(pool), TIER_POOL)]).astype(np.int8)
    return idx, tier


def mine_select(scores, tier, n_mine: int, n_out: int, rng):
    """Columns of one tiered list kept in its hard-negative version and their new tiers: the truth (column 0), the
    Tanimoto tier, the `n_mine` pool columns the judge scores highest (above the truth or nearest below it;
    TIER_MINED), then pool columns at random up to `n_out` (TIER_RANDOM). Padding (TIER_PAD) is never kept."""
    tier = np.asarray(tier)
    scores = np.asarray(scores, float)
    keep = [np.array([0])]
    new = [np.array([TIER_TRUTH])]
    tani = np.flatnonzero(tier == TIER_TANI)[:max(0, n_out - 1)]
    keep.append(tani)
    new.append(np.full(len(tani), TIER_TANI))
    room = n_out - 1 - len(tani)
    pool = np.flatnonzero(tier == TIER_POOL)
    s = np.where(np.isfinite(scores[pool]), scores[pool], -np.inf)
    top = pool[np.argsort(-s, kind='stable')][:max(0, min(n_mine, room))]
    keep.append(top)
    new.append(np.full(len(top), TIER_MINED))
    left = np.setdiff1d(pool, top)
    k = max(0, min(room - len(top), len(left)))
    rnd = rng.choice(left, k, replace=False) if k else left[:0]
    keep.append(rnd)
    new.append(np.full(len(rnd), TIER_RANDOM))
    return np.concatenate(keep).astype(np.int64), np.concatenate(new).astype(np.int8)


def list_metrics(scores, valid) -> dict:
    """MRR and top-1 of the truth (candidate 0) within each list; ties count against the truth (pessimistic rank)."""
    s = np.where(np.asarray(valid, bool), np.asarray(scores, np.float64), -np.inf)
    rank = 1 + (s[:, 1:] >= s[:, :1]).sum(1)
    return {'mrr': float((1.0 / rank).mean()), 'top1': float((rank == 1).mean()), 'n': int(len(rank))}
