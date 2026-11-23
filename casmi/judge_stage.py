"""Isomer-judge stage of inference: the top rows of the ranker are re-ordered by z(ranker) + lam * z(judge).

`cfg` is the model's judge.json: {"dir": <judge model dir>, "top": 50, "lam": 0.5}. The judge (casmi.judge) reads
each of the molecule's spectra next to each candidate with the candidate's fragment annotations and returns one score
per candidate (mean over spectra). Only the first `top` rows of the ranker's order move; the rest keep their order
below them. torch is imported lazily and only in the process that scores (one thread)."""
import os

import numpy as np

_CACHE = {}


def fused_scores(scores, rule_rank, judge, top: int, lam: float) -> np.ndarray:
    """New scores over all rows. `judge` holds the judge score of the `top` best rows (order of
    casmi.ltr.rerank: descending score, ties by rule_rank), in that order; NaN counts as the mean."""
    scores = np.asarray(scores, float)
    order = np.lexsort((np.asarray(rule_rank, float), -scores))
    head = order[:top]
    out = scores.copy()
    if len(head) < 2:
        return out

    def z(x):
        x = np.asarray(x, float)
        ok = np.isfinite(x)
        if ok.sum() < 2 or x[ok].std() == 0:
            return np.zeros(len(x))
        return np.where(ok, (x - x[ok].mean()) / x[ok].std(), 0.0)
    f = z(scores[head]) + lam * z(np.asarray(judge, float)[:len(head)])
    tail = order[top:]
    floor = scores[tail].max() if len(tail) else scores.min()
    out[head] = floor + 1.0 + (f - f.min())
    return out


def _load(directory):
    key = (str(directory), os.getpid())
    if key not in _CACHE:
        import torch
        from casmi.fragscore import FragScorer
        from casmi.judge import load_judge
        torch.set_num_threads(1)
        _CACHE[key] = (load_judge(directory), FragScorer(max_cuts=3, ppm=15.0, abs_tol=0.002, cache_size=2000))
    return _CACHE[key]


def judge_scores(directory, smiles, group) -> np.ndarray:
    """Mean judge score over the usable spectra of `group` for each SMILES (NaN when no spectrum is usable)."""
    from casmi.encoder_data import ADDUCT_VOCAB, MODE_VOCAB, query_tokens
    from casmi.fingerprints import morgan_packed
    from casmi.judge import predict_scores
    from casmi.judge_data import peak_annotations
    (model, cfg), scorer = _load(directory)
    tok, _ = query_tokens(group)
    if len(tok['prec']) == 0 or len(smiles) == 0:
        return np.full(len(smiles), np.nan)
    add, mode = ADDUCT_VOCAB + [None], MODE_VOCAB + [None]
    ann = peak_annotations(scorer, smiles, tok['mz'], tok['mask'], [add[i] for i in tok['adduct']],
                           [mode[i] for i in tok['mode']]).transpose(1, 0, 2)
    fp = np.unpackbits(morgan_packed(smiles).view(np.uint8), axis=-1, bitorder='little')[:, :cfg.n_bits]
    return predict_scores(model, tok, fp, ann, batch=8).mean(0).astype(float)


def apply_judge(df, group, scores, cfg) -> np.ndarray:
    """Scores after the judge stage (see module docstring); `df` is the scored frame (smiles, rule_rank)."""
    scores = np.asarray(scores, float)
    top, lam = int(cfg.get('top', 50)), float(cfg.get('lam', 0.5))
    order = np.lexsort((df['rule_rank'].to_numpy(float), -scores))[:top]
    j = judge_scores(cfg['dir'], df['smiles'].to_numpy()[order].tolist(), group)
    return fused_scores(scores, df['rule_rank'].to_numpy(float), j, top, lam)
