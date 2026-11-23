"""Which rows of the mass-window frame the learned ranker gets to score.

The frame of `casmi.ranker.candidate_frame` is rule-ordered (popularity + analogs) and holds thousands of rows; the
LTR only scores its first k. Truths that are unpopular and have no close spectral analog fall beyond that cut
(reports/fase3_portfolio.md: 29-31 % of the class-2 truths with k = 500). `select_rows` moves to the front the rows
chosen by three channels, keeping the rule order inside the selection, so that every downstream `frame.iloc[:k]`
keeps working with k = the returned size:

  rule    the first `n_rule` rows of the rule order (what the pipeline did before)
  coco    every COCONUT member of the window (a few dozen rows)
  enc     rows by descending encoder cosine (casmi.ltr.encoder_features over the WHOLE window) until `n_total`

`rule_rank`, `fp_row` and `frame.attrs['fps']` are untouched, so features computed later are those of the same rows.
No truth, no `in_train`."""
import numpy as np
import pandas as pd


def selection_mask(n: int, in_coconut, enc_cos, n_rule: int = 500, n_total: int = 800, coco: bool = True) -> np.ndarray:
    """Boolean mask over the rule-ordered rows. `enc_cos` may be None (no usable spectrum): rule and coco only."""
    keep = np.arange(n) < n_rule
    if coco and in_coconut is not None:
        keep |= np.asarray(in_coconut, float) > 0
    if enc_cos is not None and keep.sum() < min(n_total, n):
        order = np.argsort(-np.asarray(enc_cos, float), kind='stable')
        extra = order[~keep[order]][:max(0, n_total - int(keep.sum()))]
        keep[extra] = True
    return keep


def select_rows(frame: pd.DataFrame, enc_probs, n_rule: int = 500, n_total: int = 800, coco: bool = True):
    """(frame with the selected rows first, number of selected rows). The frame is returned unchanged when it has at
    most `n_rule` rows."""
    n = len(frame)
    if n <= n_rule:
        return frame, n
    enc_cos = None
    if enc_probs is not None:
        from casmi.ltr import encoder_features   # lazy: keeps lightgbm out of processes that never rank
        enc_cos = encoder_features(frame.attrs['fps'][frame['fp_row'].to_numpy()], enc_probs)['enc_cos']
    keep = selection_mask(n, frame['in_coconut'].to_numpy(), enc_cos, n_rule, n_total, coco)
    order = np.concatenate([np.flatnonzero(keep), np.flatnonzero(~keep)])
    out = frame.iloc[order].reset_index(drop=True)
    out.attrs = dict(frame.attrs)
    return out, int(keep.sum())
