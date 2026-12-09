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
No truth, no `in_train`.

Single-mode switch (reports/lessons/single_mode_recall_2026-11-30.md): when SINGLE_MODE_TOTAL is an int, a molecule
whose query spectra are all of one ionization mode fills the encoder channel up to that many rows instead of n_total
(and that many rows are scored). Set from CASMI_SELECT_SINGLE_TOTAL; None (default) = unchanged behaviour."""
import os

import numpy as np
import pandas as pd

SINGLE_MODE_TOTAL = int(os.environ['CASMI_SELECT_SINGLE_TOTAL']) if os.environ.get('CASMI_SELECT_SINGLE_TOTAL') \
    else None


def is_single_mode(group) -> bool:
    """All query spectra of the molecule share one ionization mode (False without spectra)."""
    modes = set(pd.Series(group['ionization_mode']).astype(str).str.lower()) if len(group) else set()
    return len(modes) == 1


def total_for(group, n_total: int, single_total=None) -> int:
    """n_total of the selection for this molecule: max(n_total, single_total or SINGLE_MODE_TOTAL) when the switch
    is set and the molecule is single-mode, else n_total."""
    st = single_total if single_total is not None else SINGLE_MODE_TOTAL
    if st is None or not is_single_mode(group):
        return int(n_total)
    return max(int(n_total), int(st))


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
