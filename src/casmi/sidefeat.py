"""Optional per-structure side features of a model: a table keyed by the pool's `ik14` (plain InChIKey first block)
that travels with the model as <model dir>/side.parquet (+ side.json: {"zero": [columns whose missing value is 0]}).

Without a table (TABLE is None, the default) nothing changes. With one, `add(frame)` writes its columns into the
candidate frame of casmi.ranker.candidate_frame for every row (pool rows and library hits outside the pool);
generated candidates never get them (they are completed elsewhere and the columns stay NaN), exactly as the training
exports are built (scripts/augment_export.py --on ik14 --mask-where is_generated)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

TABLE = None      # DataFrame indexed by ik14, float columns
ZERO = ()         # columns whose missing value means 0 (counts)


def set_table(table, zero=()) -> list:
    """Activate `table` (a DataFrame with an `ik14` column, or None to deactivate). Returns the feature columns."""
    global TABLE, ZERO
    if table is None:
        TABLE, ZERO = None, ()
        return []
    t = table.dropna(subset=['ik14']).drop_duplicates('ik14').set_index('ik14')
    TABLE, ZERO = t.astype(np.float32), tuple(c for c in zero if c in t.columns)
    return list(TABLE.columns)


def load(directory) -> list:
    """Activate <directory>/side.parquet when present (else deactivate). Returns the feature columns."""
    d = Path(directory)
    if not (d / 'side.parquet').is_file():
        return set_table(None)
    cfg = json.loads((d / 'side.json').read_text()) if (d / 'side.json').is_file() else {}
    return set_table(pd.read_parquet(d / 'side.parquet'), cfg.get('zero', ()))


def add(frame: pd.DataFrame) -> pd.DataFrame:
    """Side columns for the rows of `frame` by its `ik14` (in place; returns the frame). No table: untouched."""
    if TABLE is None or 'ik14' not in frame.columns:
        return frame
    vals = TABLE.reindex(frame['ik14'].to_numpy())
    for c in TABLE.columns:
        x = vals[c].to_numpy(np.float64)
        frame[c] = np.nan_to_num(x, nan=0.0) if c in ZERO else x
    return frame
