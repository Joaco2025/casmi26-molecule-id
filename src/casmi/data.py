"""Streaming access to the competition parquet files."""
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ELECTRON = 0.00054858
LIBRARY_COLUMNS = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode',
                   'normalized_smiles', 'molecular_formula', 'ingest_lib']
OFFSET_LIBS = ('enveda-180',)
# enveda-np-examples (also Enveda timsTOF) shows the same +1 electron in positive mode (reports/diagnose_test_vs_harness.md);
# harness v3 corrects its queries too. The library keeps OFFSET_LIBS so v2/v2h and the Kaggle assets are unchanged.
OFFSET_LIBS_V3 = ('enveda-180', 'enveda-np-examples')


def _fix_enveda_offset(df: pd.DataFrame, offset_libs=OFFSET_LIBS) -> pd.DataFrame:
    # Enveda positive-mode m/z in train carry a one-electron offset that was fixed only in the hidden test.
    if not {'ingest_lib', 'ionization_mode'} <= set(df.columns):
        return df
    mask = df['ingest_lib'].isin(list(offset_libs)) & (df['ionization_mode'] == 'positive')
    if not mask.any():
        return df
    df = df.copy()
    if 'precursor_mz' in df:
        df.loc[mask, 'precursor_mz'] = df.loc[mask, 'precursor_mz'] - ELECTRON
    if 'ms2_mzs' in df:
        df.loc[mask, 'ms2_mzs'] = df.loc[mask, 'ms2_mzs'].map(lambda a: np.asarray(a, float) - ELECTRON)
    return df


def iter_spectra(path: str, columns: list, batch_rows: int = 50_000,
                 offset_libs=OFFSET_LIBS) -> Iterator[pd.DataFrame]:
    """Yield batches whose index is the global row number in the parquet file."""
    pf = pq.ParquetFile(path)
    offset = 0
    for batch in pf.iter_batches(batch_size=batch_rows, columns=columns):
        df = batch.to_pandas()
        df.index = pd.RangeIndex(offset, offset + len(df))
        offset += len(df)
        yield _fix_enveda_offset(df, offset_libs)
