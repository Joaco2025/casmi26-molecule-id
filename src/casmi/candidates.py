"""Mass-sorted candidate pool (PubChem ∪ COCONUT ∪ train) with a popularity prior."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = ['smiles', 'ik14', 'formula', 'mono_mass', 'n_sid', 'n_pmid', 'in_coconut', 'in_train', 'pop']
SCHEMA = pa.schema([('smiles', pa.string()), ('ik14', pa.string()), ('formula', pa.string()),
                    ('mono_mass', pa.float64()), ('n_sid', pa.int32()), ('n_pmid', pa.int32()),
                    ('in_coconut', pa.bool_()), ('in_train', pa.bool_()), ('pop', pa.float32())])


def write_candidates(df: pd.DataFrame, path, row_group_size: int = 1_000_000) -> None:
    df = df.sort_values('mono_mass', kind='stable').reset_index(drop=True)
    df = df.assign(pop=(np.log1p(df['n_sid']) + np.log1p(df['n_pmid'])).astype(np.float32))
    pq.write_table(pa.Table.from_pandas(df[COLUMNS], schema=SCHEMA, preserve_index=False), path,
                   row_group_size=row_group_size, compression='zstd')


class CandidateIndex:
    def __init__(self, path):
        self.pf = pq.ParquetFile(path)
        self.mass = pq.read_table(path, columns=['mono_mass'])['mono_mass'].to_numpy()
        sizes = [self.pf.metadata.row_group(i).num_rows for i in range(self.pf.num_row_groups)]
        self.starts = np.concatenate([[0], np.cumsum(sizes)])

    def _rows(self, lo: int, hi: int) -> pd.DataFrame:
        if hi <= lo:
            return pd.DataFrame(columns=COLUMNS)
        g0 = int(np.searchsorted(self.starts, lo, 'right') - 1)
        g1 = int(np.searchsorted(self.starts, hi - 1, 'right') - 1)
        table = self.pf.read_row_groups(list(range(g0, g1 + 1)))
        off = int(self.starts[g0])
        return table.slice(lo - off, hi - lo).to_pandas()

    def query(self, mass: float, ppm_tol: float, exclude_ik14=None) -> pd.DataFrame:
        lo = int(np.searchsorted(self.mass, mass * (1 - ppm_tol * 1e-6), 'left'))
        hi = int(np.searchsorted(self.mass, mass * (1 + ppm_tol * 1e-6), 'right'))
        df = self._rows(lo, hi)
        if exclude_ik14:
            df = df[~df['ik14'].isin(exclude_ik14)]
        return df.reset_index(drop=True)

    def nearest(self, mass: float, n: int) -> pd.DataFrame:
        c = int(np.searchsorted(self.mass, mass))
        lo, hi = max(0, c - n), min(len(self.mass), c + n)
        df = self._rows(lo, hi)
        order = np.argsort(np.abs(df['mono_mass'].to_numpy() - mass), kind='stable')[:n]
        return df.iloc[order].reset_index(drop=True)
