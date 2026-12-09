"""Print the schema and row count of parquet files (and a few sample rows), for inspecting exports from a job.

  parquet_schema.py runs/2250563/oof.parquet runs/2248346/topn/cands.parquet"""
import sys

import pyarrow.parquet as pq

for p in sys.argv[1:]:
    f = pq.ParquetFile(p)
    print(f'== {p}: {f.metadata.num_rows:,} rows, {f.metadata.num_row_groups} row groups')
    print(f.schema_arrow)
    print(next(f.iter_batches(batch_size=3)).to_pandas().T.to_string(max_colwidth=60), flush=True)
