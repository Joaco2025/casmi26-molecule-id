"""External msp library -> parquet with the library columns of train.parquet (casmi.extlib), plus a coverage report.

  ingest_msp.py --msp data/external/massbank/MassBank_NISTformat_2026.11.msp --source massbank-2026.11 \
      --out runs/$ID/extlib/massbank.parquet [--library data/artifacts/library]

`--msp` may be a .zip (every .msp member is read). The report (<out>.json) counts rejections by reason and, with
--library, how many structure identities (metric identity) are not in the current library. Never overwrites."""
import argparse
import io
import json
import sys
import time
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.extlib import iter_msp, normalize_record  # noqa: E402
from casmi.metric import identity  # noqa: E402


def lines_of(path):
    path = Path(path)
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.lower().endswith('.msp'):
                    with z.open(name) as f:
                        yield from io.TextIOWrapper(f, encoding='utf-8', errors='replace')
                    yield ''
    else:
        with open(path, encoding='utf-8', errors='replace') as f:
            yield from f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--msp', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--library', default=None)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=50_000)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    out.parent.mkdir(parents=True, exist_ok=True)
    t0, why, rows, writer, n, n_rows = time.time(), Counter(), [], None, 0, 0
    smiles_rows = Counter()

    def flush():
        nonlocal writer, rows
        if not rows:
            return
        t = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out, t.schema, compression='zstd')
        writer.write_table(t.cast(writer.schema))
        rows = []

    for rec in iter_msp(lines_of(args.msp)):
        n += 1
        row, reason = normalize_record(rec, args.source)
        why[reason or 'kept'] += 1
        if row is not None:
            rows.append(row)
            smiles_rows[row['normalized_smiles']] += 1
            n_rows += 1
            if len(rows) >= args.batch:
                flush()
        if n % 200_000 == 0:
            print(f'{n} records, kept {n_rows} ({time.time() - t0:.0f}s)', flush=True)
        if args.limit and n >= args.limit:
            break
    flush()
    if writer is not None:
        writer.close()
    report = {'msp': args.msp, 'source': args.source, 'records': n, 'kept': n_rows, 'by_reason': dict(why),
              'unique_smiles': len(smiles_rows)}
    if args.library and smiles_rows:
        uniq = list(smiles_rows)
        with Pool(args.workers) as pool:
            ids = pool.map(identity, uniq, chunksize=500)
        lib_ik = set(pd.read_parquet(Path(args.library) / 'meta.parquet', columns=['ik'])['ik'])
        rows_by_id = Counter()
        for s, i in zip(uniq, ids):
            if i is not None:
                rows_by_id[i] += smiles_rows[s]
        new = [i for i in rows_by_id if i not in lib_ik]
        report.update(identities=len(rows_by_id), new_identities=len(new),
                      rows_of_new_identities=int(sum(rows_by_id[i] for i in new)), library_identities=len(lib_ik))
        pd.DataFrame({'ik': new, 'rows': [rows_by_id[i] for i in new]}).to_parquet(
            out.with_name(out.stem + '_new_identities.parquet'), index=False)
    report['seconds'] = time.time() - t0
    out.with_suffix('.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
