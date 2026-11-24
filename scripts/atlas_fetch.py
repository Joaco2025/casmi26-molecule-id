"""Fetch ICEBERG-atlas predictions (iceberg-ms.mit.edu, public /api/query_smiles, no account) for the top
candidates of an export_topn_v31.py output, one request at a time. External resource approved by the user on
2026-11-24; host approval in forum thread 745134 (data/external/SOURCES.md).

  atlas_fetch.py --topn runs/<id>/topn --seeds 0 --classes 5 --top 50 --out data/external/iceberg_atlas/stage1 \
      [--pause 1.0] [--max-requests 20000]

Candidates are chosen by the base ranker only (top `--top` non-generated rows per molecule); nothing here knows the
truth. For every (candidate SMILES, atlas adduct of the molecule's ionization modes) one request; the response is
reduced with casmi.atlas.parse_response and appended to <out>/part_XXXX.parquet (status, precursor, energies,
peaks). Resumable: keys already in the parts are skipped; existing parts are never rewritten. TLS is verified by
curl with the system bundle and never disabled. Repeated server errors stop the run instead of retrying forever."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.atlas import MODE_ADDUCT, parse_response  # noqa: E402

URL = 'https://iceberg-ms.mit.edu/api/query_smiles'


def request(smiles: str, adduct: str, body_path: Path):
    """(http status, body text). Status 0 on a transport error."""
    r = subprocess.run(['curl', '-sS', '--max-time', '90', '-o', str(body_path), '-w', '%{http_code}', '-G', URL,
                        '--data-urlencode', f'smiles={smiles}', '--data-urlencode', f'adduct={adduct}',
                        '--data-urlencode', 'nce=30', '--data-urlencode', 'instrument='], capture_output=True, text=True)
    try:
        status = int(r.stdout.strip() or 0)
    except ValueError:
        status = 0
    body = body_path.read_text(errors='replace') if body_path.exists() and status else ''
    return status, body


def wanted_keys(topn: Path, seeds, classes, top: int) -> list:
    mols = pd.read_parquet(topn / 'molecules.parquet', columns=['seed', 'molecule_id', 'cls'])
    mols = mols[mols['seed'].isin(seeds) & mols['cls'].isin(classes)]
    spec = pd.read_parquet(topn / 'spectra.parquet', columns=['seed', 'molecule_id', 'ionization_mode'])
    modes = spec.groupby(['seed', 'molecule_id'])['ionization_mode'].agg(lambda s: sorted(set(s))).to_dict()
    cands = pd.read_parquet(topn / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles', 'base_rank', 'is_generated'])
    cands = cands.merge(mols[['seed', 'molecule_id']], on=['seed', 'molecule_id'])
    cands = cands[cands['is_generated'] == 0].sort_values(['seed', 'molecule_id', 'base_rank'])
    cands = cands.groupby(['seed', 'molecule_id'], sort=False).head(top)
    keys, seen = [], set()
    for seed, mid, smi in zip(cands['seed'], cands['molecule_id'], cands['smiles']):
        for mode in modes.get((seed, mid), []):
            k = (smi, MODE_ADDUCT.get(mode))
            if k[1] and k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--classes', type=int, nargs='+', default=[5])
    ap.add_argument('--top', type=int, default=50)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--pause', type=float, default=1.0)
    ap.add_argument('--part-size', type=int, default=500)
    ap.add_argument('--max-requests', type=int, default=20000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    parts = sorted(out.glob('part_*.parquet'))
    for p in parts:
        d = pd.read_parquet(p, columns=['smiles', 'adduct'])
        done |= set(zip(d['smiles'], d['adduct']))
    keys = [k for k in wanted_keys(Path(args.topn), args.seeds, args.classes, args.top) if k not in done]
    print(f'{len(done)} keys already stored in {len(parts)} parts; {len(keys)} to fetch (cap {args.max_requests})', flush=True)
    keys = keys[:args.max_requests]
    body_path = Path(args.tmp) / 'atlas_body.json'
    rows, n_part, fails, t0, counts = [], len(parts), 0, time.time(), {}

    def flush():
        nonlocal rows, n_part
        if rows:
            path = out / f'part_{n_part:04d}.parquet'
            if path.exists():
                sys.exit(f'{path} exists; refusing to overwrite')
            pd.DataFrame(rows).to_parquet(path, index=False)
            n_part += 1
            rows = []

    for i, (smi, adduct) in enumerate(keys, 1):
        status, body = 0, ''
        for wait in (0, 20, 60, 180):
            if wait:
                time.sleep(wait)
            status, body = request(smi, adduct, body_path)
            if status in (200, 400, 403, 404, 422):
                break
        counts[status] = counts.get(status, 0) + 1
        if status not in (200, 400, 403, 404, 422):
            fails += 1
            if fails >= 5:
                flush()
                sys.exit(f'stopping: {fails} keys in a row failed after retries (last status {status})')
            continue
        fails = 0
        pred = parse_response(body) if status == 200 else None
        rows.append({'smiles': smi, 'adduct': adduct, 'status': status,
                     'inchikey': pred['inchikey'] if pred else None,
                     'precursor_mz': pred['precursor_mz'] if pred else float('nan'),
                     'ces': pred['ces'].tolist() if pred else [], 'mz': pred['mz'].tolist() if pred else [],
                     'inten': pred['inten'].tolist() if pred else [], 'ce_idx': pred['ce_idx'].tolist() if pred else []})
        if len(rows) >= args.part_size:
            flush()
        if i % 250 == 0:
            print(f'  {i}/{len(keys)} {time.time() - t0:.0f}s status counts {counts}', flush=True)
        time.sleep(args.pause)
    flush()
    print(f'done: {len(keys)} requests in {time.time() - t0:.0f}s; status counts {counts}; parts {n_part}', flush=True)


if __name__ == '__main__':
    main()
