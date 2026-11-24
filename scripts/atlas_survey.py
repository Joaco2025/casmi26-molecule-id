"""Size / coverage survey of the ICEBERG PubChem atlas for our natural-product candidates (probe approved by the
user on 2026-11-24). Nothing from the atlas is kept: formula files are read into a temporary directory, only their
InChIKey lists are parsed, and a small summary is written (each file overwrites the previous one in --tmp).

  atlas_survey.py --out runs/$ID/atlas_survey --tmp $TMPDIR [--n-size 300] [--n-cover 20] [--cap-mb 100]

1. From data/artifacts/candidates.parquet: the distinct formulas of COCONUT members (mass 150-1200) and their members.
2. Size: for a uniform sample of --n-size of those formulas, the size of the public [M+H]+ file (1-byte range request).
3. Coverage: for --n-cover of them (size <= --cap-mb), the whole file is fetched once; share of our COCONUT members
   of that formula whose InChIKey first block is in the file, structures and spectra per structure, MB/s.
Transfers go through curl with TLS verification (never disabled) and a pause between requests."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

BASE = 'https://iceberg-ms.mit.edu/download_mgf'


def url(formula, adduct='[M+H]+'):
    return f'{BASE}?formula={quote(formula)}&adduct={quote(adduct)}'


def remote_size(formula, adduct='[M+H]+'):
    """Bytes of the formula file from the Content-Range of a 1-byte request (None: no such file / error)."""
    r = subprocess.run(['curl', '-sS', '-o', '/dev/null', '-D', '-', '--max-time', '60', '--range', '0-0', url(formula, adduct)],
                       capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.lower().startswith('content-range:') and '/' in line:
            try:
                return int(line.rsplit('/', 1)[1].strip())
            except ValueError:
                return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--n-size', type=int, default=300)
    ap.add_argument('--n-cover', type=int, default=20)
    ap.add_argument('--cap-mb', type=float, default=100.0)
    ap.add_argument('--pause', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    out.mkdir(parents=True)
    t0 = time.time()
    d = ds.dataset(args.candidates)
    import pyarrow as pa
    flag = ds.field('in_coconut') if pa.types.is_boolean(d.schema.field('in_coconut').type) else ds.field('in_coconut') > 0
    tab = d.to_table(columns=['ik14', 'formula', 'mono_mass'], filter=flag &
                     (ds.field('mono_mass') >= 150) & (ds.field('mono_mass') <= 1200)).to_pandas()
    tab = tab.dropna(subset=['formula'])
    by = tab.groupby('formula')['ik14'].agg(lambda s: sorted(set(s)))
    n_members = by.map(len)
    print(f'COCONUT members {len(tab)}; distinct formulas {len(by)}; members per formula p50/p90/max '
          f'{n_members.median():.0f}/{n_members.quantile(0.9):.0f}/{n_members.max()}  ({time.time() - t0:.0f}s)', flush=True)
    rng = np.random.default_rng(args.seed)
    sample = list(rng.choice(by.index.to_numpy(), size=min(args.n_size, len(by)), replace=False))
    rows = []
    for i, f in enumerate(sample):
        rows.append({'formula': f, 'members': int(n_members[f]), 'bytes': remote_size(f)})
        time.sleep(args.pause)
        if (i + 1) % 100 == 0:
            print(f'  sizes {i + 1}/{len(sample)}', flush=True)
    sz = pd.DataFrame(rows)
    sz.to_csv(out / 'sizes.tsv', sep='\t', index=False)
    ok = sz.dropna(subset=['bytes'])
    mean_b = ok['bytes'].mean() if len(ok) else float('nan')
    res = {'coconut_members': int(len(tab)), 'formulas': int(len(by)), 'size_sample': int(len(sz)),
           'formula_file_missing_share': float(sz['bytes'].isna().mean()),
           'bytes_mean': float(mean_b), 'bytes_median': float(ok['bytes'].median()) if len(ok) else None,
           'bytes_p90': float(ok['bytes'].quantile(0.9)) if len(ok) else None, 'bytes_max': float(ok['bytes'].max()) if len(ok) else None,
           'est_total_gb_one_adduct': float(mean_b * len(by) * (1 - sz['bytes'].isna().mean()) / 1e9),
           'members_in_formulas_with_file_share': float(ok['members'].sum() / max(sz['members'].sum(), 1))}
    print(json.dumps(res, indent=1), flush=True)
    cov = []
    pick = ok[ok['bytes'] <= args.cap_mb * 1e6].head(args.n_cover)
    for f, nb in zip(pick['formula'], pick['bytes']):
        path = Path(args.tmp) / 'formula.mgf'
        t = time.time()
        r = subprocess.run(['curl', '-sS', '--max-time', '900', '-o', str(path), url(f)], capture_output=True, text=True)
        dt = time.time() - t
        if r.returncode != 0 or not path.exists():
            cov.append({'formula': f, 'error': r.stderr.strip()[:200]})
            continue
        iks, n_spec = set(), 0
        with open(path, 'r', errors='replace') as fh:
            for line in fh:
                if line.startswith('INCHIKEY='):
                    iks.add(line[9:23])
                    n_spec += 1
        mine = set(by[f])
        cov.append({'formula': f, 'bytes': int(nb), 'seconds': dt, 'mb_per_s': nb / 1e6 / max(dt, 1e-6),
                    'atlas_structures': len(iks), 'spectra_per_structure': n_spec / max(len(iks), 1),
                    'our_members': len(mine), 'our_members_in_atlas': len(mine & iks)})
        print(f'  {f}: {nb / 1e6:.1f} MB in {dt:.0f}s; atlas structures {len(iks)}; members {len(mine & iks)}/{len(mine)}', flush=True)
        time.sleep(args.pause)
    cv = pd.DataFrame(cov)
    cv.to_csv(out / 'coverage.tsv', sep='\t', index=False)
    if len(cv) and 'our_members' in cv:
        g = cv.dropna(subset=['our_members'])
        res['coverage'] = {'formulas': int(len(g)), 'member_coverage': float(g['our_members_in_atlas'].sum() / max(g['our_members'].sum(), 1)),
                           'mb_per_s_median': float(g['mb_per_s'].median()),
                           'bytes_per_atlas_structure': float(g['bytes'].sum() / max(g['atlas_structures'].sum(), 1)),
                           'atlas_structures_per_member': float(g['atlas_structures'].sum() / max(g['our_members'].sum(), 1)),
                           'spectra_per_structure': float(g['spectra_per_structure'].median())}
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
