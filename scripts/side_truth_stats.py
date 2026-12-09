"""How biased is a candidate feature towards the harness truths? For an augmented export (scripts/augment_export.py)
and each class: share of truth rows with the feature > 0 (and its mean there) against the same over the other
candidates that are COCONUT members, and against all other candidates. A documentation feature whose rate among
harness truths is far above its rate among COCONUT members at large is measuring "this structure has public spectra"
(true of every harness truth, false of real class-2 answers), not the answer.

  side_truth_stats.py --topn v31=runs/X/v31/topn v2h=runs/X/v2h/topn --cols lotus_trip,coco_annot --out reports/lessons/x.json"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLS = {'v31': {1: 'c1', 3: 'c3', 5: 'c2p', 6: 'c2q'}, 'v2h': {1: 'c1', 2: 'c2', 3: 'c3', 4: 'c2b'}}


def stats(df: pd.DataFrame, col: str) -> dict:
    """df: is_truth, in_coconut, <col> -> rates and means for truth rows, other COCONUT rows, all other rows."""
    x = df[col].to_numpy(float)
    pos = np.nan_to_num(x, nan=0.0) > 0
    t = df['is_truth'].to_numpy().astype(bool)
    coco = (df['in_coconut'].to_numpy(float) > 0) & ~t
    out = {}
    for name, m in (('truth', t), ('other_coconut', coco), ('other_all', ~t)):
        out[name] = {'n': int(m.sum()), 'rate': float(pos[m].mean()) if m.any() else None,
                     'mean_pos': float(np.nanmean(x[m & pos])) if (m & pos).any() else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', nargs='+', required=True)
    ap.add_argument('--cols', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        sys.exit(f'{args.out} exists; refusing to overwrite')
    cols = [c for c in args.cols.split(',') if c]
    rep = {}
    print('| class | feature | truth: rate (mean) | other COCONUT: rate (mean) | all others: rate |')
    print('|---|---|---|---|---|')
    for spec in args.topn:
        v, d = spec.split('=', 1)
        mols = pd.read_parquet(Path(d) / 'molecules.parquet', columns=['seed', 'molecule_id', 'cls'])
        df = pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id', 'is_truth', 'in_coconut'] + cols)
        df = df.merge(mols, on=['seed', 'molecule_id'], how='left')
        for cls, g in df.groupby('cls'):
            name = f'{v}:{CLS.get(v, {}).get(int(cls), cls)}'
            for c in cols:
                s = stats(g, c)
                rep[f'{name}|{c}'] = s
                f = lambda k: f'{s[k]["rate"]:.3f} ({s[k]["mean_pos"]:.2f})' if s[k]['rate'] is not None and s[k]['mean_pos'] is not None else '—'
                print(f'| {name} | {c} | {f("truth")} | {f("other_coconut")} | {s["other_all"]["rate"]:.4f} |', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
