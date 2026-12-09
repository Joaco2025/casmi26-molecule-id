"""Leak audit of an in-domain panel: did the encoders train on the panel's truths?

  np2_leak_audit.py --topn prod=runs/A/topn fair=runs/B/topn --excl v2=data/artifacts/encoder_excl.json \
      v31=data/artifacts/encoder_excl_v31.json --out reports/np2_leak_audit.json

An encoder trained with exclusion list E never saw the identities of E. A panel truth that is NOT in E was in that
encoder's training data (its spectra are in train.parquet), so the encoder channel of that molecule is in-sample
even though the library rows are hidden. Per export and exclusion list: share of the panel truths that the encoder
never saw, and MRR@25 of each evidence channel alone and of the base ranker (no prefix) on the two halves."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ltr_offline_cv import list_rr  # noqa: E402
from np2_channels import channel_rr  # noqa: E402

CHANNELS = ['enc_cos', 'enc_tani', 'analog_score', 'fs_score', 'pop']


def split_keys(truth_of: dict, excluded: set) -> dict:
    """{'unseen': keys whose truth is in the exclusion list, 'seen': the others} (keys without truth dropped)."""
    out = {'unseen': [], 'seen': []}
    for k, t in truth_of.items():
        if t:
            out['unseen' if t in excluded else 'seen'].append(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', nargs='+', required=True)
    ap.add_argument('--excl', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    excl = {}
    for spec in args.excl:
        name, _, p = spec.partition('=')
        excl[name] = set(json.loads(Path(p).read_text())['ik'])
        print(f'exclusions {name}: {len(excl[name])} identities, e.g. {sorted(excl[name])[:2]}', flush=True)
    res = {}
    for spec in args.topn:
        tag, _, d = spec.partition('=')
        d = Path(d)
        mols = pd.read_parquet(d / 'molecules.parquet')
        cands = pd.read_parquet(d / 'cands.parquet')
        cols = [c for c in CHANNELS if c in cands.columns]
        truth_of = {f'{s}:{m}': t for s, m, t in zip(mols['seed'], mols['molecule_id'], mols['truth'])}
        print(f'{tag}: {len(mols)} molecules, truth e.g. {list(truth_of.values())[:2]}, channels {cols}', flush=True)
        rr = {}
        for (seed, mid), g in cands.groupby(['seed', 'molecule_id'], sort=False):
            k = f'{seed}:{mid}'
            v = {'base_none': list_rr([], g['ident'].tolist(), g['base_score'].to_numpy(float), truth_of.get(k))}
            for c in cols:
                v[c] = channel_rr(g, c, 1)[0]
            rr[k] = v
        res[tag] = {}
        for name, ex in excl.items():
            parts = split_keys(truth_of, ex)
            r = {}
            for half, keys in parts.items():
                keys = [k for k in keys if k in rr]
                r[half] = {'n': len(keys), **{c: float(np.mean([rr[k][c] for k in keys])) if keys else None
                                             for c in ['base_none'] + cols}}
            res[tag][name] = r
            print(f'  encoder with exclusions {name}: never saw {r["unseen"]["n"]} truths, trained on {r["seen"]["n"]}')
            for half in ('unseen', 'seen'):
                print(f'    {half:<7} ' + '  '.join(f'{c} {r[half][c]:.3f}' for c in ['base_none'] + cols
                                                   if r[half][c] is not None))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
