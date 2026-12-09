"""Is the isomer judge out of sample for the harness? Per harness class, the share of truth identities that are in the
judge's training lists (should be 0) and in the exclusion file its data and its init encoder were built with.

  judge_excl_check.py --mol runs/2251392/head/mol.parquet --judge-data runs/2248061/judge_data \
      --excl data/artifacts/encoder_excl_v31.json --out reports/lessons/judge_excl_check.json"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def shares(truth, cname, sets: dict) -> dict:
    """{class: {n, <set name>: share of the class's truths (strings) found in that set}}."""
    out = {}
    t, c = pd.Series(truth).astype(object), pd.Series(cname)
    for k in sorted(set(c)):
        tt = [x for x in t[c == k] if isinstance(x, str)]
        out[k] = {'n': len(tt), **{name: (float(np.mean([x[:14] in s for x in tt])) if tt else None)
                                   for name, s in sets.items()}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mol', required=True)
    ap.add_argument('--judge-data', required=True)
    ap.add_argument('--excl', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    mol = pd.read_parquet(a.mol)
    train, val = set(), set()
    for p in sorted(Path(a.judge_data).glob('shard_*.npz')):
        z = np.load(p)
        ik, isv = z['ik'].astype(str), z['is_val'].astype(bool)
        train.update(x[:14] for x in ik[~isv])
        val.update(x[:14] for x in ik[isv])
    excl = {x[:14] for x in json.loads(Path(a.excl).read_text())['ik']}
    rep = {'args': vars(a), 'judge_train_identities': len(train), 'judge_val_identities': len(val),
           'excl_identities': len(excl), 'truth_example': str(mol['truth'].dropna().iloc[0]),
           'by_class': shares(mol['truth'], mol['cname'].astype(str),
                              {'in_judge_train': train, 'in_judge_val': val, 'in_excl': excl})}
    print(json.dumps(rep, indent=1))
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
