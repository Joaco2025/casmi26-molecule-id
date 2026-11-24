"""Paired cluster bootstrap between two OOF runs of train_ltr.py (rr files), per variant and class.

Usage: compare_ltr_oof.py --data DIR --a reports/ltr_oof_A_rr.json --b reports/ltr_oof_B_rr.json
Prints, per variant, mean(b - a) with a 95% CI for c1, c2, c2b and all molecules (clusters: truth identity).
Both rr files must hold exactly the "<seed>:<molecule_id>" keys of molecules_<variant>.parquet; anything else (e.g.
the old seedless export, whose seeds overwrote each other) aborts instead of comparing nothing."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.validation import CLASS_KEYS, paired_bootstrap, paired_bootstrap_by_class  # noqa: E402

VARIANTS = ('std', 'honest')


def compare(ra: dict, rb: dict, molecules: dict) -> list:
    """Output lines for {variant: rr} dicts `ra`, `rb` and {variant: molecules DataFrame}. Raises ValueError when a
    variant's key sets differ between a, b and the molecules."""
    lines = []
    for v, m in molecules.items():
        key = [f'{s}:{i}' for s, i in zip(m['seed'], m['molecule_id'])]   # as in rr files from rr_layout
        want, ka, kb = set(key), set(ra.get(v, {})), set(rb.get(v, {}))
        if not (ka == kb == want):
            raise ValueError(f'{v}: rr keys do not match the molecules (a: {len(ka & want)}/{len(ka)} known, '
                             f'b: {len(kb & want)}/{len(kb)} known, molecules: {len(want)}); expected '
                             f'"<seed>:<molecule_id>" keys, e.g. {key[0]!r}; seedless files are not comparable')
        cls = {k: CLASS_KEYS[int(c)] for k, c in zip(key, m['cls'])}
        cl = {k: (t if isinstance(t, str) else k) for k, t in zip(key, m['truth_ident'])}
        by = paired_bootstrap_by_class(ra[v], rb[v], cls, clusters=cl)
        for c, r in by.items():
            lines.append(f'{v} {c} n={r["n"]} diff={r["diff"]:+.4f} CI=({r["lo"]:+.4f}, {r["hi"]:+.4f})')
        r = paired_bootstrap(ra[v], rb[v], clusters=cl)
        lines.append(f'{v} all n={len(want)} diff={r["diff"]:+.4f} CI=({r["lo"]:+.4f}, {r["hi"]:+.4f})')
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    args = ap.parse_args()
    ra, rb = (json.loads(Path(p).read_text())['ltr'] for p in (args.a, args.b))
    mols = {v: pd.read_parquet(Path(args.data) / f'molecules_{v}.parquet') for v in VARIANTS}
    try:
        lines = compare(ra, rb, mols)
    except ValueError as exc:
        sys.exit(f'compare_ltr_oof: {exc}')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
