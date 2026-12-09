"""Characterisation snapshot of casmi.generate.generate() (inference behaviour) for a few parents, written once with
the current code so tests/test_generate.py can assert that later edits to the module leave generate() byte-identical.

  snapshot_generate.py tests/data/generate_snapshot.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.generate import generate  # noqa: E402

CASES = [
    (['Cc1ccc(O)cc1', 'Oc1ccccc1'], ['C7H8O', 'C8H10O', 'C7H8O2']),
    (['OCC1OC(Oc2ccccc2)C(O)C(O)C1O'], ['C6H6O', 'C13H18O6', 'C12H16O7']),
    (['OCC1OC(Oc2cc(O)c3c(c2)oc(-c2ccc(O)c(O)c2)c(O)c3=O)C(O)C(O)C1O'], ['C21H20O12', 'C22H22O12', 'C15H10O7']),
    (['c1ccc2[nH]ccc2c1', 'CC(=O)Oc1ccc(C=CC(=O)O)cc1'], ['C9H9N', 'C10H11N', 'C9H8O3', 'C11H12O4']),
]


def snapshot():
    out = []
    for parents, targets in CASES:
        df = generate(parents, targets)
        out.append({'parents': parents, 'targets': targets,
                    'rows': [[s, f, int(p), path] for s, f, p, path in df[['smiles', 'formula', 'parent', 'path']]
                             .itertuples(index=False)]})
    return out


if __name__ == '__main__':
    p = Path(sys.argv[1])
    if p.exists():
        raise SystemExit(f'{p} exists; refusing to overwrite')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(snapshot(), indent=0))
    print(p, sum(len(c['rows']) for c in snapshot()), 'rows')
