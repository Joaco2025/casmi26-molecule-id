"""Truth recall among de novo candidates (denovo_infer.py outputs) per class, for comparing decoders/beams.
Usage: c3_denovo_recall.py --holdouts H0..H4 --cands name=path [...] --out JSON."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.metric import identity  # noqa: E402
from casmi.validation import CLASS_KEYS_V31, Holdout, seed_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--cands', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    truth = {}
    for p in a.holdouts:
        t = Holdout.load(p).queries.groupby('molecule_id').agg(cls=('cls', 'first'), smi=('truth_smiles', 'first'))
        for m, c, s in t.itertuples():
            truth[(seed_of(p), m)] = (int(c), identity(s))
    out = {}
    for spec in a.cands:
        name, _, path = spec.partition('=')
        df = pd.read_parquet(path)
        status = json.loads(Path(path + '.status.json').read_text()) if Path(path + '.status.json').is_file() else {}
        hit = {}
        for (s, m), g in df.groupby(['seed', 'molecule_id']):
            c, tid = truth.get((int(s), m), (None, None))
            if tid is not None:
                hit[(int(s), m)] = any(identity(x) == tid for x in g['smiles'])
        res = {'n_cands_mean': float(df.groupby(['seed', 'molecule_id']).size().mean()),
               'sec_per_mol_1thread': status.get('seconds', 0) * status.get('workers', 1) / max(status.get('n_done', 1), 1)}
        for c, k in CLASS_KEYS_V31.items():
            keys = [key for key, (cc, _) in truth.items() if cc == c]
            if keys:
                res[f'recall_{k}'] = sum(hit.get(key, False) for key in keys) / len(keys)
        out[name] = res
        print(name, json.dumps(res), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
