"""Score the phase-1 ranker on the local holdout; writes reports/validation_<date>_<tag>.json."""
import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.ranker import rank_molecule  # noqa: E402
from casmi.submit import make_submission  # noqa: E402
from casmi.validation import Holdout, evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--holdout', default='data/artifacts/holdout')
    ap.add_argument('--tau', type=float, nargs='+', default=[0.6, 0.7, 0.8])
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--tag', default='full', help='label for the pool used, e.g. full or no-pubchem')
    args = ap.parse_args()

    lib = SpectralLibrary.load(args.library, mmap=True)
    idx = CandidateIndex(args.candidates)
    h = Holdout.load(args.holdout)
    ids = pd.DataFrame({'molecule_id': h.queries['molecule_id'].unique()})
    report = {'tag': args.tag, 'molecules': len(ids), 'results': {}}
    for tau in args.tau:
        def rank(g, tau=tau):
            m = g['molecule_id'].iat[0]
            return rank_molecule(g, lib, idx, tau=tau, exclude_rows=h.exclude_rows.get(m),
                                 exclude_ik14=h.exclude_ik14.get(m), exclude_ident=h.exclude_ident.get(m))
        t0 = time.time()
        sub = make_submission(h.queries, ids, rank, workers=args.workers)
        ranked = {m: s.split(';') for m, s in zip(sub.molecule_id, sub.smiles)}
        res = evaluate(ranked, h)
        res['sec_per_molecule'] = (time.time() - t0) / len(ids)
        report['results'][str(tau)] = res
        print(f'tau={tau} ' + ' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                                       for k, v in res.items()), flush=True)
    out = Path('reports') / f'validation_{dt.date.today().isoformat()}_{args.tag}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
