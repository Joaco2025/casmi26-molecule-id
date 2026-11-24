"""Target formulas of the generated-candidate path (casmi.gen_rank.parents_and_targets) for every molecule of the given
holdouts -> parquet (seed, molecule_id, cls, targets) readable by generate_candidates.py gen --formula c3eval."""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.gen_rank import parents_and_targets  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import RankWeights, analog_neighbours, candidate_frame  # noqa: E402
from casmi.validation import Holdout, load_enc_pred, seed_of  # noqa: E402

G = {}


def process(task):
    from casmi.ltr import encoder_features
    seed, mid = task
    h, g = G['h'][seed], G['groups'][task]
    first, frame = candidate_frame(g, G['lib'], G['idx'], 0.8, h.exclude_rows.get(mid), h.exclude_ik14.get(mid),
                                   G['w'], G['analogs'], h.exclude_lib_ik.get(mid))
    head = frame.iloc[:G['k']].copy()
    probs = G['enc'].get(task)
    head['enc_tani'] = encoder_features(frame.attrs['fps'][head['fp_row'].to_numpy()], probs)['enc_tani'] \
        if probs is not None and len(head) else np.zeros(len(head))
    ex = h.exclude_ident.get(mid)
    skip = np.array([identity(s) in ex for s in head['smiles']], bool) if ex else None
    neigh = analog_neighbours(g, G['analogs'], G['lib'], h.exclude_lib_ik.get(mid))
    targets = parents_and_targets(head, neigh, skip)[3]
    return {'seed': seed, 'molecule_id': mid, 'cls': int(g['cls'].iat[0]), 'targets': ';'.join(targets)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--enc-pred', nargs='+', required=True)
    ap.add_argument('--k', type=int, default=500)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    hs = {seed_of(p): Holdout.load(p) for p in a.holdouts}
    groups = {(s, m): d for s, h in hs.items() for m, d in h.queries.groupby('molecule_id', sort=False)}
    G.update(h=hs, groups=groups, enc=load_enc_pred(a.enc_pred), k=a.k, lib=SpectralLibrary.load('data/artifacts/library', mmap=True),
             idx=CandidateIndex('data/artifacts/candidates.parquet'),
             analogs=AnalogIndex.load('data/artifacts/analogs_val', mmap=True),
             w=RankWeights.parse('pop=1,coconut=0,lib=2,analog=100'))
    with mp.get_context('fork').Pool(a.workers) as pool:
        recs = list(pool.imap_unordered(process, list(groups), chunksize=4))
    df = pd.DataFrame(recs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f'wrote {a.out}: {len(df)} molecules; empty targets {(df["targets"] == "").mean():.3f}', flush=True)


if __name__ == '__main__':
    main()
