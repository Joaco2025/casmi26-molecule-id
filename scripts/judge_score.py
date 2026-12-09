"""Isomer-judge scores of the top candidates of an exported top-N (scripts/export_topn_v31.py), in the per-candidate
format scripts/fuse_eval.py reads.

  judge_score.py --topn runs/X/topn --judge J512=runs/Y/judge/best --top 60 --out runs/$ID/judge/scores.parquet

One column per judge: mean score over the molecule's usable spectra (casmi.judge.predict_scores on the fragment
annotations of casmi.judge_data), NaN beyond `--top`."""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.encoder_data import ADDUCT_VOCAB, MODE_VOCAB, query_tokens  # noqa: E402
from casmi.fingerprints import morgan_packed  # noqa: E402
from casmi.fragscore import FragScorer  # noqa: E402
from casmi.judge_data import peak_annotations  # noqa: E402

G, J = {}, {}
_ADD, _MODE = ADDUCT_VOCAB + [None], MODE_VOCAB + [None]


def work(key):
    import torch
    from casmi.judge import load_judge, predict_scores
    if not J:
        torch.set_num_threads(1)
        for name, d in G['judges'].items():
            J[name] = load_judge(d)
        J['_scorer'] = FragScorer(max_cuts=3, ppm=15.0, abs_tol=0.002, cache_size=2000)
    smiles = G['cands'][key]['smiles'].tolist()
    out = {'seed': key[0], 'molecule_id': key[1], 'smiles': smiles}
    tok, _ = query_tokens(G['spectra'][key])
    if len(tok['prec']) == 0:
        return pd.DataFrame({**out, **{n: np.nan for n in G['judges']}})
    ann = peak_annotations(J['_scorer'], smiles, tok['mz'], tok['mask'], [_ADD[i] for i in tok['adduct']],
                           [_MODE[i] for i in tok['mode']]).transpose(1, 0, 2)
    for name in G['judges']:
        model, cfg = J[name]
        fp = np.unpackbits(morgan_packed(smiles).view(np.uint8), axis=-1, bitorder='little')[:, :cfg.n_bits]
        out[name] = predict_scores(model, tok, fp, ann, batch=8).mean(0).astype(float)
    return pd.DataFrame(out)


def select_rows(cands: pd.DataFrame, rows: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Candidate rows of an export restricted to the (seed, molecule_id, smiles) listed in `rows` for `variant`
    (e.g. the head rows of scripts/head_rerank.py build), each scored once."""
    want = rows.loc[rows['variant'] == variant, ['seed', 'molecule_id', 'smiles']].drop_duplicates()
    want = want.astype({'seed': cands['seed'].dtype, 'molecule_id': cands['molecule_id'].dtype})
    c = cands.drop_duplicates(['seed', 'molecule_id', 'smiles'])
    return c.merge(want, on=['seed', 'molecule_id', 'smiles'], how='inner')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', required=True)
    ap.add_argument('--judge', nargs='+', required=True, help='name=dir')
    ap.add_argument('--top', type=int, default=60)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--members-only', action='store_true', help='score only COCONUT members (in_coconut of the export)')
    ap.add_argument('--rows', default=None, help='parquet with variant, seed, molecule_id, smiles: score only these '
                    'rows (with --variant; replaces --top / --members-only)')
    ap.add_argument('--variant', default=None, help='variant of --rows that this export holds (v31, v2h)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    out.parent.mkdir(parents=True, exist_ok=True)
    cands = pd.read_parquet(Path(args.topn) / 'cands.parquet')
    if args.rows:
        if not args.variant:
            raise SystemExit('--rows needs --variant')
        rows = pd.read_parquet(args.rows, columns=['variant', 'seed', 'molecule_id', 'smiles'])
        cands = select_rows(cands, rows, args.variant)
        print(f'--rows: {len(cands)} rows of {rows["variant"].eq(args.variant).sum()} listed for {args.variant}',
              flush=True)
    elif args.members_only:   # only COCONUT members: the first --top of them in base order
        cands = cands[cands['in_coconut'] > 0]
        cands = cands[cands.groupby(['seed', 'molecule_id'], sort=False).cumcount() < args.top]
    else:
        cands = cands[cands['base_rank'] < args.top]
    spectra = pd.read_parquet(Path(args.topn) / 'spectra.parquet')
    G.update(cands={k: v for k, v in cands.groupby(['seed', 'molecule_id'], sort=False)},
             spectra={k: v for k, v in spectra.groupby(['seed', 'molecule_id'], sort=False)},
             judges=dict(s.split('=', 1) for s in args.judge))
    keys = [k for k in G['cands'] if k in G['spectra']]
    t0, parts = time.time(), []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, df in enumerate(pool.imap_unordered(work, keys, chunksize=2), 1):
            parts.append(df)
            if i % 500 == 0:
                print(f'  {i}/{len(keys)} {time.time() - t0:.0f}s', flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    print(f'molecules {len(keys)} rows {sum(len(p) for p in parts)} in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
