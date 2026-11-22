"""Overlap of class-3 hits between the edit generator (build_ltr_dataset_gen gen_molecules_<variant>.parquet: truth
among the top-200 generated rows) and the de novo decoder (generate_candidates.py mols.parquet: truth rank under each
ordering among its n_return structures). Prints a 2x2 table per class and the union coverage."""
import argparse
import json

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--edits', required=True, help='gen_molecules_<variant>.parquet')
    ap.add_argument('--denovo', required=True, help='mols.parquet of generate_candidates.py gen')
    ap.add_argument('--order', default='enc')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    e = pd.read_parquet(args.edits)[['seed', 'molecule_id', 'cls', 'gen_hit', 'gen_hit_rank']]
    d = pd.read_parquet(args.denovo)
    d = d[['seed', 'molecule_id', f'gen_rank_{args.order}', 'sec']].rename(columns={f'gen_rank_{args.order}': 'dn_rank'})
    m = e.merge(d, on=['seed', 'molecule_id'], how='inner')
    out = {}
    for c, g in m.groupby('cls'):
        ed, dn = g['gen_hit'].astype(bool), g['dn_rank'] > 0
        dn25 = (g['dn_rank'] > 0) & (g['dn_rank'] <= 25)
        out[int(c)] = {'n': len(g), 'edits': float(ed.mean()), 'denovo': float(dn.mean()), 'denovo_top25': float(dn25.mean()),
                       'both': float((ed & dn).mean()), 'only_edits': float((ed & ~dn).mean()),
                       'only_denovo': float((~ed & dn).mean()), 'union': float((ed | dn).mean()),
                       'only_denovo_top25': float((~ed & dn25).mean()), 'denovo_sec_mean': float(g['sec'].mean())}
        print(f'cls {c}: ' + ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in out[c].items()),
              flush=True)
    with open(args.out, 'w') as fh:
        json.dump({'order': args.order, 'by_class': out}, fh, indent=1)


if __name__ == '__main__':
    main()
