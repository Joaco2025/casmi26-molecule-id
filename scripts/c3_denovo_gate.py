"""Cost/benefit of the de novo source under a per-molecule gate: GD model where the gate fires, the edits-only model
elsewhere. Reads an eval_gen_v3 rows parquet (rr:<base>, rr:<gd>, lib_cos_max, nb_mcos_max, pool_enc_max) and the
de novo mols.parquet (sec per molecule, truth rank by lp). Prints lb_v31 / lb_v3 / c3 per gate with the share of
molecules gated and the projected de novo seconds for 1,200 molecules on 4 CPUs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.lbstats import class_weighted_bootstrap, weighted_score  # noqa: E402
from casmi.validation import CLASS_KEYS_V31, LB_WEIGHTS_V3, LB_WEIGHTS_V31  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rows')
    ap.add_argument('--mols', required=True)
    ap.add_argument('--base', default='G-nopop2')
    ap.add_argument('--gd', default='GD-nopop')
    ap.add_argument('--sec', type=float, default=None, help='de novo seconds per molecule (overrides mols.parquet)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    df = pd.read_parquet(a.rows)
    mols = pd.read_parquet(a.mols)[['seed', 'molecule_id', 'sec', 'gen_rank_lp', 'gen_rank_enc']]
    df = df.merge(mols, on=['seed', 'molecule_id'], how='left')
    key = [f'{s}:{m}' for s, m in zip(df['seed'], df['molecule_id'])]
    cls_of = dict(zip(key, [CLASS_KEYS_V31[int(c)] for c in df['cls']]))
    cluster = dict(zip(key, [t if isinstance(t, str) else k for t, k in zip(df['truth'], key)]))
    sec = a.sec if a.sec is not None else float(df['sec'].mean())
    base = dict(zip(key, df[f'rr:{a.base}']))
    gates = {'all': np.ones(len(df), bool)}
    for t in (0.5, 0.6, 0.7, 0.8):
        gates[f'lib_cos_max<{t}'] = (df['lib_cos_max'] < t).to_numpy()
    for t in (0.6, 0.7, 0.8):
        gates[f'nb_mcos_max<{t}'] = (df['nb_mcos_max'] < t).to_numpy()
    for q in (0.25, 0.5, 0.75):
        t = float(df['pool_enc_max'].quantile(q))
        gates[f'pool_enc_max<q{q}'] = (df['pool_enc_max'] < t).to_numpy()
    gates['lib<0.7&nb<0.8'] = ((df['lib_cos_max'] < 0.7) & (df['nb_mcos_max'] < 0.8)).to_numpy()
    out = {'sec_per_mol_denovo': sec, 'gates': {}}
    print(f'de novo {sec:.1f} s/mol (1 thread); base={a.base} gd={a.gd}')
    print('| gate | share | c3 share | lb_v31 | vs base [IC95] | lb_v3 | c3 | de novo h (1200 mol, 4 CPU) |')
    print('|---|---|---|---|---|---|---|---|')
    for name, g in gates.items():
        rr = dict(zip(key, np.where(g, df[f'rr:{a.gd}'], df[f'rr:{a.base}'])))
        b = class_weighted_bootstrap(base, rr, cls_of, LB_WEIGHTS_V31, n=1000, clusters=cluster)
        c3 = float(np.mean([v for k, v in rr.items() if cls_of[k] == 'c3']))
        share, c3s = float(g.mean()), float(g[(df['cls'] == 3).to_numpy()].mean())
        hours = share * 1200 * sec / 4 / 3600
        e = {'share': share, 'c3_share': c3s, 'lb_v31': weighted_score(rr, cls_of, LB_WEIGHTS_V31), 'vs_base': b,
             'lb_v3': weighted_score(rr, cls_of, LB_WEIGHTS_V3), 'c3': c3, 'hours': hours}
        out['gates'][name] = e
        print(f'| {name} | {share:.2f} | {c3s:.2f} | {e["lb_v31"]:.4f} | {b["diff"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}] | '
              f'{e["lb_v3"]:.4f} | {c3:.4f} | {hours:.2f} |', flush=True)
    c3 = df[df['cls'] == 3]
    hit = c3['gen_rank_lp'].fillna(0) > 0
    out['c3_truth_lp_rank'] = {f'<= {k}': float(((c3['gen_rank_lp'] > 0) & (c3['gen_rank_lp'] <= k)).mean())
                               for k in (5, 10, 25, 50, 100)}
    print('c3 truth among de novo by lp rank:', out['c3_truth_lp_rank'], f'(any {hit.mean():.3f})')
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
