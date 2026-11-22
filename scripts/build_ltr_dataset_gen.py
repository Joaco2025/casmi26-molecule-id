"""Generated-candidate rows for the LTR dataset: for every holdout molecule, casmi.generate.candidate_rows applied to
the molecule's existing dataset rows (top-K rule order) + spectral analogs, written as rows compatible with
rows_<variant>.parquet of build_ltr_dataset.py (BASE + ENC features) plus the generation features.

Parents: the first 10 rule-ordered rows, the 5 best rows by enc_tani not already chosen, and the 10 best spectral
analogs (exclude_lib_ik of the holdout). Rows whose identity the harness excludes (exclude_ident: the class-3 truth's
tautomer duplicates in the pool) are never parents. Targets: the first 3 distinct formulas of the pool parents.
Pool-only features (pop, log_nsid, log_npmid, in_coconut, rule_score) are NaN; lib_cos = lib_matched = in_pool = 0;
rule_rank = K + gen_rank; mass_err_ppm from the formula mass; n_same_formula from the pool rows of that formula.
Labels by metric identity (a generated class-3 truth is a legitimate positive). `in_train` is never used.

Writes OUT/gen_rows_<variant>.parquet and OUT/gen_molecules_<variant>.parquet (n_gen, gen_hit, t_gen per molecule).
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdkit import Chem  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402

from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.chem import formula_mass  # noqa: E402
from casmi.generate import PARENT_KINDS, candidate_rows, formula_counts  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import analog_neighbours, molecule_mass  # noqa: E402
from casmi.validation import Holdout, load_enc_pred  # noqa: E402

HOLDOUT_DIRS = {'std': 'holdout_v2_s{seed}', 'honest': 'holdout_v2h_s{seed}'}
MOL_COLS = ['nb_n', 'nb_mcos_max', 'nb_mcos_mean', 'n_pool', 'is_pos', 'n_spectra', 'adduct_code']
NAN_COLS = ['pop', 'log_nsid', 'log_npmid', 'in_coconut', 'rule_score']
READ_COLS = ['variant', 'seed', 'molecule_id', 'truth_ident', 'cls', 'smiles', 'label', 'in_pool', 'enc_tani',
             'n_same_formula'] + MOL_COLS
G = {}


def _formula(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return CalcMolFormula(m) if m is not None else None


def select_parents(r: pd.DataFrame, excluded, n_rule=10, n_enc=5):
    """(smiles, rank, kind) of the pool/library parents from a molecule's rule-ordered rows; rows with label 1 whose
    identity is excluded by the harness are skipped."""
    ok = ~((r['label'].to_numpy() == 1) & r['truth_ident'].isin(excluded).to_numpy()) if excluded else \
        np.ones(len(r), bool)
    pos = np.flatnonzero(ok)
    rule = list(pos[:n_rule])
    by_enc = [i for i in pos[np.argsort(-r['enc_tani'].to_numpy()[pos], kind='stable')] if i not in rule][:n_enc]
    smiles = r['smiles'].to_numpy()
    return ([smiles[i] for i in rule + by_enc], [float(i) for i in rule + by_enc],
            [PARENT_KINDS['rule']] * len(rule) + [PARENT_KINDS['enc']] * len(by_enc))


def process(key):
    seed, mid = key
    h, r = G['holdouts'][seed], G['rows'][key]
    g = h.queries[h.queries['molecule_id'] == mid]
    t0 = time.time()
    excluded = h.exclude_ident.get(mid, set())
    neigh = analog_neighbours(g, G['analogs'], G['lib'], h.exclude_lib_ik.get(mid))
    ps, pr, pk = select_parents(r, excluded)
    na = neigh['smiles'].tolist()[:10]
    ps, pr, pk = ps + na, pr + [-1.0] * len(na), pk + [PARENT_KINDS['analog']] * len(na)
    pool_formula = {s: _formula(s) for s, ip in zip(r['smiles'], r['in_pool']) if ip == 1}
    targets = list(dict.fromkeys([pool_formula[s] for s in ps if s in pool_formula] +
                                 [f for f in pool_formula.values()]))
    targets = [f for f in targets if f][:3]
    probs = G['enc'].get((seed, mid))
    cand = candidate_rows(ps, pr, pk, targets, probs, neigh['smiles'].tolist(), neigh['mcos'].to_numpy(float),
                          exclude_smiles=r['smiles'].tolist(), time_budget=G['budget'], top_n=G['top_n'])
    t_gen = time.time() - t0
    first = r.iloc[0]
    truth_ident = first['truth_ident'] if isinstance(first['truth_ident'], str) else None
    truth = g['truth_smiles'].iat[0]
    tf = formula_counts(_formula(truth)) if truth_ident else None
    label = np.zeros(len(cand), np.int8)
    for i, (s, f) in enumerate(zip(cand['smiles'], cand['formula'])):
        if tf is not None and formula_counts(f) == tf and identity(s) == truth_ident:
            label[i] = 1
    mass = molecule_mass(g)
    nsf = {}
    for s, n in zip(r['smiles'], r['n_same_formula']):
        f = pool_formula.get(s)
        if f:
            nsf[f] = max(nsf.get(f, 0.0), float(n))
    out = cand.copy()
    out.insert(0, 'cls', int(first['cls']))
    out.insert(0, 'truth_ident', truth_ident)
    out.insert(0, 'molecule_id', mid)
    out.insert(0, 'seed', seed)
    out.insert(0, 'variant', G['variant'])
    out['label'] = label
    out['is_generated'] = 1
    out['in_first'] = 0
    out['lib_cos'], out['lib_matched'], out['in_pool'] = 0.0, 0.0, 0.0
    for c in MOL_COLS:
        out[c] = float(first[c])
    for c in NAN_COLS:
        out[c] = np.nan
    fm = np.array([formula_mass(f) or np.nan for f in out['formula']], float)
    out['mass_err_ppm'] = (fm - mass) / mass * 1e6
    out['n_same_formula'] = [nsf.get(f, 0.0) for f in out['formula']]
    out['frac_same_formula'] = out['n_same_formula'] / max(float(first['n_pool']), 1.0)
    out['rule_rank'] = float(G['k']) + out['gen_rank']
    summ = {'variant': G['variant'], 'seed': seed, 'molecule_id': mid, 'cls': int(first['cls']), 'n_gen': len(out),
            'gen_hit': bool(label.any()), 'gen_hit_rank': int(np.flatnonzero(label)[0]) if label.any() else -1,
            'n_parents': len(ps), 'targets': ';'.join(targets), 't_gen': t_gen}
    return out, summ


def _safe(key):
    try:
        return process(key)
    except Exception as exc:   # noqa: BLE001 - reported, fails the build below
        import traceback
        return key, f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/artifacts/ltr_data_enc_2247113')
    ap.add_argument('--variant', required=True, choices=['std', 'honest'])
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--k', type=int, default=500)
    ap.add_argument('--holdouts-root', default='data/artifacts')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--enc-pred', nargs='+', required=True)
    ap.add_argument('--top-n', type=int, default=200)
    ap.add_argument('--time-budget', type=float, default=5.0)
    ap.add_argument('--limit', type=int, default=0, help='first N molecules per seed (smoke runs)')
    ap.add_argument('--keys', nargs='*', default=None, help='only these seed:molecule_id (debugging)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(',')]
    rows = pd.read_parquet(Path(args.data) / f'rows_{args.variant}.parquet', columns=READ_COLS)
    rows = rows[rows['seed'].isin(seeds)]
    rows = rows[rows.groupby(['seed', 'molecule_id'], sort=False).cumcount() < args.k]
    by_key = {(int(s), m): d.reset_index(drop=True) for (s, m), d in rows.groupby(['seed', 'molecule_id'], sort=False)}
    keys = list(by_key)
    if args.limit:
        cls_of = {k: int(d['cls'].iat[0]) for k, d in by_key.items()}
        keys = [k for s in seeds for c in (1, 2, 3, 4) for k in [k for k in keys if k[0] == s and cls_of[k] == c][:args.limit]]
    if args.keys:
        want = {(int(x.split(':')[0]), x.split(':', 1)[1]) for x in args.keys}
        keys = [k for k in keys if k in want]
    G.update(rows=by_key, variant=args.variant, k=args.k, budget=args.time_budget, top_n=args.top_n,
             holdouts={s: Holdout.load(Path(args.holdouts_root) / HOLDOUT_DIRS[args.variant].format(seed=s))
                       for s in seeds},
             lib=SpectralLibrary.load(args.library, mmap=True), analogs=AnalogIndex.load(args.analogs, mmap=True),
             enc=load_enc_pred(args.enc_pred))
    del rows
    print(f'{args.variant}: {len(keys)} molecules, workers={args.workers}', flush=True)
    t0, parts, mols, failed = time.time(), [], [], []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_safe, keys, chunksize=2), 1):
            if isinstance(res[1], str):
                failed.append(res)
            else:
                parts.append(res[0])
                mols.append(res[1])
            if i % 500 == 0:
                print(f'  {i}/{len(keys)} {time.time() - t0:.0f}s failed={len(failed)}', flush=True)
    if failed:
        print(f'FAILED {len(failed)}: {failed[:5]}', flush=True)
        if len(failed) > 0.01 * len(keys):
            raise SystemExit('more than 1% of molecules failed; nothing written')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df.to_parquet(out / f'gen_rows_{args.variant}.parquet', index=False)
    m = pd.DataFrame(mols)
    m.to_parquet(out / f'gen_molecules_{args.variant}.parquet', index=False)
    print(f'wrote {len(df)} rows for {len(m)} molecules in {time.time() - t0:.0f}s', flush=True)
    for c, d in m.groupby('cls'):
        print(f'  cls {c}: n={len(d)} gen_hit={d["gen_hit"].mean():.3f} n_gen={d["n_gen"].mean():.0f} '
              f't_gen mean={d["t_gen"].mean():.2f}s p95={d["t_gen"].quantile(0.95):.2f}s', flush=True)


if __name__ == '__main__':
    main()
