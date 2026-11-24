"""Evaluate the de novo generator (casmi/generator.py) on local holdout molecules, and the merge with the ranking.

`gen` sub-command: for every molecule of the chosen classes, decode structures from the encoder's predicted bit
probabilities (enc_pred_*) and a formula: the truth's formula (--formula truth, oracle: the class-3 headline number) or
the leading formulas of the existing ranking (--formula c3eval, read from scripts/c3_eval.py output: realistic).
Generated structures are scored by decoder log-prob (lp), soft Tanimoto to the encoder probabilities (enc,
casmi.ltr.encoder_features) and their sum of ranks (mix). Writes mols.parquet (one row per molecule: truth rank under
each ordering, best Tanimoto to the truth, seconds), cands.parquet (generated structures) and summary.json.

`merge` sub-command: inserts the top generated structures after position k of the existing ranking (c3_eval rank_ltr)
when a confidence gate passes, and reports MRR@25 per class and mrr_lb_est (c1/c2/c2b only move down when something
is inserted above their truth; their truth is in the pool, so a generated copy would be deduplicated).
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

ORDERS = ('lp', 'enc', 'mix')
G_ = {}


def merged_rr(base_rank: int, gen_rank: int, k: int, n_ins: int, cutoff: int = 25) -> float:
    """Reciprocal rank after inserting n_ins generated structures after base position k (ranks 1-based, 0 = absent)."""
    if base_rank and base_rank <= k:
        pos = base_rank
    elif base_rank:
        pos = base_rank + n_ins
    elif gen_rank and gen_rank <= n_ins:
        pos = k + gen_rank
    else:
        return 0.0
    return 1.0 / pos if pos <= cutoff else 0.0


def recall_summary(df: pd.DataFrame, col: str = 'gen_rank') -> dict:
    r = df[col].to_numpy()
    out = {'n': int(len(df))}
    for k in (1, 10, 25, 100):
        out[f'top{k}'] = float(np.mean((r > 0) & (r <= k))) if len(r) else 0.0
    out['mrr25'] = float(np.mean(np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0))) if len(r) else 0.0
    if 'best_tani' in df:
        out['best_tani_mean'] = float(df['best_tani'].mean())
    return out


def _rank_of(smiles_sorted, truth_id):
    from casmi.metric import identity
    if truth_id is None:
        return 0
    for i, s in enumerate(smiles_sorted, 1):
        if identity(s) == truth_id:
            return i
    return 0


def _generate(probs, formulas):
    """Decode for each formula (budget split evenly) -> DataFrame smiles, lp, formula (unique by identity)."""
    from casmi import generator as G
    from casmi.metric import identity
    model, vocab, a = G_['model'], G_['vocab'], G_['args']
    rows, seen = [], set()
    per = max(1, a.n_return // max(1, len(formulas)))
    for f in formulas:
        fv = G.parse_formula(f)
        if fv is None:
            continue
        if a.mode == 'beam':
            out = G.beam_search(model, vocab, probs, fv, beam=a.beam, n_return=per, max_len=a.max_len)
        else:
            out = G.sample(model, vocab, probs, fv, n=a.n_samples, temperature=a.temperature, seed=0,
                           max_len=a.max_len)[:per]
        for smi, lp in out:
            key = identity(smi) or smi
            if key not in seen:
                seen.add(key)
                rows.append((smi, lp, f))
    return pd.DataFrame(rows, columns=['smiles', 'lp', 'formula'])


def _process(key):
    import torch
    from casmi.fingerprints import morgan_packed, tanimoto_one_to_many
    from casmi.generator import formula_vector, ELEMENTS
    from casmi.ltr import encoder_features
    from casmi.metric import identity
    torch.set_num_threads(G_['args'].threads)
    seed, mid, cls, truth, formulas = key
    probs = G_['enc'][(seed, mid)]
    t0 = time.time()
    gen = _generate(probs, formulas)
    sec = time.time() - t0
    rec = {'seed': seed, 'molecule_id': mid, 'cls': cls, 'n_gen': len(gen), 'sec': sec, 'formulas': ';'.join(formulas)}
    tf = formula_vector(truth)
    rec['truth_formula_in'] = any(np.array_equal(formula_vector_from(f), tf) for f in formulas)
    if len(gen):
        fps = morgan_packed(gen['smiles'].tolist())
        gen['enc'] = encoder_features(fps, np.asarray(probs, np.float32))['enc_tani']
        gen['mix'] = -(gen['lp'].rank(ascending=False) + gen['enc'].rank(ascending=False))
        gen['tani_truth'] = tanimoto_one_to_many(morgan_packed([truth])[0], fps)
        rec['best_tani'] = float(gen['tani_truth'].max())
        rec['top1_enc'] = float(gen['enc'].max())
        rec['top1_lp'] = float(gen['lp'].max())
    else:
        rec.update(best_tani=0.0, top1_enc=0.0, top1_lp=np.nan)
    tid = identity(truth)
    for o in ORDERS:
        if len(gen):
            g = gen.sort_values(o, ascending=False, kind='stable')
            rec[f'gen_rank_{o}'] = _rank_of(g['smiles'].tolist(), tid)
            gen[f'rank_{o}'] = np.argsort(np.argsort(-gen[o].to_numpy(), kind='stable'), kind='stable') + 1
        else:
            rec[f'gen_rank_{o}'] = 0
    gen = gen.assign(seed=seed, molecule_id=mid)
    return rec, gen.drop(columns=['tani_truth'], errors='ignore')


def formula_vector_from(f):
    from casmi.generator import parse_formula
    return parse_formula(f)


def _safe(key):
    try:
        return _process(key)
    except Exception as exc:   # noqa: BLE001
        return {'seed': key[0], 'molecule_id': key[1], 'cls': key[2], 'error': f'{type(exc).__name__}: {exc}'}, None


def _formula_str(v):
    from casmi.generator import ELEMENTS
    return ''.join(f'{e}{int(n) if n != 1 else ""}' for e, n in zip(ELEMENTS, v) if n)


def cmd_gen(a):
    import torch
    from casmi.generator import formula_vector, load_generator
    from casmi.validation import Holdout, load_enc_pred, seed_of
    torch.set_num_threads(a.threads)
    model, cfg, vocab = load_generator(a.model)
    enc = load_enc_pred(a.enc_pred)
    c3e = {}
    if a.formula == 'c3eval':
        for p in a.c3_eval:
            d = pd.read_parquet(p)
            for r in d.itertuples(index=False):
                c3e[(int(r.seed), r.molecule_id)] = [t for t in str(r.targets or '').split(';') if t][:a.n_formulas]
    classes = [int(c) for c in a.classes.split(',')]
    keys = []
    for h in a.holdouts:
        seed = seed_of(h)
        t = Holdout.load(h).queries.groupby('molecule_id').agg(cls=('cls', 'first'), smi=('truth_smiles', 'first'))
        t = t[t['cls'].isin(classes)]
        if a.limit:
            t = t.groupby('cls').head(a.limit)
        for mid, cls, smi in t.itertuples():
            if (seed, mid) not in enc:
                continue
            if a.formula == 'truth':
                fv = formula_vector(smi)
                formulas = [_formula_str(fv)] if fv is not None else []
            else:
                if (seed, mid) not in c3e:
                    continue
                formulas = c3e[(seed, mid)]
            keys.append((seed, mid, int(cls), smi, formulas))
    G_.update(model=model, vocab=vocab, enc=enc, args=a)
    print(f'{len(keys)} molecules, mode={a.mode} beam={a.beam} n_return={a.n_return} workers={a.workers} '
          f'threads={a.threads}', flush=True)
    t0 = time.time()
    recs, cands = [], []
    with mp.get_context('fork').Pool(a.workers) as pool:
        for i, (r, g) in enumerate(pool.imap_unordered(_safe, keys, chunksize=1), 1):
            recs.append(r)
            if g is not None and len(g):
                cands.append(g)
            if i % 50 == 0:
                print(f'  {i}/{len(keys)} {time.time() - t0:.0f}s', flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mols = pd.DataFrame(recs)
    mols.to_parquet(out / 'mols.parquet', index=False)
    if cands:
        pd.concat(cands, ignore_index=True).to_parquet(out / 'cands.parquet', index=False)
    ok = mols[mols['error'].isna()] if 'error' in mols else mols
    summ = {'model': a.model, 'formula': a.formula, 'mode': a.mode, 'beam': a.beam, 'n_return': a.n_return,
            'n_err': int(len(mols) - len(ok)), 'sec_per_mol': float(ok['sec'].mean()) if len(ok) else 0.0,
            'sec_per_mol_p90': float(ok['sec'].quantile(0.9)) if len(ok) else 0.0, 'threads': a.threads,
            'wall': round(time.time() - t0), 'by_class': {}}
    for c, g in ok.groupby('cls'):
        summ['by_class'][str(c)] = {o: recall_summary(g, f'gen_rank_{o}') for o in ORDERS}
        summ['by_class'][str(c)]['truth_formula_in'] = float(g['truth_formula_in'].mean())
        summ['by_class'][str(c)]['n_gen_mean'] = float(g['n_gen'].mean())
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1), flush=True)


def cmd_merge(a):
    """Grid over (k, n_ins, gate) using c3_eval baseline ranks and gen mols.parquet (same seeds/molecules)."""
    from casmi.validation import LB_WEIGHTS
    base = pd.concat([pd.read_parquet(p) for p in a.c3_eval], ignore_index=True)
    base = base[base.get('error', pd.Series(index=base.index, dtype=object)).isna()] if 'error' in base else base
    gen = pd.concat([pd.read_parquet(p) for p in a.gen], ignore_index=True)
    df = base[['seed', 'molecule_id', 'cls', 'rank_ltr', 'base_top1_enc']].merge(
        gen[['seed', 'molecule_id', 'top1_enc', 'top1_lp', f'gen_rank_{a.order}']], on=['seed', 'molecule_id'],
        how='left')
    df[f'gen_rank_{a.order}'] = df[f'gen_rank_{a.order}'].fillna(0).astype(int)
    df.loc[df['cls'] != 3, f'gen_rank_{a.order}'] = 0
    df['top1_enc'] = df['top1_enc'].fillna(-1)
    keys = {1: 'c1', 2: 'c2', 3: 'c3', 4: 'c2b'}
    rows = []
    for k in (0, 1, 3, 5, 10, 15, 20, 24):
        for n_ins in (1, 3, 5, 10, 25):
            for margin in (-1.0, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 9.0):
                gate = df['top1_enc'] > df['base_top1_enc'] + margin
                rr = [merged_rr(int(b), int(g), k, n_ins if ok else 0) for b, g, ok in
                      zip(df['rank_ltr'], df[f'gen_rank_{a.order}'], gate)]
                df['_rr'] = rr
                res = {'k': k, 'n_ins': n_ins, 'margin': margin, 'gate_rate': float(gate.mean())}
                for c, key in keys.items():
                    res[key] = float(df.loc[df['cls'] == c, '_rr'].mean()) if (df['cls'] == c).any() else 0.0
                res['lb'] = sum(w * res[kk] for kk, w in LB_WEIGHTS.items())
                rows.append(res)
    grid = pd.DataFrame(rows).sort_values('lb', ascending=False)
    base_rr = {key: float(df.loc[df['cls'] == c, 'rank_ltr'].map(lambda r: 1 / r if 0 < r <= 25 else 0).mean())
               for c, key in keys.items() if (df['cls'] == c).any()}
    base_rr['lb'] = sum(w * base_rr.get(kk, 0) for kk, w in LB_WEIGHTS.items())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out.with_suffix('.csv'), index=False)
    res = {'baseline': base_rr, 'best': grid.head(10).to_dict('records'), 'n': int(len(df)), 'order': a.order}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gen')
    g.add_argument('--model', required=True)
    g.add_argument('--holdouts', nargs='+', default=[f'data/artifacts/holdout_v2h_s{i}' for i in range(5)])
    g.add_argument('--enc-pred', nargs='+', default=[f'data/artifacts/enc_pred_2247113/s{i}.parquet' for i in range(5)])
    g.add_argument('--classes', default='3')
    g.add_argument('--formula', default='truth', choices=['truth', 'c3eval'])
    g.add_argument('--c3-eval', nargs='*', default=[])
    g.add_argument('--n-formulas', type=int, default=3)
    g.add_argument('--mode', default='beam', choices=['beam', 'sample'])
    g.add_argument('--beam', type=int, default=32)
    g.add_argument('--n-return', type=int, default=100)
    g.add_argument('--n-samples', type=int, default=256)
    g.add_argument('--temperature', type=float, default=1.0)
    g.add_argument('--max-len', type=int, default=None)
    g.add_argument('--limit', type=int, default=0)
    g.add_argument('--workers', type=int, default=8)
    g.add_argument('--threads', type=int, default=1)
    g.add_argument('--out', required=True)
    m = sub.add_parser('merge')
    m.add_argument('--c3-eval', nargs='+', required=True)
    m.add_argument('--gen', nargs='+', required=True, help='mols.parquet files of `gen` (realistic formulas)')
    m.add_argument('--order', default='enc', choices=ORDERS)
    m.add_argument('--out', required=True)
    a = ap.parse_args()
    cmd_gen(a) if a.cmd == 'gen' else cmd_merge(a)


if __name__ == '__main__':
    main()
