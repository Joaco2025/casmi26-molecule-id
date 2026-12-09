"""FIORA OS v1.0.0 as a feature of the head stage, out of fold (cut B; reports/lessons/fiora_head_2026-12-02.md).

  fiora_head.py score  --head runs/2251392/head --spectra v31=a.parquet[,b] v2h=... --fiora-src S --fiora-extra X \
      --out runs/$ID/fiora_head --workers 64
      -> out/scores.parquet (variant, seed, molecule_id, smiles, pos, fio_ent, fio_cos, fio_n)
         out/scores_v31.parquet, out/scores_v2h.parquet (what head_stage_oof.py --judge reads, column fio_ent)
         out/mol.parquet (variant, seed, molecule_id, fio_mode, query_mode, n_cond, cpu_s, n_struct)
         out/score.json  (coverage, timing)
  fiora_head.py strata --rr runs/$ID/head_rr.parquet --col-a 'rr:ice_only|reorder_r0.020' \
      --col-b 'rr:ice_fio|reorder_r0.020' --fiora runs/$ID/fiora_head --head runs/2251392/head --seeds 0 1 2 \
      --library data/artifacts/library --test data/test.parquet --out reports/lessons/x.json

Scoring is exactly scripts/fiora_pairs.py (query_conditions / score_molecule / fiora_predict: entropy similarity of
the energy-summed FIORA spectrum against each FIORA-modelable query spectrum, averaged over the molecule's spectra),
on the K = 10 head rows of every molecule instead of the truth-leader pair. Rows FIORA cannot score keep NaN (the
head's judge_cov is the coverage flag). Nothing here knows which row is the truth."""
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import fiora_pairs as fp  # noqa: E402

KEYS = ['variant', 'seed', 'molecule_id']


def query_mode(adducts):
    """'pos' / 'neg' / 'both' from the query adducts of a molecule (all of them, FIORA-modelable or not)."""
    modes = {'pos' if a.endswith('+') else 'neg' for a in adducts if isinstance(a, str) and a[-1:] in '+-'}
    return None if not modes else (modes.pop() if len(modes) == 1 else 'both')


def molecule_items(head: pd.DataFrame, spectra: dict):
    """([(key, head smiles in pos order, spectra rows)], molecules without spectra)."""
    items, missing = [], 0
    h = head.sort_values(KEYS + ['pos'], kind='stable')
    for (v, s, mid), g in h.groupby(KEYS, sort=False):
        k = (v, int(s), str(mid))
        if k not in spectra:
            missing += 1
            continue
        items.append((k, g['smiles'].tolist(), spectra[k]))
    return items, missing


def variant_tables(scores: pd.DataFrame) -> dict:
    """{variant: seed, molecule_id, smiles, fio_ent, ...}: the per-variant tables head_stage_oof.merge_judge reads."""
    cols = ['seed', 'molecule_id', 'smiles', 'fio_ent'] + [c for c in scores.columns
                                                           if c not in KEYS + ['smiles', 'fio_ent']]
    return {v: g[cols].reset_index(drop=True) for v, g in scores.groupby('variant', sort=True)}


def fiora_covered(spectra: pd.DataFrame) -> set:
    """molecule_ids with at least one query spectrum FIORA can be compared with (modelled adduct + energy)."""
    return {str(mid) for mid, g in spectra.groupby('molecule_id', sort=False)
            if fp.query_conditions(g.reset_index(drop=True))}


def truth_in_lib(truths, libs: dict, lib: str) -> np.ndarray:
    return np.array([isinstance(t, str) and lib in libs.get(t, set()) for t in truths], bool)


def strata_masks(ice, fio, mode, plus) -> dict:
    """Molecule masks: ICEBERG in the head yes/no, FIORA scored some head row yes/no, query mode, truth with
    pluskal_ms2 spectra yes/no, and FIORA-covered split by pluskal."""
    ice, fio, plus = (np.asarray(x, bool) for x in (ice, fio, plus))
    mode = np.asarray(mode, dtype=object)
    out = {'ice:yes': ice, 'ice:no': ~ice, 'fiora:yes': fio, 'fiora:no': ~fio}
    for m in ('pos', 'neg', 'both'):
        out[f'mode:{m}'] = mode == m
    out['mode:none'] = np.array([x is None for x in mode], bool)
    out['pluskal_truth:yes'], out['pluskal_truth:no'] = plus, ~plus
    out['fiora:yes&pluskal_truth:yes'], out['fiora:yes&pluskal_truth:no'] = fio & plus, fio & ~plus
    out['ice:no&fiora:yes'] = ~ice & fio
    return out


def paired_strata(rr: pd.DataFrame, col_a: str, col_b: str, masks: dict, seeds, n_boot: int = 1000) -> dict:
    """rr(b) - rr(a) per stratum on the molecules of `seeds` (cluster bootstrap by truth identity, v3.2 weights as in
    head_stage_oof; inside a stratum the v3.2 delta is the stratum's contribution, not renormalised)."""
    import head_rerank as hr
    sel = rr['seed'].isin(list(seeds)).to_numpy()
    cls = rr['cname'].to_numpy()
    unit = np.where(rr['truth'].map(lambda t: isinstance(t, str)), rr['truth'].astype(str),
                    rr[KEYS].astype(str).agg(':'.join, axis=1))
    d = (rr[col_b] - rr[col_a]).to_numpy(float)
    out = {}
    for name, m in {'all': np.ones(len(rr), bool), **masks}.items():
        msk = sel & np.asarray(m, bool)
        if not msk.any():
            out[name] = {'n': 0}
            continue
        b = hr.Boot(cls, unit, hr.W_V32, n=n_boot, mask=msk)
        r = b.deltas(d[msk])
        out[name] = {'n': int(msk.sum()), 'n_changed': int((d[msk] != 0).sum()), **r}
    return out


def cpu_estimate(cpu_s_per_molecule, n_test_molecules: int, covered_share: float, cpus: int = 4,
                 budget_s: float = 700.0) -> dict:
    x = np.asarray(cpu_s_per_molecule, float)
    n = int(round(n_test_molecules * covered_share))
    tot = float(x.mean() * n)
    return {'cpu_s_per_covered_molecule_mean': float(x.mean()),
            'cpu_s_per_covered_molecule_p95': float(np.percentile(x, 95)),
            'covered_test_molecules': n, 'cpu_s_total': tot, 'wall_s_on_cpus': tot / cpus,
            'budget_s': budget_s, 'fits_budget': bool(tot / cpus <= budget_s)}


# ---------------------------------------------------------------- FIORA side
def work(item):
    import torch
    torch.set_num_threads(1)
    key, smiles, spectra = item
    cond = fp.query_conditions(spectra)
    conds = fp.distinct_conditions(cond)
    preds, errors, t0 = {}, [], time.process_time()
    w0 = time.time()
    if conds:
        for s in dict.fromkeys(smiles):
            try:
                preds.update(fp.fiora_predict(s, conds))
            except Exception as e:   # noqa: BLE001  a structure FIORA cannot handle: no score for it
                errors.append(f'{s}: {type(e).__name__}: {str(e)[:160]}')
    res, _ = fp.score_molecule(list(dict.fromkeys(smiles)), spectra, cond, preds)
    rows = [{'variant': key[0], 'seed': key[1], 'molecule_id': key[2], 'smiles': s, 'pos': p, **res[s]}
            for p, s in enumerate(smiles)]
    mol = {'variant': key[0], 'seed': key[1], 'molecule_id': key[2], 'fio_mode': fp.pair_mode(cond),
           'query_mode': query_mode(spectra['adduct'].tolist()), 'n_cond': len(conds),
           'cpu_s': time.process_time() - t0 if conds else 0.0, 'wall_s': time.time() - w0 if conds else 0.0,
           'n_struct': len(dict.fromkeys(smiles)) if conds else 0}
    return rows, mol, errors


def cmd_score(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    head = pd.read_parquet(Path(a.head) / 'head.parquet', columns=KEYS + ['smiles', 'pos'])
    head['molecule_id'] = head['molecule_id'].astype(str)
    if a.seeds:
        head = head[head['seed'].isin(a.seeds)]
    spectra = fp.load_spectra(a.spectra)
    items, missing = molecule_items(head, spectra)
    if a.limit:
        items = items[:a.limit]
    print(f'head rows {len(head)}, molecules with spectra {len(items)}, without {missing}; workers {a.workers}',
          flush=True)
    fp._load_fiora(a.fiora_src, a.fiora_extra)
    print(f'FIORA model {fp.G["version"]}', flush=True)
    t0, rows, mols, errors = time.time(), [], [], []
    with get_context('fork').Pool(a.workers) as pool:
        for i, (r, m, er) in enumerate(pool.imap_unordered(work, items, chunksize=4), 1):
            rows.extend(r); mols.append(m); errors.extend(er)
            if i % 500 == 0 or i == len(items):
                print(f'  {i}/{len(items)} wall {time.time() - t0:.0f}s errors {len(errors)}', flush=True)
    wall = time.time() - t0
    out.mkdir(parents=True)
    df = pd.DataFrame(rows)
    mol = pd.DataFrame(mols)
    df.to_parquet(out / 'scores.parquet', index=False)
    for v, t in variant_tables(df).items():
        t.to_parquet(out / f'scores_{v}.parquet', index=False)
    mol.to_parquet(out / 'mol.parquet', index=False)
    cov = mol[mol['n_cond'] > 0]
    scored = df.groupby(KEYS)['fio_ent'].apply(lambda x: x.notna().any())
    rep = {'args': vars(a), 'fiora_version': fp.G['version'], 'head_rows': int(len(head)),
           'molecules_with_spectra': len(items), 'molecules_without_spectra': missing,
           'molecules_fiora_modelable': int(len(cov)), 'molecules_with_a_scored_row': int(scored.sum()),
           'rows': int(len(df)), 'rows_scored': int(df['fio_ent'].notna().sum()), 'errors': len(errors),
           'errors_head': errors[:10], 'wall_s': wall,
           'fiora_mode_counts': cov['fio_mode'].value_counts().to_dict(),
           'timing': {'cpu_s_total': float(cov['cpu_s'].sum()),
                      'cpu_s_per_covered_molecule_mean': float(cov['cpu_s'].mean()) if len(cov) else None,
                      'cpu_s_per_covered_molecule_median': float(cov['cpu_s'].median()) if len(cov) else None,
                      'cpu_s_per_structure': float(cov['cpu_s'].sum() / max(cov['n_struct'].sum(), 1)),
                      'conditions_per_molecule_mean': float(cov['n_cond'].mean()) if len(cov) else None}}
    (out / 'score.json').write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != 'args'}, default=str), flush=True)


def cmd_strata(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    rr = pd.read_parquet(a.rr)
    rr['molecule_id'] = rr['molecule_id'].astype(str)
    fio = Path(a.fiora)
    mol = pd.read_parquet(fio / 'mol.parquet')
    mol['molecule_id'] = mol['molecule_id'].astype(str)
    sc = pd.read_parquet(fio / 'scores.parquet', columns=KEYS + ['fio_ent'])
    sc['molecule_id'] = sc['molecule_id'].astype(str)
    any_fio = sc.groupby(KEYS)['fio_ent'].apply(lambda x: x.notna().any()).rename('fio_any').reset_index()
    head = pd.read_parquet(Path(a.head) / 'head.parquet', columns=KEYS + ['ice'])
    head['molecule_id'] = head['molecule_id'].astype(str)
    any_ice = head.groupby(KEYS)['ice'].apply(lambda x: np.isfinite(x.to_numpy(float)).any()).rename('ice_any')
    for t in (mol, any_fio):
        t['seed'] = t['seed'].astype(rr['seed'].dtype)
    any_ice = any_ice.reset_index()
    any_ice['seed'] = any_ice['seed'].astype(rr['seed'].dtype)
    m = rr.merge(mol[KEYS + ['query_mode']], on=KEYS, how='left', validate='one_to_one') \
          .merge(any_fio, on=KEYS, how='left', validate='one_to_one') \
          .merge(any_ice, on=KEYS, how='left', validate='one_to_one')
    assert len(m) == len(rr)
    meta = pd.read_parquet(Path(a.library) / 'meta.parquet', columns=['ik', 'ingest_lib'])
    libs = meta.groupby('ik', sort=False)['ingest_lib'].agg(lambda x: set(x.astype(str))).to_dict()
    plus = truth_in_lib(m['truth'], libs, a.lib)
    in_any = np.array([isinstance(t, str) and t in libs for t in m['truth']], bool)
    masks = strata_masks(m['ice_any'].fillna(False).to_numpy(bool), m['fio_any'].fillna(False).to_numpy(bool),
                         m['query_mode'].where(m['query_mode'].notna(), None).to_numpy(object), plus)
    sel = m['seed'].isin(a.seeds).to_numpy()
    rep = {'args': vars(a), 'source': f'{a.col_b} minus {a.col_a}, seeds {a.seeds}',
           'shares': {k: float(v[sel].mean()) for k, v in masks.items()},
           'truth_in_library_any': float(in_any[sel].mean()),   # sanity: the truth ident is the library ik
           'truth_in_library_by_class': {c: {'any': float(in_any[sel & (m['cname'] == c).to_numpy()].mean()),
                                             a.lib: float(plus[sel & (m['cname'] == c).to_numpy()].mean())}
                                         for c in sorted(m.loc[sel, 'cname'].unique())},
           'strata': paired_strata(m, a.col_a, a.col_b, masks, a.seeds, a.n_boot)}
    for name, r in rep['strata'].items():
        if r['n']:
            v = r['v32']
            cl = ' '.join(f'{c}={x["diff"]:+.4f}[{x["lo"]:+.4f},{x["hi"]:+.4f}]' for c, x in r['class'].items())
            print(f'| {name} | n {r["n"]} | changed {r["n_changed"]} | v3.2 {v["diff"]:+.4f} [{v["lo"]:+.4f}, '
                  f'{v["hi"]:+.4f}] | {cl} |', flush=True)
    if a.test:   # kernel CPU: test molecules FIORA would score x measured CPU per covered molecule / 4 CPU
        t = pd.read_parquet(a.test)
        t['molecule_id'] = t['molecule_id'].astype(str)
        cols = [c for c in ('adduct', 'collision_energy_ev') if c in t.columns]
        if len(cols) == 2:
            n_test = int(t['molecule_id'].nunique())
            share = len(fiora_covered(t)) / max(n_test, 1)
            cov = mol[mol['n_cond'] > 0]
            rep['cpu'] = {'test_molecules': n_test, 'test_fiora_modelable_share': share,
                          'harness_fiora_modelable_share': float((mol['n_cond'] > 0).mean()),
                          **cpu_estimate(cov['cpu_s'], n_test, share, a.cpus, a.budget)}
        else:
            rep['cpu'] = {'error': f'test parquet lacks adduct / collision_energy_ev: {list(t.columns)[:20]}'}
        print('cpu:', json.dumps(rep['cpu']), flush=True)
    print('shares:', json.dumps(rep['shares']), 'truth in library:', json.dumps(rep['truth_in_library_by_class']),
          flush=True)
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(f'-> {out}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('score')
    p.add_argument('--head', required=True)
    p.add_argument('--spectra', nargs='+', required=True, help='variant=a.parquet[,b.parquet]')
    p.add_argument('--fiora-src', required=True)
    p.add_argument('--fiora-extra', required=True)
    p.add_argument('--seeds', nargs='*', type=int, default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, default=0, help='first N molecules (smoke)')
    s = sub.add_parser('strata')
    s.add_argument('--rr', required=True)
    s.add_argument('--col-a', default='rr:ice_only|reorder_r0.020')
    s.add_argument('--col-b', default='rr:ice_fio|reorder_r0.020')
    s.add_argument('--fiora', required=True, help='output dir of score')
    s.add_argument('--head', required=True)
    s.add_argument('--seeds', nargs='+', type=int, required=True)
    s.add_argument('--library', default='data/artifacts/library')
    s.add_argument('--lib', default='pluskal_ms2')
    s.add_argument('--test', default=None)
    s.add_argument('--cpus', type=int, default=4)
    s.add_argument('--budget', type=float, default=700.0)
    s.add_argument('--n-boot', type=int, default=1000)
    s.add_argument('--out', required=True)
    a = ap.parse_args()
    {'score': cmd_score, 'strata': cmd_strata}[a.cmd](a)


if __name__ == '__main__':
    main()
