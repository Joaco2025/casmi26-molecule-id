"""FIORA OS v1.0.0 (external resource, data/external/SOURCES.md) on the truth-vs-leader pairs of cut A
(scripts/judge_pairs.py rows; reports/lessons/fiora_pairs_2026-12-02.md).

  fiora_pairs.py predict --pairs runs/judge_pairs_s02_2251664b/pairs.parquet \
      --spectra v31=a/spectra.parquet,b/spectra.parquet v2h=... --fiora-src <extracted repo> --fiora-extra <pip target> \
      --out runs/$ID/fiora --workers 32
      -> out/scores.parquet (variant, seed, molecule_id, smiles, fio_ent, fio_cos, fio_n, fio_mode)
         out/predict.json   (coverage, timing per structure / prediction, swap control)
  fiora_pairs.py measure --pairs .../pairs.parquet --scores runs/$ID/fiora/scores.parquet --out reports/lessons/x.json

Scoring mirrors scripts/iceberg_score.py: for every query spectrum of the molecule whose adduct FIORA OS models
([M+H]+, [M-H]-, [M]+, [M]-) and that has a collision energy, FIORA predicts each candidate at each of the spectrum's
energies (eV, rounded; instrument HCD, the only one the model knows); the predictions of one spectrum are summed (each
normalised to its max), binned at 0.1 Da with peaks at or above precursor - 1 dropped, and compared with the observed
spectrum by spectral-entropy similarity (main metric) and sqrt-intensity cosine; scores are averaged over the
molecule's spectra. Nothing here knows which side is the truth except the measuring step.

Control: the observed spectra are swapped between pairs (a derangement); the truth should then win ~50 % of the
non-tied pairs. FIORA itself is imported only by `predict` (its source tree and the --target dir are appended after
site-packages, so the .venv's numpy/pandas/rdkit and the pydeps torch win)."""
import argparse
import json
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from iceberg_score import BIN, UPPER, binned, cosine_sqrt, entropy_similarity  # noqa: E402

FIORA_MODES = ('[M+H]+', '[M-H]-', '[M]+', '[M]-')
G = {}


def fiora_mode(adduct):
    """FIORA OS precursor type of a query adduct, None when the model does not cover it."""
    return adduct if adduct in FIORA_MODES else None


def query_conditions(spectra: pd.DataFrame):
    """[(row position, FIORA mode, sorted distinct rounded energies)] of the spectra FIORA can be compared with."""
    out = []
    for i, sp in enumerate(spectra.itertuples(index=False)):
        mode = fiora_mode(sp.adduct)
        ces = sp.collision_energy_ev if sp.collision_energy_ev is not None else []
        ces = sorted({round(float(c)) for c in ces if c is not None and np.isfinite(c) and c > 0})
        if mode and ces:
            out.append((i, mode, ces))
    return out


def distinct_conditions(cond):
    return sorted({(m, c) for _, m, ces in cond for c in ces})


def pair_mode(cond):
    modes = {'pos' if m.endswith('+') else 'neg' for _, m, _ in cond}
    return None if not modes else (modes.pop() if len(modes) == 1 else 'both')


def sparse(vals, idx):
    """(bin indices, values) of the non-zero entries; idx are m/z values when given as floats (binned here)."""
    vals, idx = np.asarray(vals, float), np.asarray(idx)
    if idx.dtype.kind == 'f':
        idx = (idx / BIN).astype(int)
    keep = vals > 0
    return idx[keep].astype(np.int32), vals[keep]


def dense(sp):
    v = np.zeros(int(UPPER / BIN))
    np.add.at(v, sp[0], sp[1])
    return v


def score_molecule(smiles, spectra: pd.DataFrame, cond, preds):
    """({smiles: {fio_ent, fio_cos, fio_n}}, vectors) from preds {(smiles, mode, ce): (mz, intensity)}; vectors hold
    the sparse observed spectra ('obs') and per smiles the sparse summed predictions ('pred'), aligned by spectrum,
    for the swap control."""
    acc = {s: [] for s in smiles}
    vec = {'obs': [], 'pred': {}}
    for i, mode, ces in cond:
        sp = spectra.iloc[i]
        prec = float(sp['precursor_mz'])
        obs = binned(sp['ms2_mzs'], sp['ms2_normalized_intensities'], prec)
        if obs.sum() <= 0:
            continue
        k = len(vec['obs'])
        vec['obs'].append(sparse(obs, np.arange(len(obs))))
        for s in smiles:
            parts = [preds[(s, mode, c)] for c in ces if (s, mode, c) in preds]
            if not parts:
                continue
            pred = sum(binned(m, w / max(np.max(w), 1e-12), prec) for m, w in parts)
            acc[s].append((entropy_similarity(pred, obs), cosine_sqrt(pred, obs)))
            vec['pred'].setdefault(s, [None] * k)
            vec['pred'][s] += [None] * (k - len(vec['pred'][s]))
            vec['pred'][s].append(sparse(pred, np.arange(len(pred))))
    for s in vec['pred']:
        vec['pred'][s] += [None] * (len(vec['obs']) - len(vec['pred'][s]))
    res = {s: {'fio_ent': float(np.mean([a[0] for a in v])) if v else np.nan,
               'fio_cos': float(np.mean([a[1] for a in v])) if v else np.nan, 'fio_n': len(v)} for s, v in acc.items()}
    return res, vec


def derangement(n: int, seed: int = 0):
    """A random permutation of range(n) without fixed points (n >= 2): a random cycle order shifted by one."""
    order = np.random.default_rng(seed).permutation(n)
    p = np.empty(n, int)
    p[order] = np.roll(order, -1)
    return p.tolist()


def swap_control(vecs, seed: int = 0) -> dict:
    """Truth-vs-leader preference when every pair's predictions are scored against another pair's observed spectra
    (spectrum j of the pair against spectrum j mod k of its partner). Only pairs with both sides predicted count."""
    ok = [v for v in vecs if v['obs'] and v['truth'] in v['pred'] and v['leader'] in v['pred']]
    if len(ok) < 2:
        return {'n': len(ok)}
    perm = derangement(len(ok), seed)
    wins = {'ent': [], 'cos': []}
    for i, v in enumerate(ok):
        other = ok[perm[i]]['obs']
        sc = {'t': [], 'l': []}
        for side, s in (('t', v['truth']), ('l', v['leader'])):
            for j, p in enumerate(v['pred'][s]):
                if p is None:
                    continue
                o = dense(other[j % len(other)])
                q = dense(p)
                sc[side].append((entropy_similarity(q, o), cosine_sqrt(q, o)))
        if not sc['t'] or not sc['l']:
            continue
        for k, name in ((0, 'ent'), (1, 'cos')):
            t, ld = np.mean([a[k] for a in sc['t']]), np.mean([a[k] for a in sc['l']])
            wins[name].append(np.sign(t - ld))
    out = {'n': len(wins['ent'])}
    for name, w in wins.items():
        w = np.asarray(w)
        out[f'share_{name}'] = float((w > 0).mean()) if len(w) else None
        out[f'ties_{name}'] = float((w == 0).mean()) if len(w) else None
        nt = w[w != 0]
        out[f'share_{name}_untied'] = float((nt > 0).mean()) if len(nt) else None
    return out


def zsum_share(df: pd.DataFrame, a: str, b: str) -> dict:
    """Share of pairs where z(a) + z(b) of the truth beats the leader's; each signal standardised over the truth and
    leader values of the pairs where both signals are finite on both sides."""
    m = np.isfinite(df[[f'{a}_t', f'{a}_l', f'{b}_t', f'{b}_l']].to_numpy(float)).all(1)
    d = df[m]
    if not len(d):
        return {'n': 0, 'share': None}
    tot_t, tot_l = np.zeros(len(d)), np.zeros(len(d))
    for c in (a, b):
        vals = np.concatenate([d[f'{c}_t'].to_numpy(float), d[f'{c}_l'].to_numpy(float)])
        mu, sd = vals.mean(), vals.std() or 1.0
        tot_t += (d[f'{c}_t'].to_numpy(float) - mu) / sd
        tot_l += (d[f'{c}_l'].to_numpy(float) - mu) / sd
    return {'n': int(len(d)), 'share': float((tot_t > tot_l).mean())}


def lib_strata(truth_in_lib, leader_in_lib):
    """Stratum label of each pair by whether the truth / the leader identity has spectra from a given library."""
    lab = {(False, False): 'none', (True, False): 'truth_only', (False, True): 'leader_only', (True, True): 'both'}
    return [lab[(bool(t), bool(ld))] for t, ld in zip(truth_in_lib, leader_in_lib)]


def cut_verdict(share_ice_covered, share_not_covered) -> str:
    """Pre-registered cut (entropy metric): >= 0.60 on the pairs ICEBERG also covers AND >= 0.55 on the others."""
    if share_ice_covered is None or share_not_covered is None:
        return 'NO PASA'
    return 'PASA' if share_ice_covered >= 0.60 - 1e-12 and share_not_covered >= 0.55 - 1e-12 else 'NO PASA'


# ---------------------------------------------------------------- FIORA side (only `predict` imports it)

def _load_fiora(src: str, extra: str):
    sys.path.extend([src, extra])
    import importlib.resources as resources
    import warnings
    warnings.filterwarnings('ignore')
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    from fiora.GNN.FioraModel import FioraModel
    from fiora.MS.SimulationFramework import SimulationFramework
    with resources.as_file(resources.files('fiora.resources.models').joinpath('fiora_OS_v1.0.0.pt')) as p:
        model = FioraModel.load_from_state_dict(str(p))
    model.eval()
    G.update(model=model.to('cpu'), sim=SimulationFramework(None, dev='cpu'), version=model.model_params.get('version'))


def fiora_predict(smiles: str, conds):
    """{(smiles, mode, ce): (mz, intensity)} for one structure at the given (mode, ce) conditions, through FIORA's own
    CLI pipeline (fiora.cli.predict.build_metabolites + SimulationFramework.simulate_all, min_prob 0.001)."""
    from fiora.cli.predict import build_metabolites
    df = pd.DataFrame([{'Name': f'{k}', 'SMILES': smiles, 'Precursor_type': m, 'CE': float(c), 'Instrument_type': 'HCD'}
                       for k, (m, c) in enumerate(conds)])
    df, _ = build_metabolites(df, G['model'].model_params)
    if not len(df):
        return {}
    df = df.reset_index(drop=True)
    df = G['sim'].simulate_all(df, G['model'], groundtruth=False, min_intensity=0.001)
    out = {}
    for r in df.itertuples(index=False):
        pk = r.sim_peaks
        if isinstance(pk, dict) and pk.get('mz'):
            out[(smiles, r.Precursor_type, int(round(r.CE)))] = (np.asarray(pk['mz'], float),
                                                                np.asarray(pk['intensity'], float))
    return out


def work(item):
    import torch
    torch.set_num_threads(1)
    key, truth, leader, spectra = item
    cond = query_conditions(spectra)
    conds = distinct_conditions(cond)
    preds, timing, errors = {}, [], []
    if conds:
        for s in dict.fromkeys([truth, leader]):
            t0 = time.time()
            try:
                preds.update(fiora_predict(s, conds))
            except Exception as e:   # noqa: BLE001  a structure FIORA cannot handle: no score for it
                errors.append(f'{s}: {type(e).__name__}: {str(e)[:160]}')
            timing.append((time.time() - t0, len(conds), sum(1 for k in preds if k[0] == s)))
    res, vec = score_molecule([truth, leader], spectra, cond, preds)
    vec.update(truth=truth, leader=leader)
    rows = [{'variant': key[0], 'seed': key[1], 'molecule_id': key[2], 'smiles': s, **r, 'fio_mode': pair_mode(cond)}
            for s, r in res.items()]
    return rows, vec, timing, errors, len(cond)


def load_spectra(specs) -> dict:
    """{(variant, seed, molecule_id): spectra rows} from variant=a.parquet[,b.parquet]; the first file holding a
    molecule wins."""
    cols = ['seed', 'molecule_id', 'adduct', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities',
            'precursor_mz']
    out = {}
    for spec in specs:
        v, paths = spec.split('=', 1)
        for p in paths.split(','):
            s = pd.read_parquet(p, columns=cols)
            s['molecule_id'] = s['molecule_id'].astype(str)
            for (seed, mid), g in s.groupby(['seed', 'molecule_id'], sort=False):
                out.setdefault((v, int(seed), mid), g.reset_index(drop=True))
    return out


def cmd_predict(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    pairs = pd.read_parquet(a.pairs)
    pairs['molecule_id'] = pairs['molecule_id'].astype(str)
    spectra = load_spectra(a.spectra)
    items, missing = [], 0
    for r in pairs.itertuples(index=False):
        k = (r.variant, int(r.seed), r.molecule_id)
        if k not in spectra:
            missing += 1
            continue
        items.append((k, r.truth_smiles, r.leader_smiles, spectra[k]))
    if a.limit:
        items = items[:a.limit]
    print(f'pairs {len(pairs)}, with spectra {len(items)}, without {missing}; workers {a.workers}', flush=True)
    _load_fiora(a.fiora_src, a.fiora_extra)
    print(f'FIORA model {G["version"]}', flush=True)
    t0, rows, vecs, timing, errors, n_cond = time.time(), [], [], [], [], []
    with get_context('fork').Pool(a.workers) as pool:
        for i, (r, v, tm, er, nc) in enumerate(pool.imap_unordered(work, items), 1):
            rows.extend(r); vecs.append(v); timing.extend(tm); errors.extend(er); n_cond.append(nc)
            if i % 50 == 0 or i == len(items):
                print(f'  {i}/{len(items)} wall {time.time() - t0:.0f}s errors {len(errors)}', flush=True)
    wall = time.time() - t0
    out.mkdir(parents=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / 'scores.parquet', index=False)
    tm = np.asarray(timing, float).reshape(-1, 3)
    rep = {'args': vars(a), 'fiora_version': G['version'], 'pairs': int(len(pairs)), 'pairs_with_spectra': len(items),
           'pairs_without_spectra': missing, 'pairs_with_fiora_spectrum': int(sum(1 for c in n_cond if c)),
           'rows': int(len(df)), 'rows_scored': int(df['fio_ent'].notna().sum()), 'errors': len(errors),
           'errors_head': errors[:10], 'wall_s': wall,
           'timing': {'structures': int(len(tm)), 'cpu_s_total': float(tm[:, 0].sum()) if len(tm) else None,
                      'sec_per_structure_median': float(np.median(tm[:, 0])) if len(tm) else None,
                      'sec_per_structure_mean': float(tm[:, 0].mean()) if len(tm) else None,
                      'sec_per_structure_p95': float(np.percentile(tm[:, 0], 95)) if len(tm) else None,
                      'conditions_per_structure_mean': float(tm[:, 1].mean()) if len(tm) else None,
                      'sec_per_prediction': float(tm[:, 0].sum() / max(tm[:, 2].sum(), 1)) if len(tm) else None},
           'swap_control': swap_control(vecs, seed=0)}
    (out / 'predict.json').write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != 'args'}, default=str), flush=True)


def _pairs_with_scores(pairs_path, scores_path) -> pd.DataFrame:
    pairs = pd.read_parquet(pairs_path)
    pairs['molecule_id'] = pairs['molecule_id'].astype(str)
    s = pd.read_parquet(scores_path)
    s['molecule_id'] = s['molecule_id'].astype(str)
    s['seed'] = s['seed'].astype(pairs['seed'].dtype)
    s = s.drop_duplicates(['variant', 'seed', 'molecule_id', 'smiles'])
    for side, col in (('t', 'truth_smiles'), ('l', 'leader_smiles')):
        r = s.rename(columns={'smiles': col, 'fio_ent': f'FIO_ENT_{side}', 'fio_cos': f'FIO_COS_{side}',
                              'fio_n': f'fio_n_{side}', 'fio_mode': f'fio_mode_{side}'})
        pairs = pairs.merge(r, on=['variant', 'seed', 'molecule_id', col], how='left', validate='many_to_one')
    pairs['ICE_t'], pairs['ICE_l'] = pairs['ice_t'], pairs['ice_l']
    pairs['mode'] = pairs['fio_mode_t'].fillna(pairs['fio_mode_l'])
    return pairs


def cmd_source(a):
    """Diagnostic stratum (not a variant): does the truth / the leader identity have spectra of `--lib` (pluskal_ms2,
    the Pluskal-lab Orbitrap library of train, presumably MSnLib = FIORA OS's training data) in the spectral library?"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from casmi.metric import identity
    from judge_pairs import prefer_table
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    pairs = _pairs_with_scores(a.pairs, a.scores)
    meta = pd.read_parquet(Path(a.library) / 'meta.parquet', columns=['ik', 'ingest_lib'])
    libs = meta.groupby('ik', sort=False)['ingest_lib'].agg(lambda x: set(x.astype(str)))
    in_lib = {}
    for side, col in (('t', 'truth_smiles'), ('l', 'leader_smiles')):
        ids = pairs[col].map(identity)
        in_lib[side] = [a.lib in libs.get(i, set()) for i in ids]
        pairs[f'libs_{side}'] = [sorted(libs.get(i, set())) for i in ids]
    pairs['cname'] = lib_strata(in_lib['t'], in_lib['l'])
    cols = ['FIO_ENT', 'FIO_COS', 'ICE']
    fio_ok = np.isfinite(pairs[['FIO_ENT_t', 'FIO_ENT_l']].to_numpy(float)).all(1)
    rep = {'args': vars(a), 'n_pairs': int(len(pairs)), 'strata_all': pairs['cname'].value_counts().to_dict(),
           'strata_fiora_scored': pairs.loc[fio_ok, 'cname'].value_counts().to_dict(),
           'truth_lib_counts': pd.Series([x for v in pairs['libs_t'] for x in v]).value_counts().to_dict(),
           'table': prefer_table(pairs, cols)}
    for name, d in rep['table'].items():
        for stratum, r in d.items():
            print(f'{name:12s} {stratum:7s} n={r["n"]:4d} ' + ' '.join(
                f'{c}={r[c]["share"]:.3f}[{r[c]["ci95"][0]:.3f},{r[c]["ci95"][1]:.3f}](n{r[c]["n_scored"]})'
                if r[c]['share'] is not None else f'{c}=-' for c in cols), flush=True)
    print(json.dumps({k: rep[k] for k in ('strata_all', 'strata_fiora_scored', 'truth_lib_counts')}), flush=True)
    out.write_text(json.dumps(rep, indent=1, default=str))


def cmd_measure(a):
    from judge_pairs import prefer_table
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    pairs = _pairs_with_scores(a.pairs, a.scores)
    cols = ['FIO_ENT', 'FIO_COS', 'ICE']
    fio_ok = np.isfinite(pairs[['FIO_ENT_t', 'FIO_ENT_l']].to_numpy(float)).all(1)
    rep = {'args': vars(a), 'n_pairs': int(len(pairs)), 'coverage': {
        'fiora_scored': int(fio_ok.sum()), 'fiora_share': float(fio_ok.mean()),
        'by_ice_cov': {str(k): {'n': int(len(g)), 'fiora_scored': int(fio_ok[g.index].sum())}
                       for k, g in pairs.groupby('ice_cov')},
        'by_mode': pairs.loc[fio_ok, 'mode'].value_counts().to_dict()},
        'table': prefer_table(pairs, cols)}
    rep['by_mode'] = {m: prefer_table(pairs[pairs['mode'] == m].reset_index(drop=True), cols)['pooled']
                      for m in sorted(pairs['mode'].dropna().unique())}
    both = pairs[fio_ok & pairs['ice_cov'].to_numpy(bool)]
    ice_right = (both['ice_t'] > both['ice_l']).to_numpy()
    fio_right = (both['FIO_ENT_t'] > both['FIO_ENT_l']).to_numpy()
    dif_i, dif_f = (both['ice_t'] - both['ice_l']).to_numpy(), (both['FIO_ENT_t'] - both['FIO_ENT_l']).to_numpy()
    rep['agreement_with_iceberg'] = {
        'n': int(len(both)), 'both_right': int((ice_right & fio_right).sum()),
        'ice_only': int((ice_right & ~fio_right).sum()), 'fio_only': int((~ice_right & fio_right).sum()),
        'both_wrong': int((~ice_right & ~fio_right).sum()),
        'phi': float(np.corrcoef(ice_right, fio_right)[0, 1]) if len(both) > 2 and ice_right.std() and fio_right.std() else None,
        'spearman_of_differences': float(pd.Series(dif_i).corr(pd.Series(dif_f), method='spearman')) if len(both) > 2 else None,
        'fio_share_where_ice_wrong': float(fio_right[~ice_right].mean()) if (~ice_right).any() else None}
    zp = pairs.rename(columns={'ice_t': 'ice_t', 'FIO_ENT_t': 'fio_t', 'FIO_ENT_l': 'fio_l'})
    rep['zsum_ice_fio_ent'] = zsum_share(zp, 'ice', 'fio')
    rep['zsum_ice_fio_ent']['ice_alone_same_pairs'] = float(ice_right.mean()) if len(both) else None
    pooled = rep['table']['pooled']
    rep['cut'] = {'ent_ice_covered': pooled['ice']['FIO_ENT']['share'],
                  'ent_not_ice_covered': pooled['no_ice']['FIO_ENT']['share'],
                  'verdict': cut_verdict(pooled['ice']['FIO_ENT']['share'], pooled['no_ice']['FIO_ENT']['share'])}
    for name, d in list(rep['table'].items()) + [(f'mode:{m}', d) for m, d in rep['by_mode'].items()]:
        for stratum, r in d.items():
            print(f'{name:10s} {stratum:7s} n={r["n"]:4d} ' + ' '.join(
                f'{c}={r[c]["share"]:.3f}[{r[c]["ci95"][0]:.3f},{r[c]["ci95"][1]:.3f}](n{r[c]["n_scored"]})'
                if r[c]['share'] is not None else f'{c}=-' for c in cols), flush=True)
    print(json.dumps({k: rep[k] for k in ('coverage', 'agreement_with_iceberg', 'zsum_ice_fio_ent', 'cut')}), flush=True)
    out.write_text(json.dumps(rep, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('predict')
    p.add_argument('--pairs', required=True)
    p.add_argument('--spectra', nargs='+', required=True, help='variant=a.parquet[,b.parquet]')
    p.add_argument('--fiora-src', required=True)
    p.add_argument('--fiora-extra', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, default=0, help='first N pairs (smoke / timing)')
    m = sub.add_parser('measure')
    m.add_argument('--pairs', required=True)
    m.add_argument('--scores', required=True)
    m.add_argument('--out', required=True)
    s = sub.add_parser('source')
    s.add_argument('--pairs', required=True)
    s.add_argument('--scores', required=True)
    s.add_argument('--library', default='data/artifacts/library')
    s.add_argument('--lib', default='pluskal_ms2')
    s.add_argument('--out', required=True)
    a = ap.parse_args()
    {'predict': cmd_predict, 'measure': cmd_measure, 'source': cmd_source}[a.cmd](a)


if __name__ == '__main__':
    main()
