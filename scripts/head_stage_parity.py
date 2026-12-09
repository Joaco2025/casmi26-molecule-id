"""Parity of the head stage (casmi.head_stage) in the real inference path with the out-of-fold experiment's code.

For sampled harness molecules the real ranking runs exactly as infer.py runs it for the production ltr_gen model
(gen_rank.rank_molecule_gen with DUMP_DIR / DUMP_FEATURES set as infer.py sets them for the head model). Then:
  inference path  dump records -> iceberg_stage.apply_stage (top 50, lam 0.5, rank 1 locked) -> head_stage.apply_stage
  offline path    the same ranker scores, but identities, formula and production features from the training exports
                  (runs/2248346/topn, runs/2248731/topn), head features with scripts/head_rerank.py (head_features,
                  pair_diffs, Tanimoto of its build), the fused list with iceberg_stage.fused_order + export
                  identities, the leader rule with head_rerank.order_key / new_ranks
Both use the same ICEBERG scores (existing score files of the harness rows; a row without a score is NaN in both).
Reported: head rows matched, feature values that differ (per feature), final lists / leaders that differ, and the
molecules whose rows differ from the export (time-budgeted generation), counted apart.

  head_stage_parity.py --model data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone --head data/artifacts/head_v1_iceonly \
      --family v31=runs/2248346/topn,<ice parquet>[,...],holdout dirs...,enc parquets... --n 200 --out X.json"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import head_rerank as hr  # noqa: E402
from casmi import gen_rank  # noqa: E402
from casmi import head_stage as hs  # noqa: E402
from casmi import iceberg_stage as st  # noqa: E402

G = {}
ICE_CFG = {'top': 50, 'lam': 0.5, 'lock_first': True}


def parse_family(spec: str) -> dict:
    """'name=export_dir,ice1.parquet,...,holdout_dir,...,enc_dir/sN.parquet,...' (ice files contain 'iceberg')."""
    name, _, rest = spec.partition('=')
    parts = [p for p in rest.split(',') if p]
    return {'name': name, 'export': parts[0],
            'ice': [p for p in parts[1:] if p.endswith('.parquet') and 'iceberg' in p],
            'enc': [p for p in parts[1:] if p.endswith('.parquet') and 'iceberg' not in p],
            'holdouts': [p for p in parts[1:] if not p.endswith('.parquet')]}


def key_of(fam, seed, mid) -> str:
    return f'{fam}|{int(seed)}|{mid}'


def process(task):
    fam, seed, mid = task
    h = G['holdouts'][(fam, seed)]
    g = G['groups'][(fam, seed, mid)].assign(molecule_id=key_of(fam, seed, mid))
    t0 = time.time()
    out = gen_rank.rank_molecule_gen(g, G['lib'], G['idx'], G['model'], G['enc'][fam].get((seed, mid)), tau=G['tau'],
                                     weights=G['w'], analogs=G['analogs'], exclude_rows=h.exclude_rows.get(mid),
                                     exclude_ik14=h.exclude_ik14.get(mid), exclude_ident=h.exclude_ident.get(mid),
                                     exclude_lib_ik=h.exclude_lib_ik.get(mid), time_budget=G['budget'], top_n=G['top_n'])
    return key_of(fam, seed, mid), out, time.time() - t0


def idents_of(rec, exp) -> dict:
    if G.get('offline_features') == 'dump':
        from casmi.metric import identity
        return {s: identity(s) for s in rec['smiles'][:hr.SHORTLIST]}
    return exp['ident'].to_dict()


def offline_head(rec, exp, ice, K):
    """The experiment's head of one record: export identities / formula / features joined by smiles (dump mode:
    identities from casmi.metric.identity and the dumped features, i.e. exactly the inference inputs)."""
    ident = idents_of(rec, exp)
    seen, rows = set(), []
    for i, s in enumerate(rec['smiles'][:hr.SHORTLIST]):
        k = ident.get(s)
        if not isinstance(k, str) or k in seen:
            continue
        seen.add(k)
        rows.append({'pos': len(rows), 'smiles': s, 'ident': k, 'cv': float(rec['score'][i])})
        if len(rows) == K:
            break
    h = pd.DataFrame(rows)
    if not len(h):
        return h
    if G.get('offline_features') == 'dump':   # same inputs as the inference path: isolates the head-stage code
        idx = {s: i for i, s in reversed(list(enumerate(rec['smiles'])))}
        at = [idx[s] for s in h['smiles']]
        for c, v in rec['feat'].items():
            h[c] = [np.nan if v[i] is None else v[i] for i in at]
        h['formula'] = [rec['formula'][i] for i in at] if rec.get('formula') else None
        h['ice'] = [ice.get(s, np.nan) for s in h['smiles']]
        return h
    feats = exp.reindex(h['smiles']).reset_index(drop=True)
    h = pd.concat([h, feats.drop(columns=['ident'])], axis=1)
    h['ice'] = [ice.get(s, np.nan) for s in h['smiles']]
    return h


def offline_tani(f):
    """Tanimoto exactly as head_rerank build (bit strings of head_rerank._fp)."""
    from rdkit import DataStructs
    bits = {s: hr._fp(s) for s in f['smiles'].unique()}
    fps = {s: (DataStructs.CreateFromBitString(b) if b else None) for s, b in bits.items()}
    ref = f.groupby('m')['smiles'].transform('first').where(
        f['pos'] > 0, f['smiles'].where(f['pos'] == 1).groupby(f['m']).transform('first'))
    return [DataStructs.TanimotoSimilarity(fps[a], fps[b]) if isinstance(b, str) and fps.get(a) is not None
            and fps.get(b) is not None else np.nan for a, b in zip(f['smiles'], ref)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--head', required=True, help='head-stage dir (head.json, model.txt, features.json)')
    ap.add_argument('--family', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[3, 4])
    ap.add_argument('--n', type=int, default=200, help='molecules per family')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--time-budget', type=float, default=5.0)
    ap.add_argument('--top-n', type=int, default=200)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--offline-features', choices=['export', 'dump'], default='export',
                    help='production features of the offline path: the training exports (pipeline parity) or the '
                    'dump itself (head-stage code parity on identical inputs)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    G['offline_features'] = a.offline_features
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    from casmi.analogs import AnalogIndex
    from casmi.candidates import CandidateIndex
    from casmi.library import SpectralLibrary
    from casmi.metric import identity
    from casmi.ranker import RankWeights
    from casmi.validation import Holdout, load_enc_pred, seed_of
    from iceberg_oof_cands import merge_scores
    cfg = hs.read_config(a.head)
    if cfg is None:
        raise SystemExit(f'no usable head.json in {a.head}')
    model = gen_rank.load_gen_model(a.model)
    sel = json.loads((Path(a.model) / 'select.json').read_text())['select'].split(',')
    gen_rank.SELECT = (int(sel[0]), int(sel[1]), bool(int(sel[2])))
    dump_dir = Path(tempfile.mkdtemp(prefix='head_parity_', dir=os.environ.get('TMPDIR')))
    gen_rank.DUMP_DIR, gen_rank.DUMP_FEATURES = str(dump_dir), hs.dump_columns(cfg)   # as infer.py sets them
    rng = np.random.default_rng(a.seed)
    fams = [parse_family(s) for s in a.family]
    holdouts, groups, enc, tasks, exports, ice = {}, {}, {}, [], {}, {}
    prod = list(model.features)
    for f in fams:
        enc[f['name']] = load_enc_pred(f['enc'])
        keys = []
        for p in f['holdouts']:
            s = seed_of(p)
            if s not in a.seeds:
                continue
            h = Holdout.load(p)
            holdouts[(f['name'], s)] = h
            for m, gq in h.queries.groupby('molecule_id', sort=False):
                groups[(f['name'], s, m)] = gq
                keys.append((s, m))
        pick = sorted(rng.choice(len(keys), min(a.n, len(keys)), replace=False))
        chosen = [keys[i] for i in pick]
        tasks += [(f['name'], int(s), m) for s, m in chosen]
        want = {(int(s), m) for s, m in chosen}
        c = pd.read_parquet(Path(f['export']) / 'cands.parquet', columns=['seed', 'molecule_id', 'smiles', 'ident', 'formula'] + prod)
        c = c[[(int(s), m) in want for s, m in zip(c['seed'], c['molecule_id'])]]
        for (s, m), x in c.groupby(['seed', 'molecule_id'], sort=False):
            exports[key_of(f['name'], s, m)] = x.drop_duplicates('smiles').set_index('smiles')
        sc = merge_scores([pd.read_parquet(p, columns=['seed', 'molecule_id', 'smiles', 'ice_ent']) for p in f['ice']])
        sc = sc[[(int(s), m) in want for s, m in zip(sc['seed'], sc['molecule_id'])]]
        sc['molecule_id'] = [key_of(f['name'], s, m) for s, m in zip(sc['seed'], sc['molecule_id'])]
        ice[f['name']] = sc
        print(f"{f['name']}: {len(chosen)} molecules", flush=True)
    G.update(model=model, holdouts=holdouts, groups=groups, enc=enc, lib=SpectralLibrary.load(a.library, mmap=True),
             idx=CandidateIndex(a.candidates), analogs=AnalogIndex.load(a.analogs, mmap=True),
             w=RankWeights.parse(a.weights), tau=a.tau, budget=a.time_budget, top_n=a.top_n)
    t0 = time.time()
    with mp.get_context('fork').Pool(a.workers) as pool:
        res = list(pool.imap_unordered(process, tasks, chunksize=1))
    wall = time.time() - t0
    sub = pd.DataFrame({'molecule_id': [k for k, _, _ in res], 'smiles': [';'.join(o) for _, o, _ in res]})
    recs = st.read_dumps(dump_dir)
    scores = pd.concat(list(ice.values()), ignore_index=True)
    # ---- inference path
    fused, ice_stats = st.apply_stage(sub, recs, scores, ICE_CFG)
    booster = hs.load_model(cfg)
    t1 = time.time()
    final, head_stats = hs.apply_stage(fused, recs, scores, cfg, booster)
    head_seconds = time.time() - t1
    icemap = {m: dict(zip(g['smiles'], g['ice_ent'].astype(float))) for m, g in scores.groupby('molecule_id')}
    K, feats = int(cfg['K']), cfg['feature_list']
    inf_heads, off_heads, mids = [], [], []
    for r in recs:
        mid = r['molecule_id']
        if mid not in exports:
            continue
        hi = hs.head_rows(r, icemap.get(mid, {}), K, m=len(mids))
        ho = offline_head(r, exports[mid], icemap.get(mid, {}), K)
        ho['m'] = len(mids)
        inf_heads.append(hi)
        off_heads.append(ho)
        mids.append(mid)
    fi = hs.build_features(pd.concat(inf_heads, ignore_index=True), K)
    fo = pd.concat(off_heads, ignore_index=True).sort_values(['m', 'pos'], kind='stable').reset_index(drop=True)
    fo['tani_ref'] = offline_tani(fo)
    fo = hr.pair_diffs(hr.head_features(fo, K), hr.PAIR_COLS)
    # ---- compare head rows and feature values
    j = fi.merge(fo, on=['m', 'pos'], how='outer', suffixes=('_i', '_o'), indicator=True)
    same_row = (j['_merge'] == 'both') & (j['smiles_i'] == j['smiles_o'])
    mol_same = pd.Series(same_row).groupby(j['m']).all()
    diff = {}
    any_bad = np.zeros(len(j), bool)
    for c in feats:
        x, y = j[f'{c}_i'].to_numpy(float), j[f'{c}_o'].to_numpy(float)
        bad = same_row.to_numpy() & ~np.isclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True)
        any_bad |= bad
        if bad.any():
            diff[c] = {'rows': int(bad.sum()), 'molecules': int(pd.Series(bad).groupby(j['m']).any().sum())}
    clean_mols = set(mol_same[mol_same].index) - set(j.loc[any_bad, 'm'])
    # ---- offline final lists
    s_off = booster.predict(fo[feats].to_numpy(float))
    gid, pos = fo['m'].to_numpy(), fo['pos'].to_numpy()
    pick, conf = hr.pick_and_conf(gid, pos, s_off, len(mids))
    change = conf > float(cfg['threshold'])
    rank = hr.new_ranks(gid, pos, hr.order_key('thr', gid, pos, s_off, pick=pick, change=change))
    rec_of = {r['molecule_id']: r for r in recs}
    fin_of = dict(zip(final['molecule_id'], final['smiles']))
    n_same_list = n_same_lead = n_cmp = n_clean_cmp = n_clean_same = 0
    lead_changes_off = int(change.sum())
    examples = []
    for m, mid in enumerate(mids):
        exp = exports[mid]
        r = rec_of[mid]
        ident = idents_of(r, exp)
        fo_m = fo[fo['m'] == m]
        head_ids = fo_m.sort_values('pos')['ident'].tolist()
        order = np.argsort(rank[fo_m.index.to_numpy()])
        new_head = [head_ids[i] for i in order]
        fl = st.fused_order({'smiles': r['smiles'], 'score': np.asarray(r['score'], float)}, icemap.get(mid, {}), 50, 0.5, True)
        seen, fused_ids = set(), []
        for s in fl[:hr.SHORTLIST]:
            k = ident.get(s)
            if isinstance(k, str) and k not in seen:
                seen.add(k)
                fused_ids.append(k)
        off = (new_head + [k for k in fused_ids if k not in set(new_head)])[:25] if cfg['rule'] == 'reorder' else None
        if off is None:   # lead rule
            off = ([new_head[0]] + [k for k in fused_ids if k != new_head[0]])[:25] if change[m] else fused_ids[:25]
        got = [identity(s) for s in fin_of[mid].split(';')]
        n_cmp += 1
        n_clean_cmp += int(m in clean_mols)
        n_clean_same += int(m in clean_mols and got == off)
        n_same_list += int(got == off)
        n_same_lead += int(got[:1] == off[:1])
        if got != off and len(examples) < 10:
            examples.append({'molecule_id': mid, 'same_rows': bool(mol_same.get(m, False)), 'got': got[:5], 'off': off[:5]})
    same_mols = [m for m in range(len(mids)) if mol_same.get(m, False)]
    rep = {'model': a.model, 'head': a.head, 'cfg': {k: v for k, v in cfg.items() if k != 'feature_list'},
           'molecules': len(res), 'records': len(recs), 'compared': len(mids),
           'molecules_same_head_rows': len(same_mols), 'head_rows_inference': int(len(fi)), 'head_rows_offline': int(len(fo)),
           'feature_diffs_on_same_rows': diff, 'lists_identical': n_same_list, 'leaders_identical': n_same_lead,
           'lists_compared': n_cmp, 'molecules_all_inputs_equal': n_clean_cmp,
           'lists_identical_when_inputs_equal': n_clean_same, 'offline_features': a.offline_features,
           'iceberg_stats': ice_stats, 'head_stats': head_stats,
           'leader_changes_offline': lead_changes_off, 'examples_list_diff': examples,
           'ranker_seconds_per_molecule': float(np.mean([t for _, _, t in res])), 'wall_seconds': wall,
           'head_stage_seconds': head_seconds}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != 'examples_list_diff'}, indent=1, default=str), flush=True)


if __name__ == '__main__':
    main()
