"""Parity of the identity-twin merge in the real inference path (casmi.gen_rank.rank_molecule_gen -> score_order ->
casmi.twins.merge_molecule) with the merged training exports of the identity audit (scripts/identity_audit.py
exports --merged-dir, e.g. runs/2250992/merged/M2_v2h), molecule by molecule and feature by feature.

For each sampled harness molecule the inference path runs exactly as infer.py runs it for an ltr_gen model (selection
from select.json, generated candidates, fragment stage of the first-stage top-N, then the twin merge of --twins or of
the model's twins.json), and the frame the final ranker scores is captured, together with the frame that entered the
merge. Rows are matched to the export rows by (smiles, rule_rank). Per feature of the model:
  merged    inference frame after the merge  vs  merged export (what the new model is trained on)
  unmerged  inference frame before the merge vs  original export (pre-existing path differences, not the merge)
A molecule is "same_rows" when both sides have exactly the same rows; generation runs with a time budget, so a
molecule whose generation stopped at a different point has other generated rows (reported, compared on the common
rows only, and counted apart).

  check_twins_parity.py --model data/artifacts/<model> [--twins M2] \
      --family v2h=runs/2248731/topn,runs/2250992/merged/M2_v2h,data/artifacts/holdout_v2h_s{0..4},ENC/s{0..4}.parquet \
      --n-changed 150 --n-random 50 --out reports/lessons/twins_parity_<job>.json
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

from casmi import gen_rank, twins  # noqa: E402
from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.ranker import RankWeights  # noqa: E402
from casmi.validation import Holdout, load_enc_pred, seed_of  # noqa: E402

G = {}
KEY = ['smiles', 'rule_rank']
CAPTURE = {}


def parse_family(spec: str) -> dict:
    """'name=orig_dir,merged_dir,holdout1,...,enc1.parquet,...' -> dict (holdouts: dirs; enc: *.parquet)."""
    name, _, rest = spec.partition('=')
    parts = [p for p in rest.split(',') if p]
    if len(parts) < 3:
        raise ValueError(f'family {spec!r}: need orig,merged,holdout...')
    return {'name': name, 'orig': parts[0], 'merged': parts[1],
            'holdouts': [p for p in parts[2:] if not p.endswith('.parquet')],
            'enc': [p for p in parts[2:] if p.endswith('.parquet')]}


def compare(got: pd.DataFrame, ref: pd.DataFrame, features, rtol=1e-5, atol=1e-6) -> dict:
    """Rows matched on KEY; per feature the number of matched rows whose values differ (NaN == NaN)."""
    features = [f for f in features if f not in KEY]   # rule_rank is both a key and a model feature
    g = got[KEY + features].drop_duplicates(KEY)
    r = ref[KEY + features].drop_duplicates(KEY)
    m = g.merge(r, on=KEY, how='inner', suffixes=('_g', '_r'))
    diff = {}
    for f in features:
        a, b = m[f'{f}_g'].to_numpy(float), m[f'{f}_r'].to_numpy(float)
        n = int((~np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)).sum())
        if n:
            diff[f] = n
    return {'n_got': int(len(g)), 'n_ref': int(len(r)), 'n_matched': int(len(m)), 'diff': diff}


def _capture_predict(model):
    orig = model.predict

    def predict(frame):
        CAPTURE['scored'] = frame.copy()
        return orig(frame)
    model.predict = predict


def _capture_merge():
    orig = twins.merge_molecule

    def merge_molecule(df, cfg):
        CAPTURE['pre'] = df.copy()
        return orig(df, cfg)
    twins.merge_molecule = merge_molecule


def process(task):
    fam, seed, mid = task
    h = G['holdouts'][(fam, seed)]
    g = G['groups'][(fam, seed, mid)]
    CAPTURE.clear()
    t0 = time.time()
    gen_rank.rank_molecule_gen(g, G['lib'], G['idx'], G['model'], G['enc'][fam].get((seed, mid)), tau=G['tau'],
                               weights=G['w'], analogs=G['analogs'], exclude_rows=h.exclude_rows.get(mid),
                               exclude_ik14=h.exclude_ik14.get(mid), exclude_ident=h.exclude_ident.get(mid),
                               exclude_lib_ik=h.exclude_lib_ik.get(mid), time_budget=G['budget'], top_n=G['top_n'])
    sec = time.time() - t0
    if 'scored' not in CAPTURE or 'pre' not in CAPTURE:
        return {'family': fam, 'seed': seed, 'molecule_id': mid, 'error': 'no captured frame (fallback path?)'}
    feats = G['features']
    ref_m = G['ref_merged'][fam].get((seed, mid))
    ref_o = G['ref_orig'][fam].get((seed, mid))
    rec = {'family': fam, 'seed': seed, 'molecule_id': mid, 'seconds': sec, 'n_rows': int(len(CAPTURE['scored']))}
    cm = compare(CAPTURE['scored'], ref_m, feats)
    co = compare(CAPTURE['pre'], ref_o, feats)
    rec.update(merged=cm, unmerged=co,
               same_rows=cm['n_got'] == cm['n_ref'] == cm['n_matched'],
               n_changed_inference=int(sum((~np.isclose(CAPTURE['scored'][c].to_numpy(float),
                                                         CAPTURE['pre'][c].to_numpy(float), equal_nan=True)).sum()
                                           for c in twins.INFO_COLS if c in CAPTURE['scored'])))
    return rec


def _safe(task):
    try:
        return process(task)
    except Exception as exc:   # noqa: BLE001
        import traceback
        return {'family': task[0], 'seed': task[1], 'molecule_id': task[2],
                'error': f'{exc!r} {traceback.format_exc()[-800:]}'}


def sample(orig_dir, merged_dir, n_changed, n_random, rng) -> list:
    """(seed, molecule_id) of molecules whose export rows the merge changed (up to n_changed) + n_random others."""
    cols = ['seed', 'molecule_id'] + twins.INFO_COLS
    o = pd.read_parquet(Path(orig_dir) / 'cands.parquet', columns=cols)
    m = pd.read_parquet(Path(merged_dir) / 'cands.parquet', columns=cols)
    if len(o) != len(m) or not (o['molecule_id'].to_numpy() == m['molecule_id'].to_numpy()).all():
        raise SystemExit(f'{orig_dir} and {merged_dir} are not row-aligned')
    ch = np.zeros(len(o), bool)
    for c in twins.INFO_COLS:
        ch |= ~np.isclose(o[c].to_numpy(float), m[c].to_numpy(float), equal_nan=True)
    per = o.assign(ch=ch).groupby(['seed', 'molecule_id'], sort=False)['ch'].any()
    changed = [k for k, v in per.items() if v]
    other = [k for k, v in per.items() if not v]
    pick = lambda xs, n: [xs[i] for i in sorted(rng.choice(len(xs), min(n, len(xs)), replace=False))]  # noqa: E731
    return pick(changed, n_changed) + pick(other, n_random)


def load_ref(d, keys, cols) -> dict:
    df = pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id'] + cols)
    want = set(keys)
    df = df[[k in want for k in zip(df['seed'], df['molecule_id'])]]
    return {(int(s), m): x.reset_index(drop=True) for (s, m), x in df.groupby(['seed', 'molecule_id'], sort=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='ltr_gen model dir (select.json, frag.json, topn_ranker/)')
    ap.add_argument('--twins', default='', help='force this merge mode (else the model twins.json)')
    ap.add_argument('--family', nargs='+', required=True)
    ap.add_argument('--n-changed', type=int, default=150)
    ap.add_argument('--n-random', type=int, default=50)
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--time-budget', type=float, default=5.0)
    ap.add_argument('--top-n', type=int, default=200)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    model = gen_rank.load_gen_model(a.model)
    if a.twins:
        model.twins = {'merge': a.twins}
    if not model.twins:
        raise SystemExit('the model has no twins.json and --twins is not given')
    sel = json.loads((Path(a.model) / 'select.json').read_text())['select'].split(',')
    gen_rank.SELECT = (int(sel[0]), int(sel[1]), bool(int(sel[2])))
    _capture_predict(model)
    _capture_merge()
    rng = np.random.default_rng(a.seed)
    fams = [parse_family(s) for s in a.family]
    feats = list(model.features)
    holdouts, groups, enc, ref_m, ref_o, tasks = {}, {}, {}, {}, {}, []
    for f in fams:
        keys = sample(f['orig'], f['merged'], a.n_changed, a.n_random, rng)
        tasks += [(f['name'], int(s), m) for s, m in keys]
        ref_m[f['name']] = load_ref(f['merged'], keys, KEY[1:] + [c for c in feats if c != 'rule_rank'] + ['smiles'])
        ref_o[f['name']] = load_ref(f['orig'], keys, KEY[1:] + [c for c in feats if c != 'rule_rank'] + ['smiles'])
        enc[f['name']] = load_enc_pred(f['enc'])
        for p in f['holdouts']:
            h = Holdout.load(p)
            s = seed_of(p)
            holdouts[(f['name'], s)] = h
            for m, gq in h.queries.groupby('molecule_id', sort=False):
                groups[(f['name'], s, m)] = gq
        print(f"{f['name']}: {len(keys)} molecules", flush=True)
    G.update(model=model, features=feats, holdouts=holdouts, groups=groups, enc=enc, ref_merged=ref_m, ref_orig=ref_o,
             lib=SpectralLibrary.load(a.library, mmap=True), idx=CandidateIndex(a.candidates),
             analogs=AnalogIndex.load(a.analogs, mmap=True), w=RankWeights.parse(a.weights), tau=a.tau,
             budget=a.time_budget, top_n=a.top_n)
    t0 = time.time()
    with mp.get_context('fork').Pool(a.workers) as pool:
        recs = list(pool.imap_unordered(_safe, tasks, chunksize=1))
    err = [r for r in recs if 'error' in r]
    ok = [r for r in recs if 'error' not in r]
    same = [r for r in ok if r['same_rows']]

    def tally(rs, side):
        tot = {}
        for r in rs:
            for f, n in r[side]['diff'].items():
                tot[f] = tot.get(f, 0) + n
        return {'molecules_with_diff': sum(bool(r[side]['diff']) for r in rs), 'rows_diff_by_feature': tot,
                'rows_matched': sum(r[side]['n_matched'] for r in rs)}

    res = {'model': a.model, 'twins': model.twins, 'families': fams, 'n': len(recs), 'errors': len(err),
           'same_rows': len(same), 'other_rows': len(ok) - len(same),
           'merged_same_rows': tally(same, 'merged'), 'unmerged_same_rows': tally(same, 'unmerged'),
           'merged_other_rows': tally([r for r in ok if not r['same_rows']], 'merged'),
           'unmerged_other_rows': tally([r for r in ok if not r['same_rows']], 'unmerged'),
           'molecules_changed_by_merge': sum(r['n_changed_inference'] > 0 for r in ok),
           'seconds_per_molecule_mean': float(np.mean([r['seconds'] for r in ok])) if ok else None,
           'examples_merged_diff': [{k: r[k] for k in ('family', 'seed', 'molecule_id', 'same_rows', 'merged',
                                                       'unmerged')} for r in ok if r['merged']['diff']][:10],
           'error_examples': [r['error'] for r in err[:3]], 'wall_seconds': time.time() - t0}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    pd.DataFrame([{k: v for k, v in r.items() if k not in ('merged', 'unmerged')} |
                  {'merged_ndiff': sum(r['merged']['diff'].values()) if 'merged' in r else None,
                   'unmerged_ndiff': sum(r['unmerged']['diff'].values()) if 'unmerged' in r else None}
                  for r in recs]).to_csv(Path(a.out).with_suffix('.csv'), index=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ('examples_merged_diff', 'families')}, indent=1,
                     default=str), flush=True)
    bad = res['errors'] or res['merged_same_rows']['molecules_with_diff']
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
