"""Scale of the ranker scores the head stage sees: out-of-fold fold model vs the final production model.

The head model (casmi.head_stage) was trained on out-of-fold ranker scores (runs/2250563: fold models on 4/5 of the
harness) and at inference sees the FINAL ranker (all of it). Its score-derived features (gap_lead, gap_next, d_cv,
cv_soft, cv) are not scale-free. This trains the fold-0 model exactly as scripts/ltr_union_cv.py did for that
OOF (same exports, features, folds, LTR_PARAMS, 500 rounds) and scores the SAME rows with both models:
  visible   dumped rows of a real inference run with the head-stage dump (all production features, 60 per molecule):
            both models are out of sample there, so any difference is scale, not domain
  harness   fold-0 test rows of the exports: fold model out of fold (= the OOF the head model saw), final model in
            sample (reported only to show the in-sample inflation, which the test never sees)
For each side the head (first 10 identities by that model's own order) and its score features are summarised.

  ranker_fold_scale.py --topn v2h=runs/2248731/topn v31=runs/2248346/topn --dumps runs/<job>/iceberg_dump_* --out X.json"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from casmi import head_stage as hs  # noqa: E402

QS = [0.05, 0.25, 0.5, 0.75, 0.95]
COLS = ['cv', 'gap_lead', 'gap_next', 'd_cv', 'cv_soft', 'cv_z']


def summary(heads: pd.DataFrame) -> dict:
    f = hs.head_features(heads, 10)
    f = hs.pair_diffs(f, ['cv'])
    out = {}
    for c in COLS:
        v = f[c].to_numpy(float)
        v = v[np.isfinite(v)]
        out[c] = {str(q): float(np.quantile(v, q)) for q in QS} | {'mean': float(v.mean()), 'sd': float(v.std())}
    lead = f[f['pos'] == 0]['gap_next'].to_numpy(float)
    out['margin_leader_rank2'] = {str(q): float(np.nanquantile(lead, q)) for q in QS}
    out['n_heads'] = int(f['m'].nunique())
    return out


def heads_by(scores, groups, smiles, idents) -> pd.DataFrame:
    """First 10 identities of every group by descending score (stable), as head_rows / identity_list cut them."""
    d = pd.DataFrame({'g': groups, 's': scores, 'smiles': smiles, 'ident': idents})
    d = d.sort_values(['g', 's'], ascending=[True, False], kind='stable')
    d = d[d.groupby('g', sort=False).cumcount() < 60]
    d = d[d['ident'].notna()].drop_duplicates(['g', 'ident'], keep='first')
    d['pos'] = d.groupby('g', sort=False).cumcount()
    d = d[d['pos'] < 10]
    d['m'] = pd.factorize(d['g'])[0]
    return d.rename(columns={'s': 'cv'})[['m', 'pos', 'cv', 'smiles']].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topn', nargs='+', required=True)
    ap.add_argument('--model-features', default=str(ROOT / 'data/artifacts/ltr_gen_sel_v1_pop_top100/features.json'))
    ap.add_argument('--final', default=str(ROOT / 'data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone/model.txt'))
    ap.add_argument('--dumps', nargs='+', required=True, help='dump dirs of a head-stage inference run')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=500)
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    ap.add_argument('--oof', default='', help='runs/2250563/oof.parquet: check the fold model reproduces it')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    import lightgbm as lgb
    from casmi.iceberg_stage import read_dumps
    from casmi.ltr import LTR_PARAMS, group_kfold, train_lambdarank
    from casmi.metric import identity
    from ltr_union_cv import load
    df = load(a.topn)
    feats = [f for f in json.loads(Path(a.model_features).read_text())['features'] if f in df.columns]
    truth_key = df['truth'].fillna('?').to_numpy()
    fold = group_kfold(truth_key, 5, 0)
    tr = fold != a.fold
    fm = train_lambdarank(df[tr], feats, params=dict(LTR_PARAMS), seed=0, num_threads=a.threads, es_key=truth_key[tr],
                          num_rounds=a.rounds)
    final = lgb.Booster(model_file=a.final)
    assert final.feature_name() == feats, 'final model features differ'
    te = ~tr
    x = df.loc[te, feats].to_numpy(float)
    s_fold, s_final = fm.predict(x, num_threads=a.threads), final.predict(x, num_threads=a.threads)
    g = (df.loc[te, 'variant'].astype(str) + ':' + df.loc[te, 'seed'].astype(str) + ':' + df.loc[te, 'molecule_id'].astype(str)).to_numpy()
    sm, idn = df.loc[te, 'smiles'].to_numpy(), df.loc[te, 'ident'].to_numpy()
    rep = {'args': vars(a), 'features': len(feats), 'harness_fold_rows': int(te.sum())}
    if a.oof:
        o = pd.read_parquet(a.oof, columns=['variant', 'seed', 'molecule_id', 'smiles', 'cv'])
        k = df.loc[te, ['variant', 'seed', 'molecule_id', 'smiles']].assign(mine=s_fold)
        j = k.merge(o.drop_duplicates(['variant', 'seed', 'molecule_id', 'smiles']), how='inner',
                    on=['variant', 'seed', 'molecule_id', 'smiles'])
        rep['oof_reproduced'] = {'rows': int(len(j)), 'max_abs_diff': float(np.abs(j['mine'] - j['cv']).max()),
                                 'corr': float(np.corrcoef(j['mine'], j['cv'])[0, 1])}
    rep['harness_fold_model_oof'] = summary(heads_by(s_fold, g, sm, idn))
    rep['harness_final_model_in_sample'] = summary(heads_by(s_final, g, sm, idn))
    recs = [r for d in a.dumps for r in read_dumps(d) if r.get('feat')]
    rows = []
    for i, r in enumerate(recs):
        n = len(r['smiles'])
        d = pd.DataFrame({c: np.array([np.nan if v is None else v for v in r['feat'][c]], float) for c in feats})
        d['g'], d['smiles'] = i, r['smiles']
        d['score_dump'] = r['score']
        rows.append(d.iloc[:n])
    v = pd.concat(rows, ignore_index=True)
    xv = v[feats].to_numpy(float)
    v['s_final'], v['s_fold'] = final.predict(xv, num_threads=a.threads), fm.predict(xv, num_threads=a.threads)
    v['ident'] = [identity(s) for s in v['smiles']]
    rep['visible_dump_score_reproduced'] = float(np.abs(v['s_final'] - v['score_dump']).max())
    rep['visible_molecules'] = len(recs)
    rep['visible_final_model'] = summary(heads_by(v['s_final'].to_numpy(), v['g'].to_numpy(), v['smiles'].to_numpy(),
                                                  v['ident'].to_numpy()))
    rep['visible_fold_model'] = summary(heads_by(v['s_fold'].to_numpy(), v['g'].to_numpy(), v['smiles'].to_numpy(),
                                                 v['ident'].to_numpy()))
    rep['visible_score_sd_ratio_final_over_fold'] = float(
        v.groupby('g')['s_final'].std().mean() / v.groupby('g')['s_fold'].std().mean())
    rep['visible_corr_final_fold'] = float(np.corrcoef(v['s_final'], v['s_fold'])[0, 1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in rep if k != 'args'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
