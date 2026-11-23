"""Competitive intel: dump top write-ups and techniques of competitions analogous to CASMI26 from the local
kaggle-top-solutions library (read-only). Usage: python -I jobs/intel_topsol.py <data_dir> <out.md>"""
import sys

import pandas as pd

D, OUT = sys.argv[1].rstrip('/') + '/', sys.argv[2]
SLUGS = ['bms-molecular-translation', 'leash-BELKA', 'learning-equality-curriculum-recommendations',
         'eedi-mining-misconceptions-in-mathematics', 'otto-recommender-system',
         'h-and-m-personalized-fashion-recommendations', 'shopee-product-matching', 'landmark-retrieval-2021',
         'cafa-5-protein-function-prediction', 'neurips-open-polymer-prediction-2025']
KEYS = r'rerank|re-rank|candidate|retriev|query expansion|diffusion|pseudo|fingerprint|spectr|molec|beam|' \
       r'lambdarank|listwise|pairwise|hard negative|contrastive|ensemble of rank|rank fusion|reciprocal'

comp = pd.read_csv(D + 'competitions.csv')
sol = pd.read_csv(D + 'solutions.csv', low_memory=False)
strat = pd.read_csv(D + 'strategies.csv', low_memory=False)
print(sol.columns.tolist(), strat.columns.tolist(), file=sys.stderr)
sol['rank_n'] = pd.to_numeric(sol['rank'], errors='coerce')
lines = []
for s in SLUGS:
    c = comp[comp.competition_slug == s]
    if c.empty:
        continue
    r = c.iloc[0]
    lines.append(f"\n## {s} ({r.year}; metric {r.metric_name}; {r.total_teams} teams)\n")
    top = sol[(sol.competition_slug == s) & (sol.rank_n <= 5)].sort_values('rank_n')
    for _, w in top.iterrows():
        lines.append(f"### rank {w['rank']}: {w.solution_title}\n{w.writeup_url}\n\n{str(w.solution_summary)[:1500]}\n")
        lines.append(f"models: {w.models_pretrained} | external: {w.external_data}\n")
    st = strat[strat.competition_slug == s] if 'competition_slug' in strat.columns else strat.iloc[0:0]
    if 'rank' in st.columns:
        st = st[pd.to_numeric(st['rank'], errors='coerce') <= 10]
    hit = st[st.technique_name.astype(str).str.contains(KEYS, case=False, regex=True)
             | st.technique_summary.astype(str).str.contains(KEYS, case=False, regex=True)]
    lines.append(f"\n#### techniques matching retrieval/rerank keywords (top-10 write-ups): {len(hit)}\n")
    for _, t in hit.head(40).iterrows():
        lines.append(f"- [{t.get('pipeline_stage', '')}] **{t.technique_name}**: {str(t.technique_summary)[:300]}")
# cross-competition: most recurrent rerank/candidate techniques in top-10 write-ups of any competition
st = strat.copy()
if 'rank' in st.columns:
    st = st[pd.to_numeric(st['rank'], errors='coerce') <= 10]
hit = st[st.technique_name.astype(str).str.contains(r'candidate|rerank|re-rank|two-stage|retriev', case=False)]
lines.append("\n## Cross-competition: recurrent candidate/rerank technique names (top-10 write-ups)\n")
for name, n in hit.technique_name.str.lower().value_counts().head(40).items():
    lines.append(f"- {name}: {n}")
open(OUT, 'w').write('\n'.join(lines))
print('wrote', OUT, len(lines))
