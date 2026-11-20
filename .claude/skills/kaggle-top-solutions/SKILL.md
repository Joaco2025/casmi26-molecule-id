---
name: kaggle-top-solutions
description: Consult a local library of 7,237 public Kaggle solution write-ups and 62,661 extracted techniques from 678 finished competitions (vendor/kaggle-top-solutions-and-strategies, CC BY-NC-SA 4.0). Use when looking for how top teams solved a similar problem (molecules, chemistry, spectra, retrieval/ranking, code competitions, ensembling, post-processing), before designing a new experiment, or to find precedent for a technique.
---

# Kaggle top solutions library

Data lives in `vendor/kaggle-top-solutions-and-strategies/data/` (repo root relative). Read it with pandas or duckdb; never edit it.

| file | rows | what |
|---|---|---|
| `competitions.csv` | 678 | one row per competition: `competition_slug`, `competition_title`, `year`, `task_type`, `modalities`, `domain`, `metric_name`, `constraints`, `total_teams` |
| `solutions.csv` | 7,237 | one row per write-up: `competition_slug`, `rank`, `medal`, `solution_title`, `solution_summary`, `writeup_url`, `frameworks_libraries`, `models_pretrained`, `external_data`, `compute` |
| `strategies.csv` | 62,661 | one row per technique used in a write-up: `technique_name`, `technique_category`, `pipeline_stage`, `technique_summary`, `usage_status` |
| `column_descriptions.json` | — | meaning and example of every column |

## How to use it

1. Find analogous competitions first, by domain/metric/task, not by name. For CASMI 2026 (MS/MS spectrum → molecular structure, ranked retrieval scored by MRR, code competition) good filters are: chemistry/molecule domains, ranking or retrieval metrics (MAP, MRR, NDCG), "code competition" constraints.

```python
import pandas as pd
D = 'vendor/kaggle-top-solutions-and-strategies/data/'
comp = pd.read_csv(D + 'competitions.csv')
sol = pd.read_csv(D + 'solutions.csv', low_memory=False)
strat = pd.read_csv(D + 'strategies.csv', low_memory=False)
mask = comp.apply(lambda r: r.astype(str).str.contains('molec|chem|spectr|ranking|retriev|MAP@|MRR', case=False).any(), axis=1)
like = comp[mask][['competition_slug', 'competition_title', 'year', 'metric_name', 'domain']]
```

2. Pull the top-ranked write-ups of those competitions (`rank <= 10`), then their techniques grouped by `pipeline_stage`.
3. Report what recurs across several winning teams, with `writeup_url` links, and say how it would transfer (or not) to the current problem. A technique that one team used once is an anecdote, not a pattern.
4. Respect the license (CC BY-NC-SA 4.0, non-commercial) and cite write-ups by URL instead of pasting long passages.
