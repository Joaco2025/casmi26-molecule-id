# Phase 2 ledger (encoder + ranker)

Decisions are taken on the local harness (Classes 1, 2, 3; never the public leaderboard, never `in_train`).

## Task 1 — honest harness

Job 2247054 (`jobs/casmi_fase2_honest.slurm`, 1 h 39 min). Honest variant = holdout_v2h_s{0..4}: library structures with
Morgan Tanimoto >= 0.85 to every class 2/2b/3 truth hidden (library rows and analog index). Weights `pop=1,coconut=0,lib=2`.
Class 3 (c3) is 0.000 in every config of both variants (truth removed from pool and ranker output), so it is not informative here.

### 1. Reproduction check (standard variant, analog=100, mean over 5 holdouts)

| class | got | reference | |diff| <= 0.001 |
|---|---|---|---|
| c1 | 0.9137 | 0.914 | PASS |
| c2 | 0.4579 | 0.458 | PASS |
| c2b | 0.4854 | 0.485 | PASS |

### 2. Both variants (mean +- sd over 5 holdouts)

| variant | analog | c1 | c2 | c2b | c3 | mrr_lb_est |
|---|---|---|---|---|---|---|
| standard | 0 | 0.9058+-0.0052 | 0.2588+-0.0227 | 0.0010+-0.0009 | 0 | 0.1454+-0.0005 |
| standard | 100 | 0.9137+-0.0056 | 0.4579+-0.0397 | 0.4854+-0.0146 | 0 | 0.3646+-0.0057 |
| honest | 0 | 0.9058+-0.0052 | 0.2637+-0.0224 | 0.0010+-0.0009 | 0 | 0.1454+-0.0005 |
| honest | 30 | 0.9257+-0.0051 | 0.4459+-0.0281 | 0.2629+-0.0270 | 0 | 0.2664+-0.0115 |
| honest | 100 | 0.9137+-0.0056 | 0.4394+-0.0416 | 0.4841+-0.0157 | 0 | 0.3640+-0.0062 |

Honest vs standard at analog=100: c2 -0.0185, c2b -0.0013, mrr_lb_est -0.0006. The honest variant is only mildly harder:
c2b barely moves, so the 0.85-neighbour hiding does not explain the c2b gap to the real test (see concern below).

### 3. Cluster vs iid bootstrap CI (paired, analog=100 vs analog=0, 95% CI width)

Cluster = identity of the truth structure. CI widths, honest variant (standard variant gives the same picture):

| class | diff | cluster width | iid width | ratio |
|---|---|---|---|---|
| c1 | +0.0078 (CI -0.0106, +0.0272) | 0.0378 | 0.0173 | 2.18 |
| c2 | +0.1757 | 0.0526 | 0.0514 | 1.02 |
| c2b | +0.4831 | 0.0505 | 0.0499 | 1.01 |

Standard: c1 2.18, c2 1.04, c2b 1.01. Class 1 is the same 245 structures in all five holdouts (1225 rows = 245 clusters), so
the iid CI was about 2x too narrow there: analog=100 vs analog=0 on c1 is NOT significant under the cluster CI. For c2/c2b
molecules are almost never repeated across holdouts, so cluster and iid agree.

### 4. HONEST REFERENCE (exit criterion for phase 2; analog=100, honest variant)

**c1 0.9137, c2 0.4394, c2b 0.4841, mrr_lb_est 0.3640** (c3 = 0). Any phase-2 model is compared on holdout_v2h_s{0..4}
against these numbers, per class, with the cluster bootstrap.

### 5. analog=30 vs analog=100 (honest c2)

analog=30 c2 0.4459 vs analog=100 c2 0.4394: analog=30 is nominally higher by +0.0065, well inside the across-holdout sd
(0.03-0.04); on c2b analog=100 wins by 0.22 and on mrr_lb_est by 0.098. Noted; the reference stays analog=100 (the Kaggle ranker).

### 6. Exclusion summary (median per molecule across holdouts; structures hidden from analog index / library rows hidden)

| class | structures (median) | rows (median, range of per-holdout medians) |
|---|---|---|
| c1 | 0 | 4 |
| c2 | 1 (the truth itself) | 13.0 - 16.5 |
| c2b | 1 (the truth itself) | 5.0 - 6.0 |
| c3 | 2 | 21.5 - 47.5 |

(Source: `reports/honest_holdouts_summary_job2247054.json`.) Concern: the median c2/c2b molecule has no neighbour >= 0.85
in the library, so the honest variant changes few molecules; a lower threshold (e.g. 0.6-0.7) may be needed for a harder proxy.
