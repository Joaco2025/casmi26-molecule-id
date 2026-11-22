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

## Task 3 — dataset

Job 2247098 (1 h 21 min), `data/artifacts/ltr_data_2247098/` (1.1 GB, git-ignored): top-1000 rule-ranked candidates per molecule, 4225 molecules per variant (std / honest), none dropped, identity labels. **K = 500** (smallest K with recall@K >= recall@1000 - 0.01 in c2 and c2b on std: 500).
Caveat: the harness removes the class-3 truth (`exclude_ident`) from the output; the dataset keeps those rows with label 1 (c3 recall@25 = 0.035). `scripts/train_ltr.py` drops them before training and evaluation (commit 7f31e97).

Recall of the candidate frame (fraction of molecules whose truth is within the first K rule-ranked candidates):

| variant | class | @25 | @100 | @500 | @1000 | whole frame |
|---|---|---|---|---|---|---|
| std | c1 | 0.991 | 0.995 | 0.998 | 1.000 | 1.000 |
| std | c2 | 0.761 | 0.834 | 0.878 | 0.893 | 0.923 |
| std | c2b | 0.824 | 0.878 | 0.926 | 0.947 | 1.000 |
| std | c3 (excluded by the harness) | 0.035 | 0.053 | 0.067 | 0.076 | 0.096 |
| honest | c1 | 0.991 | 0.995 | 0.998 | 1.000 | 1.000 |
| honest | c2 | 0.743 | 0.822 | 0.876 | 0.892 | 0.923 |
| honest | c2b | 0.824 | 0.878 | 0.926 | 0.947 | 1.000 |
| honest | c3 (excluded by the harness) | 0.035 | 0.053 | 0.067 | 0.076 | 0.096 |

## Task 5 — LTR without encoder

Job 2247111 (1 h 31 min, 32 CPU), commit 7f31e97, K = 500, 26 features (`BASE_FEATURES` + 4 relative). 5 folds grouped by truth identity over both variants; training on the honest variant (M1-std: std variant); out-of-fold predictions on both. Early stopping on ndcg@25 over an identity-aware 10 % split. Reports: `reports/ltr_oof_<M1|M1-coco|M1-rule|M1-std>_job2247111[_rr].json`. Cluster bootstrap (by truth identity), 2000 replicates, difference LTR - rule.

**Consistency with Task 1** (rule recomputed from the dataset rows, same rr@25): std c1 0.9137 / c2 0.4579 / c2b 0.4854 / c3 0 ; honest c1 0.9137 / c2 0.4394 / c2b 0.4841 / c3 0. Matches Task 1 to 4 decimals.

mrr_lb_est = 0.16 c1 + 0.45 c2b + 0.39 c3 (c3 = 0 by construction; c2 is not in the leaderboard estimate).

| config | variant | c1 | c2 | c2b | c3 | mrr_lb_est | c2 diff vs rule [95 % CI] | c2b diff [CI] | c1 diff [CI] |
|---|---|---|---|---|---|---|---|---|---|
| rule | std | 0.9137 | 0.4579 | 0.4854 | 0 | 0.3646 | | | |
| rule | honest | 0.9137 | 0.4394 | 0.4841 | 0 | 0.3640 | | | |
| M1 | std | 0.9152 | 0.5775 | 0.5642 | 0 | 0.4003 | +0.120 [+0.103, +0.137] | +0.079 [+0.064, +0.094] | +0.002 [-0.011, +0.014] |
| M1 | honest | 0.9152 | 0.5911 | 0.5669 | 0 | 0.4015 | +0.152 [+0.136, +0.170] | +0.083 [+0.069, +0.098] | +0.002 [-0.011, +0.014] |
| M1-coco | std | 0.9131 | 0.5159 | 0.5610 | 0 | 0.3986 | +0.058 [+0.044, +0.073] | +0.076 [+0.062, +0.090] | -0.001 [-0.012, +0.012] |
| M1-coco | honest | 0.9131 | 0.5313 | 0.5643 | 0 | 0.4000 | +0.092 [+0.078, +0.107] | +0.080 [+0.067, +0.095] | -0.001 [-0.012, +0.012] |
| M1-rule | std | 0.9201 | 0.5849 | 0.5622 | 0 | 0.4002 | +0.127 [+0.110, +0.145] | +0.077 [+0.062, +0.092] | +0.006 [-0.006, +0.020] |
| M1-rule | honest | 0.9201 | 0.5940 | 0.5644 | 0 | 0.4012 | +0.155 [+0.138, +0.172] | +0.080 [+0.065, +0.096] | +0.006 [-0.006, +0.020] |
| M1-std | std | 0.9159 | 0.5875 | 0.5582 | 0 | 0.3977 | +0.130 [+0.115, +0.145] | +0.073 [+0.060, +0.087] | +0.002 [-0.009, +0.014] |
| M1-std | honest | 0.9159 | 0.5734 | 0.5589 | 0 | 0.3980 | +0.134 [+0.119, +0.150] | +0.075 [+0.062, +0.089] | +0.002 [-0.009, +0.014] |

Overall (all classes) diff vs rule, honest: M1 +0.056 [+0.049, +0.064]; M1-coco +0.041 [+0.035, +0.047]; M1-rule +0.057 [+0.051, +0.065]; M1-std +0.050 [+0.044, +0.057]. c1 is identical in both variants (the harness does not change c1).
Best iteration per fold: M1 [222, 294, 143, 211, 202]; M1-coco [282, 415, 153, 270, 169]; M1-rule [277, 240, 132, 128, 139]; M1-std [275, 202, 140, 130, 211].

Top-10 features by gain (mean over folds):
- M1: rule_rank 204173, nb_tani_max 64638, rule_score 29568, in_coconut 22952, analog_rel 14153, nb_tani_max_rel 10252, pop 10160, nb_tani_top1 8110, log_nsid 7910, pop_rel 7843.
- M1-coco: rule_rank 232711, nb_tani_max 62987, pop 15925, rule_score 14522, analog_rel 12543, log_nsid 10076, nb_tani_max_rel 9949, nb_tani_top1 8094, pop_rel 7873, mass_err_ppm 6627.
- M1-rule: nb_tani_max 215682, in_coconut 45500, analog_rel 37872, nb_tani_max_rel 14487, pop_rel 13141, nb_tani_top1 13005, pop 12343, log_nsid 11060, analog_score 6441, mass_err_ppm 5384.
- M1-std: rule_rank 208555, nb_tani_max 61904, rule_score 29122, in_coconut 20998, analog_rel 15082, pop 10685, nb_tani_max_rel 9161, log_nsid 7459, nb_tani_top1 7425, pop_rel 7176.

Reading:
- The LTR beats the rule in c2 (+0.12 to +0.15) and c2b (+0.08), with CIs far from 0; c1 is unchanged (CI contains 0). c3 stays 0 in the harness, so mrr_lb_est rises only through c2b: 0.3640 -> 0.4015 (honest). c2 does not enter mrr_lb_est.
- M1-rule (no rule_score / rule_rank) is as good as M1 (honest lb 0.4012 vs 0.4015): the model does not need the rule's own order; the candidate features carry the signal. in_coconut gets the second place by gain there.
- **Bias flag 1 (COCONUT bias of the harness): partly raised.** `in_coconut` is a harness shortcut (c2 truth always in COCONUT, c2b never). M1-coco loses about 0.06 of the c2 gain (honest +0.152 -> +0.092; std +0.120 -> +0.058) but still beats the rule in c2 with a CI far from 0, and c2b is unchanged (+0.083 -> +0.080). So roughly 40 % of the c2 gain is the COCONUT shortcut; the rest is real. The mrr_lb_est difference between M1 and M1-coco is 0.0015, within noise for the leaderboard-relevant classes.
- **Bias flag 2 (M1-std exploits the chemical series): not raised.** M1-std is not better than M1 on std (lb 0.3977 vs 0.4003; c2 0.5875 vs 0.5775 is the only gain) and is worse on honest than M1 (c2 0.5734 vs 0.5911, lb 0.3980 vs 0.4015). Training on the honest variant is slightly better in honest and no worse in std.
- c2 is higher on honest than on std for the honest-trained M1 (0.591 vs 0.578) while the rule is lower (0.439 vs 0.458): the gap vs rule is larger on honest. Not read as a bias until checked with the encoder run.

Step 7: chosen model = M1 (best honest mrr_lb_est 0.4015; honest c1 0.9152 >= 0.9137 - 0.005). `runs/2247111/ltr_noenc` copied to `data/artifacts/ltr_noenc/` (git-ignored; features.json records K = 500 and commit 7f31e97). M1-coco was not chosen.

## Encoder (Task 9)

Job 2247101 (1 x MI210, node amdgpu-hpc-03, code commit 0db2e23; training code from bf67235), 20 epochs, batch 512, lr 3e-4, cap 16 per (ik, mode): 39 min wall (~39 GPU-min; 2274 s training loop). Artifact: `data/artifacts/encoder/` (copy of `runs/2247101/encoder/best`, git-ignored).
Exclusions: 12472 identities (3161 truths + 9311 neighbours, Tanimoto >= 0.85 to c2/c2b/c3 truths). Rows: train 1,844,086 / val 96,931; 256,704 identities.

Baseline (per-bit mean frequency): val_bce 0.0798, val_cos 0.4683, val_tani@0.5 0.1755.
Best epoch 18 (min val_bce): val_bce 0.0577, val_cos 0.6308, val_tani@0.5 0.3725.

| epoch | train_bce | val_bce | val_cos | val_tani@0.5 |
|---|---|---|---|---|
| 0 | 0.1042 | 0.0715 | 0.5311 | 0.2400 |
| 1 | 0.0679 | 0.0659 | 0.5699 | 0.2843 |
| 2 | 0.0634 | 0.0633 | 0.5882 | 0.3068 |
| 3 | 0.0605 | 0.0616 | 0.5999 | 0.3216 |
| 4 | 0.0586 | 0.0605 | 0.6075 | 0.3342 |
| 5 | 0.0571 | 0.0598 | 0.6129 | 0.3408 |
| 6 | 0.0560 | 0.0593 | 0.6167 | 0.3472 |
| 7 | 0.0551 | 0.0590 | 0.6193 | 0.3531 |
| 8 | 0.0544 | 0.0587 | 0.6221 | 0.3570 |
| 9 | 0.0537 | 0.0584 | 0.6238 | 0.3591 |
| 10 | 0.0532 | 0.0582 | 0.6257 | 0.3636 |
| 11 | 0.0527 | 0.0581 | 0.6268 | 0.3654 |
| 12 | 0.0523 | 0.0580 | 0.6281 | 0.3670 |
| 13 | 0.0519 | 0.0579 | 0.6289 | 0.3692 |
| 14 | 0.0516 | 0.0578 | 0.6297 | 0.3698 |
| 15 | 0.0514 | 0.0578 | 0.6301 | 0.3711 |
| 16 | 0.0512 | 0.0578 | 0.6305 | 0.3719 |
| 17 | 0.0511 | 0.0577 | 0.6307 | 0.3724 |
| 18 | 0.0510 | 0.0577 | 0.6308 | 0.3725 |
| 19 | 0.0510 | 0.0577 | 0.6307 | 0.3726 |

## Task 10 — LTR with encoder

Job 2247113 (1 h 33 min, 32 CPU; code d54eb0b + 7f31e97's exclude_ident drop). Encoder `data/artifacts/encoder` (job 2247101, best epoch 18, val_cos 0.631; trained with `encoder_excl.json`, i.e. it never saw a holdout truth or a >= 0.85 neighbour: this is the enc_val encoder). Dataset `ltr_data_2247098` + `enc_cos`/`enc_tani` -> `ltr_data_enc_2247113` (frames not recomputed; predictions per seed from the v2 queries serve both variants). Rows with zero enc features: 77 per variant of 3,860,655 (4225 molecules), the molecules without a non-empty spectrum. K = 500, 30 features for M2 (M1 + enc_cos, enc_tani, enc_cos_rel, enc_tani_rel). M1 re-run as control: identical to Task 5 (c1 0.9152, c2 0.5775/0.5911, same best iterations), so the pipeline is deterministic.

| config | variant | c1 | c2 | c2b | c3 | mrr_lb_est | c2 diff vs rule [95 % CI] | c2b diff [CI] | c1 diff [CI] |
|---|---|---|---|---|---|---|---|---|---|
| rule | std | 0.9137 | 0.4579 | 0.4854 | 0 | 0.3646 | | | |
| rule | honest | 0.9137 | 0.4394 | 0.4841 | 0 | 0.3640 | | | |
| M1 | std | 0.9152 | 0.5775 | 0.5642 | 0 | 0.4003 | +0.120 [+0.103, +0.137] | +0.079 [+0.064, +0.094] | +0.002 [-0.011, +0.014] |
| M1 | honest | 0.9152 | 0.5911 | 0.5669 | 0 | 0.4015 | +0.152 [+0.136, +0.170] | +0.083 [+0.069, +0.098] | +0.002 [-0.011, +0.014] |
| M2 | std | 0.9174 | 0.5790 | 0.5838 | 0 | 0.4095 | +0.121 [+0.104, +0.140] | +0.098 [+0.083, +0.115] | +0.004 [-0.009, +0.017] |
| M2 | honest | 0.9174 | 0.5983 | 0.5861 | 0 | 0.4105 | +0.159 [+0.141, +0.177] | +0.102 [+0.086, +0.119] | +0.004 [-0.009, +0.017] |
| M2-coco | std | 0.9149 | 0.5293 | 0.5832 | 0 | 0.4088 | +0.071 [+0.056, +0.087] | +0.098 [+0.083, +0.113] | +0.001 [-0.011, +0.014] |
| M2-coco | honest | 0.9149 | 0.5466 | 0.5853 | 0 | 0.4098 | +0.107 [+0.091, +0.123] | +0.101 [+0.087, +0.116] | +0.001 [-0.011, +0.014] |
| M2-std | std | 0.9141 | 0.5908 | 0.5822 | 0 | 0.4082 | +0.133 [+0.116, +0.150] | +0.097 [+0.082, +0.112] | +0.000 [-0.012, +0.013] |
| M2-std | honest | 0.9141 | 0.5796 | 0.5815 | 0 | 0.4079 | +0.140 [+0.124, +0.157] | +0.097 [+0.082, +0.113] | +0.000 [-0.012, +0.013] |

**M2 vs M1** (paired cluster bootstrap by truth identity, job 2247143 which re-ran M1/M2 to export seed-keyed rr files; same numbers as above):

| variant | c1 | c2 | c2b | all |
|---|---|---|---|---|
| std | +0.002 [-0.004, +0.010] | +0.002 [-0.007, +0.010] | +0.020 [+0.010, +0.030] | +0.006 [+0.002, +0.009] |
| honest | +0.002 [-0.004, +0.010] | +0.007 [-0.001, +0.016] | +0.019 [+0.009, +0.029] | +0.007 [+0.003, +0.011] |

Best iteration per fold: M2 [270, 237, 217, 255, 184]; M2-coco [143, 304, 261, 251, 133]; M2-std [439, 261, 293, 153, 380]. Top gain: M2 rule_rank 223524, nb_tani_max 73807, in_coconut 24190, enc_cos_rel 11735; M2-coco rule_rank 281839, nb_tani_max 24831, enc_cos_rel 13897.

Reading:
- The encoder features add about +0.02 to c2b (CI excludes 0 in both variants) and +0.009 to mrr_lb_est (0.4015 -> 0.4105 honest); c1 and c2 do not move significantly (c2 honest +0.007, CI includes 0). The leaderboard estimate rises only through c2b.
- COCONUT bias: without `in_coconut`, M2-coco loses about 0.05 of c2 (honest 0.598 -> 0.547; std 0.579 -> 0.529) but keeps c2b (0.585) and lb (0.4098). The c2 gain over the rule that survives without the shortcut is +0.07 (std) / +0.11 (honest); the c2b gain (+0.10) does not depend on it. `enc_cos_rel` becomes the top feature after rule_rank/nb_tani_max when in_coconut is removed.
- M2-std (trained on std) is not better than M2 (lb 0.4082 vs 0.4095 on std) and worse on honest (c2 0.580 vs 0.598): no sign of the model exploiting the chemical series.
- Note: the `_rr.json` files of Task 5 and of job 2247113 key molecules by molecule_id only (seeds overwrote each other); fixed in e53002a (`rr_layout`). The tables above come from the in-memory rr and are unaffected.

**EXIT-CRITERION VERDICT** (best of M1/M2 = M2, honest lb 0.4105; c2 OOF >= ref + 0.10 with cluster CI lo > 0 and c1 >= ref - 0.005, in both variants): CUMPLE.
- std: c2 0.5790 vs needed 0.5579 (+0.021 margin; +0.121 over the rule, CI lo +0.104 > 0); c1 0.9174 vs needed 0.9087 (+0.0087).
- honest: c2 0.5983 vs needed 0.5394 (+0.059 margin; +0.159 over the rule, CI lo +0.141 > 0); c1 0.9174 vs needed 0.9087 (+0.0087).
The criterion is already met by M1; M2 adds only the c2b/lb gain. Model chosen: M2 final -> `data/artifacts/ltr_enc/` (git-ignored; from runs/2247113/ltr_enc, K = 500). Nothing was tuned to pass.

## Task 11 — Kaggle inference (encoder subprocess + LTR cascade)

- Code: `infer.py --ranker ltr` runs cascade `ltr_enc -> ltr -> rule` (`WARNING fallback: <reason>` per jump); encoder in a subprocess (`predict_encoder.py --device cpu`, timeout 30 min), probs read back from its float16 parquet (parity with training rows). `DEFAULT_RANKER = 'ltr'` (exit criterion met, Task 10).
- Bug found by timing job 2247151 (hung 2h+, near-zero CPU): the parent loaded lightgbm before the fork (libgomp deadlock in workers). Fixed in 553cd01: parent never imports lightgbm (feature names read from model.txt text, version probed in a subprocess, `LazyLTR` loads the booster per worker), `OMP_NUM_THREADS=1`; real-booster fork regression test (RED job 2247182, GREEN job 2247183 and suite 2247189: 227 passed).
- Timing job 2247190 (4 CPU, 30 GB, cascade step `ltr_enc`, encoder=on, full pool 92 M candidates, analogs_kaggle): visible test 400 molecules 342 s (`submission valid`); holdout_v2_s0 845 molecules 919 s (valid). Total job 21 min. Parent max_rss 2.8 GB, largest worker 4.9-5.3 GB (4 workers: worst case ~24 GB, shared pages counted multiple times). Encoder subprocess is only a few seconds (`loaded in 17 s`/`23 s` include it).
- Sanity c2 of holdout s0 with ltr_enc (in-sample) was NOT scored (no scorer for a submission file in the repo); OOF numbers are in the Task 10 section.
- Staged: `kaggle/assets/v2026-11-21-fase2` (ltr/ = M1, ltr_enc/ = M2, encoder/ 22 MB, pylib lightgbm+narwhals, analogs, library, candidates.parquet 2.1 GB). Pack job 2247205: `runs/2247205/casmi26_submission_v2026-11-21-fase2.zip` (2.68 GB). Not uploaded, nothing sent to Kaggle.

## Task 12 — Cierre de la fase

### Veredicto final del criterio de salida

**CUMPLE en ambas variantes** (best of M1/M2 = M2; c2 OOF >= ref + 0.10 con IC de clúster lo > 0 y c1 >= ref - 0.005). Detalle y márgenes en "EXIT-CRITERION VERDICT" (Task 10): std c2 0.5790 (+0.121 sobre la regla), honest c2 0.5983 (+0.159), c1 0.9174 en ambas. Modelo final: M2 (`data/artifacts/ltr_enc/`), con cascada `ltr_enc -> ltr -> rule`; `DEFAULT_RANKER = 'ltr'`. Nada se ajustó para pasar.

### Proyección al LB (aproximada, no una promesa)

- Última referencia pública: **0.250** (pool completo, analog=100, commit 3028da2; `mrr_lb_est` local 0.3646).
- M2: `mrr_lb_est` local 0.3646 -> 0.4095 (std), +0.045.
- Traducción observada en la Fase 1.5 (`reports/lb_log.md`): ~30 % de la ganancia local en c2b/`mrr_lb_est` llegó al LB. Con ese factor: +0.045 x 0.30 = ~+0.013 => **LB proyectado ~0.263**.
- Es una extrapolación de un solo dato (el factor salió de una única comparación); el rango razonable es amplio (el arnés acierta la dirección, no la magnitud). Ver preguntas abiertas.

### Deudas menores (diferidas, agrupadas)

- **Candidatos / features (Task 2):** sin test a nivel `candidate_frame` de `nb_*` cuando el análogo falla; `analog_score` construye la matriz antes del early exit `w.sum()<=0`; el test de `nb_tani` usa un solo vecino (no distingue max vs top1); el handler de `MemoryError` descarta el análogo en silencio; `n_same_formula` en bucle Python; `fp_row` redundante.
- **Holdout honesto (Task 1):** lógica de vecinos duplicada con `build_holdout`; bootstrap global de iid sin etiquetar; import redundante.
- **Dataset (Task 3):** assert `truth_in_first` laxo; columnas del parquet de `main()` sin test (`in_train`); `choose_k` lanza KeyError con resultados parciales; `truth_ident` de tipo nulo; ruta de fallo de `main`/`_work` sin test; estimación de tamaño de `fps`.
- **LTR (Tasks 4-5):** `save()` no fija `_path` y fija `train_variant='honest'`; `_commit` traga errores; dtype de label; `_valid_mask` sin ES silencioso; sin IC para `mrr_lb_est`; huecos de cobertura (drop sin positivos, fallback, `exclude_ident`, multi-positivo, fork, truth más allá de K con filas, `restrict_k`); test casi tautológico de `rule_rr` + import sin usar; longitud de `es_key` sin verificar; inconsistencia de threads. Verificar que "dropped N truth rows" del log ≈ truths c3 en filas (c3 con tautómeros ambiguos: `ik` vs `identity()`).
- **Inferencia (Tasks 6 y 11):** `__slots__` frágil; el latch por proceso es permanente tras un fallo transitorio; `model.txt` con cabecera intacta y cuerpo corrupto falla de forma perezosa por worker y salta el peldaño `ltr`; fallo de runtime en worker de `ltr_enc` cae a `rule` y no a `ltr`; `dist-info` de narwhals fijo en el código; sombreado de `sys.path` por pylib; ramas sin test (no finito, frame corto, líneas de log, éxito de la rama `ltr_enc`, cableado `enc_probs` en `main`); `test_parent_never_imports_torch` no importa `casmi.ranker/ltr/setup_ranker`; timeout de 300 s del probe de versión; el workdir puede no existir con `--local new --out`.
- **Espectros / encoder (Tasks 7-9):** `_precursors` duplica `analogs.library_precursors`; `.map` por lote en el meta; precursor NaN de la consulta sin guardia; fixture mutada y aserción débil; longitudes de `fp_iks/fps` sin verificar; escaneo de `fps` por molécula; Fourier float64 sin test de precisión; `predict_probs` deja el modelo en el dispositivo; máscara sin coercer a bool; logspace reconstruido por llamada; test de sobreajuste solo con config mínima; sin tests de `sample_epoch`/`lr_at`/round-trip de bits; descarte silencioso de ik sin fp; baseline sobre filas sin tope; guardia de exclusiones solo revisa el umbral; sin prefetch.
- **Dataset+encoder (Task 10):** el DATA por defecto del job quedó obsoleto (pasar `DATA=ltr_data_2247098`); `ENC_MODEL` sin verificar (pasar `data/artifacts/encoder`); `concat_rows` copia profunda; cobertura enc solo en el log; paridad float16 de probs (cubierta en Task 11 por el timing).
- **Proceso:** el commit 370f6c9 incluye tests RED de Task 5 y 0db2e23 código de Task 10 (índice git compartido entre agentes en paralelo; sin reescritura de historial); el job 2247098 corrió sobre el árbol de trabajo mientras Task 10 editaba `ranker.py` (el chequeo de Task 3 Step 6 confirmó que no hubo deriva); un revisor corrió un `python3 -c` de lectura de JSON en el login (infracción trivial de la regla).
- **Hechos de GPU para `.claude/skills/yuca-hpc-ops/references/entorno-yuca.md` (pendiente de aprobación del usuario; no modificado):** driver 6.12.12; ROCm 6.4.3 y 7.2.2 disponibles; `gpu:MI210:2` por nodo; torch 2.8.0+rocm6.4 funciona desde `pydeps` (bf16 OK en MI210); el encoder de 20 épocas tarda 39 min en una MI210.

### Preguntas abiertas para el usuario

- **(a) Umbral honesto 0.85:** apenas esconde nada (la exclusión mediana es solo la propia verdad); considerar 0.6-0.7 para que la variante honest pruebe de verdad la fuga por series químicas (R10).
- **(b) Atajo `in_coconut`:** ~40 % de la ganancia en c2 viene de este atajo del arnés (M2-coco pierde ~0.05 de c2); c2b no se ve afectado (+0.10 con y sin él), y es lo que pesa el LB.
- **(c) Encoder:** la mejor época fue la 18/20 (val_bce 0.0577 plano al final); entrenar más épocas es un experimento barato para la Fase 3 (~2 min/época).
- **(d) Sanidad in-sample del camino de Kaggle** sobre el holdout s0 no se hizo (no hay scorer de submissions en el repo); solo se verificó validez y tiempos (jobs 2247190/2247205).

## Revisión final — correcciones

### Paridad inferencia ↔ OOF con booster real (I1; job 2247214, commit 568a5ef)

`run_validation.py` ahora acepta `--enc-pred P.parquet ...` (claves `(seed, molecule_id)`, float16 → float32, el mismo cargador que `build_ltr_dataset`, movido a `casmi.validation.load_enc_pred`) y pasa `enc_probs` a `rank_molecule`; si el modelo `--ltr` pide `enc_*` y no hay `--enc-pred`, se niega (antes un M2 recibía `enc_*=0` en silencio). `scripts/check_ltr_parity.py` puntúa las filas del dataset con el mismo booster final exactamente como `train_ltr.py` (primeras K, `exclude_ident`, `add_relative` en la ventana) y compara molécula a molécula con el `_rr.json` de `run_validation`.

Honest `holdout_v2h_s0..4`, `analogs_val`, `pop=1,coconut=0,lib=2,analog=100`, tau 0.8. **IN-SAMPLE** (los modelos finales vieron todas las identidades): las cifras no sirven para decidir, solo la concordancia.

| modelo | moléculas | difieren | c1 | c2 | c2b | mrr_lb_est (run_validation) |
|---|---|---|---|---|---|---|
| `ltr_noenc` (M1) | 4225 | **0** | 0.9418 | 0.6582 | 0.6187 | 0.4291 |
| `ltr_enc` (M2, con `--enc-pred enc_pred_2247113`) | 4225 | **0** | 0.9418 | 0.6855 | 0.6475 | 0.4421 |

Sin deriva: el camino de inferencia (`candidate_frame` → `ltr_order`) reproduce el del dataset/OOF también en c3 (rr 0 en ambos lados: la verdad c3 está excluida). Tiempo: ~0.34 s/molécula con 32 workers. Reportes: `reports/validation_2026-11-21_parity-{noenc,enc}_job2247214[_rr].json`, `reports/ltr_parity_{noenc,enc}_job2247214.json`.

### Proxy "candidato viene de train" (diagnóstico, sin cambio de modelo; job 2247214)

Proxy = `in_pool==1 ∧ log_nsid==0 ∧ log_npmid==0 ∧ in_coconut==0` sobre `ltr_data_2247098` (rr OOF de M2 de `ltr_oof_M2rr_job2247143_rr.json`; `reports/proxy_train_only_job2247214.json`):

- Candidatos: 974 de 3 860 655 filas (0.03 %) por variante; ~0 % en las primeras 500.
- Verdades con el proxy: c1 0/1225, c2 2/1000 (std y honest), c2b 0/1000. Las 2 de c2: M2 0.625 vs regla 0.321; resto de c2 (honest) M2 0.671 vs regla 0.493; c2b (sin proxy) M2 0.619 vs regla 0.511.

Lectura: en este pool casi ninguna estructura carece de evidencia PubChem/COCONUT, así que `pop=0` no funciona como marcador de "viene de train": la regla y el LTR ven la misma información (pop, log_nsid, log_npmid, in_coconut), pero el proxy cubre solo 2 verdades de 3225 c1/c2/c2b y la ganancia del LTR está entera en verdades sin proxy. El LTR **no** se apoya en este atajo. (El atajo que sí pesa es `in_coconut`, pregunta abierta (b).)

### Otros cambios

- **I2:** borrados (`git rm`) los 8 `reports/ltr_oof_*_job2247111_rr.json` / `*_job2247113_rr.json` con claves sin semilla (las semillas se sobrescribían; verificado: 0 claves `<seed>:`); añadidos los correctos `reports/ltr_oof_{M1,M2}rr_job2247143[_rr].json`. Los `.json` de resumen de 2247111/2247113 siguen válidos.
- **I3:** `DATA` por defecto en `jobs/casmi_train_ltr.slurm` y `jobs/casmi_fase2_enc_ltr.slurm` → `ltr_data_2247098` (2247069 era el build fallido).
- **I4:** `compare_ltr_oof.py` aborta si las claves de a, b y `molecules_<variant>` no coinciden (antes devolvía diff 0 / IC (0,0) con el formato sin semilla) e imprime `n` en la línea `all`.
- `LTRModel.save` registra `weights`, `tau`, `analogs` y `train_variant` (parámetro, ya no fijo); `train_ltr.py --weights/--tau/--analogs` (por defecto los del dataset 2247098) los pasa. `infer.py` compara con `--weights/--tau` activos: discrepancia → `WARNING fallback: ltr model trained with weights … but running with …` y cascada a la regla; modelo sin estas claves → se acepta con aviso. `data/artifacts/ltr_noenc` y `ltr_enc` **no** se modificaron (no tienen las claves: ruta de aviso); el próximo reentrenamiento las registrará.
- `infer.py` crea el workdir antes de que el subproceso del encoder escriba `enc_probs.parquet`.
- `ranker.ltr_order`: frame vacío → orden de la regla sin activar el latch por proceso (el latch solo se activa con excepciones).
- `train_ltr.write_rr` (muerto) eliminado.
- Tests: RED job 2247210 (10 fallos nuevos), GREEN 2247211 (106 passed), suite completa 2247213 (241 passed).

## Submission final (tras la revisión de la rama)

- Staging `kaggle/assets/v2026-11-21-fase2b` con el código final (commit 72e7318); pack job 2247225 → `runs/2247225/casmi26_submission_v2026-11-21-fase2b.zip` (2.68 GB, 278 archivos). **Este es el zip a subir**; el de 2247205 queda obsoleto.
- Timing de verificación (job 2247226, 4 CPU, 30 GB): `ranker=ltr_enc lightgbm=4.7.0 encoder=on`; test visible 400 moléculas en 343 s, padre 2.70 GB, hijo máx. 4.84 GB, `submission valid`; holdout s0 845 en 912 s.
- Aviso esperado en el log: `ltr model has no recorded weights/tau` (los modelos se entrenaron antes de guardar ese contexto; coinciden con los pesos en uso).
- Nada enviado a Kaggle: requiere confirmación explícita del usuario y se sube desde el laptop.
