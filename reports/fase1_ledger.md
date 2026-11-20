# SDD ledger — plan: docs/superpowers/plans/2026-11-19-fase1-fundaciones.md
Setup: Ruling: no worktree; repo initialised in place, docs committed on main (4eea502), work on branch fase1 — repo did not exist before; user asked to execute here — cost if wrong: none, branch is isolated.
Setup: Ruling: heavy data jobs (PubChem download/build, full library/holdout/validation) are scripted and also bundled in deploy/yuca/ for the user to run over SSH; I never connect to yuca — user instruction 2026-11-19 — cost if wrong: Expected lines needing full data may be verified on yuca, not here.
Pre-flight:
- T4 consumes T1 identity, T2 formula_mass/neutral_mass, T3 clean_peaks/cosine: consistent.
- T5 pool ik14 = standard InChIKey block (std_ik14, T1) vs T6 exclusions: consistent after plan revision (exclude_ik14 std, exclude_ident identity).
- T6 consumes SpectralLibrary.meta columns row, ik, ingest_lib: produced by T4. consistent.
- T7 consumes Holdout exclude_* and CandidateIndex.query(exclude_ik14): consistent.
- T8 fallback uses idx.nearest (T5): consistent.
Task 1: complete (commits 4eea502..3c7dcef, tests: .venv/bin/pytest -q → 5 passed in 0.14s)
Task 2: complete (commits 3c7dcef..2b2db62, tests: .venv/bin/pytest -q → 16 passed in 0.16s)
Task 3: complete (commits 2b2db62..b679e70, tests: .venv/bin/pytest -q → 22 passed in 2.21s)
Task 4: Ruling: SpectralLibrary.build takes extra `workers` arg and data.py exports LIBRARY_COLUMNS — needed for multiprocessing identity and a single column list — cost if wrong: none.
Task 4: Ruling: meta gains `src` (global train row) and iter_spectra indexes batches by global row — Task 6 must map library rows back to raw train spectra; plan interface lacked it — cost if wrong: none, additive column.
Task 4: Ruling: /usr/bin/time missing; peak RSS reported via resource.getrusage inside build_library.py — real run: 2,516,802 rows, 273,681 structures, 936 s, max_rss 6.90 GB (<10 GB expected).
Task 4: complete (commits b679e70..ebaf226, tests: .venv/bin/pytest -q tests/test_metric.py tests/test_chem.py tests/test_spectra.py tests/test_library.py → 29 passed in 2.04s)
Task 5: Ruling: full PubChem pool build (step 6) does not fit the laptop's 20 GB free disk (sources ~7 GB + duckdb temp ~10 GB + output ~5 GB); it runs on yuca via deploy/yuca/run_phase1.sh. Locally a reduced COCONUT+train pool (`--no-pubchem`, tested) is built: 698,624 rows, in_coconut 449,960, in_train 273,262, 10 s — cost if wrong: local Class-2 numbers understate the full pool until the yuca run.
Task 5: Ruling: Na and K excluded from pool element whitelist (only in adducts, never in neutral test structures); COCONUT/train mass from casmi.chem.formula_mass; ik14 duplicates merged with max(n_sid), max(n_pmid), prio train>pubchem>coconut for the representative SMILES — cost if wrong: small prior differences.
Task 5: Ruling: added test_build_candidates.py exercising the duckdb SQL on tiny gz inputs (plan only tested the reader) — the SQL is the riskiest part.
Task 5: Ruling: download_external.sh supports ONLY_COCONUT=1; COCONUT URL pinned to coconut_csv_lite-11-2026.zip.
Task 5: complete (commits ebaf226..041b5b2, tests: .venv/bin/pytest -q tests/test_candidates.py tests/test_build_candidates.py → 7 passed in 0.53s)
Task 6: Ruling: class 1 hides ALL enveda-np-examples rows of the structure (not only the 3 queried) — otherwise near-identical same-instrument spectra stay in the library and inflate class 1 — cost if wrong: class 1 slightly pessimistic.
Task 6: Ruling: class 1 uses all eligible np-examples structures (245, not capped by n_per_class); real run 645 molecules / 1,697 spectra vs ~650 / ~1,800 expected (5 np-examples structures lack a test adduct in 157-1159 Da). Class 2/3 queries are Orbitrap/QTOF (instrument shift vs timsTOF test) — known limitation.
Task 6: Ruling: Holdout gained save()/load() (json exclusions) and spectrum_id; np_iks built from COCONUT std ik14 via build_holdout.py.
Task 6: complete (commits 041b5b2..e4941ba, tests: .venv/bin/pytest -q tests/test_validation.py → 7 passed in 2.07s)
Task 7: Ruling: ranker joins library hits to the pool by std_ik14 of the (few) hit SMILES, and computes `identity` only on the final ≤60 shortlist — identity on thousands of PubChem isomers per molecule would be too slow — cost if wrong: a hit whose std key differs from its pool row's (tautomer) gets no pool boost but still enters via `first`/only_lib.
Task 7: Ruling: default tau 0.80 (best of 0.6/0.7/0.8 on no-pubchem holdout; spread 0.0007 = noise). Results no-pubchem pool: c1 0.900, c2 0.131, c3 0.000, mean 0.344, 0.13 s/molecule @12 workers. Full-pool validation runs on yuca (run_phase1.sh).
Task 7: complete (commits e4941ba..f01380a, tests: .venv/bin/pytest -q tests/test_ranker.py → 7 passed in 2.08s)
Task 8: Ruling: make_submission parallelises with a fork-context Pool over module state (lets rank_fn be a closure); fork after pyarrow/numba threads raises a DeprecationWarning — exercised on real data (visible test, 4 workers, 97 s) without deadlock — cost if wrong: a hang on Kaggle; fallback is workers=1.
Task 8: Ruling: validate_submission also rejects duplicate structures by metric identity inside a row; make_submission treats an empty rank_fn result like an exception (fallback).
Task 8: visible test (400 molecules, no-pubchem pool): 97 s, max_rss 1.45 GB (+1.66 GB child); 99.8% have a library hit cos>0.99 and that hit is top-1 — sanity check passes.
Task 8: complete (commits f01380a..2c15223, tests: .venv/bin/pytest -q → 55 passed, 2 warnings in 4.09s)
Task 9: Ruling: infer.py `materialize()` accepts dataset folders either extracted or as <name>.zip (Kaggle extracted them in practice); added --sample for local row order.
Task 9: Local budget (holdout, 645 molecules, 4 workers, no-pubchem pool): 403 s, max_rss 1.47 GB — far under 2 h / 20 GB. Full-pool timing runs in deploy/yuca/run_phase1.sh.
Task 9: Ruling: private dataset jqnx25/casmi26-ruta3-assets created with the reduced no-pubchem pool to prove packaging end to end; it must be versioned with the full pool from yuca (UPLOAD=1) before a meaningful LB submission — cost if wrong: an LB score now would understate class 2.
Task 9: Kaggle kernel jqnx25/casmi26-ruta3-infer v1 COMPLETE: rdkit 2026.3.3 from metric wheel (py3.13 image), 234 s, max_rss 0.91 GB; output passes validate_submission and is identical to the local run (400/400 rows).
Task 9: Step 5 (kaggle competitions submit) NOT executed — needs user confirmation (uses 1 of 5 daily submissions).
Task 9: Ruling: deploy/yuca bundle (setup_env.sh, run_phase1.sh resumable, sync_to_yuca.sh, requirements.txt pinned, README in Spanish) added per user instruction 2026-11-19; I never ssh to yuca.
Task 9: complete (commits 2c15223..c17b781, tests: .venv/bin/pytest -q → 55 passed, 2 warnings in 2.08s)
Final: fixed Critical#1 fallback/rank_fn output not deduped by identity (tautomer pairs) could abort infer before writing CSV — test_fallback_tautomer_duplicates_are_deduped, test_rank_fn_duplicates_are_deduped, test_fallback_crash_still_valid RED→GREEN; infer.py now writes CSV before validating (warn only). Also removed no-op PYTHONHASHSEED (Minor#8).
Final: fixed Important#2 mixed-mode molecules searched in one mode only — test_mixed_mode_molecule_searches_each_mode RED→GREEN.
Final: fixed Important#3 isotopologues sharing ik14 (labelled mass) and arbitrary representative row — test_build_pool_filters_dedups_and_flags extended (caffeine-d3, CID tie-break) RED→GREEN.
Final: fixed Important#4 holdout class-2/3 bias — documented in validation.py + spec; leak guard test_ranking_ignores_in_train_flag (passes; mutation with in_train in score makes it FAIL, verified).
Final: fixed Important#5 sync_to_yuca.sh --delete / locally-expanded remote path — replaced by push_payload.sh (no --delete, quoted remote path, refuses non /lustre/.../casmi26 roots) and SLURM jobs following yuca-hpc-ops (no curl|sh, no nohup, offline bundle). Verified: check_slurm.py OK on both jobs; offline install from bundle on a clean checkout → 60 tests pass.
Final: minor (deferred): Pool.map has no timeout if a fork worker is OOM-killed (submit.py) — could hang the 9 h budget.
Final: minor (deferred): validate_submission re-canonicalizes every guess serially in the parent; slow on the full PubChem pool (now non-fatal, runs after the CSV is written).
Final: minor (deferred): CandidateIndex does not assert the mass column is sorted.
Final: minor (deferred): COCONUT download in download_external.sh is not atomic (.part) — an interrupted run leaves a partial file that resume skips.
Final: Ruling: reviewer's "unattended credential/remote-code steps" — resolved by the yuca redesign (no curl|sh, no token copy).
Final: re-validation after fixes (no-pubchem pool, tau 0.8): c1 0.9145 (was 0.9003), c2 0.1274 (was 0.1308), c3 0, mean 0.3473; suite 60/60.
Yuca: reproduction on yuca, job 2246485 (POOL=reduced, commit 2a97e7e, 32 CPU, 12m33s, amdcpu-hpc-07): library 2,516,802 rows / 273,681 structures (221 s), pool 698,624 rows, holdout 645 molecules / 1,697 spectra — identical counts to the laptop. tau 0.8: c1 0.9184, c2 0.1261, c3 0, mean 0.3482 (laptop 0.9145 / 0.1274 / 0 / 0.3473; differences < 1 molecule). Inference 4 workers: holdout 283 s, visible test 52 s, max_rss 1.32 GB + 1.64 GB child; both submissions valid. Report: reports/validation_2026-11-19_reduced_job2246485.json.

## Fase 1.5 — arnes v2 y propagacion por analogos (job 2246689, POOL=reduced, commit 5cd58bd)

Job casmi-phase15: 1h05m, amdcpu-hpc-03. Holdouts v2 s0-s4, 845 moleculas cada uno, per_class {1: 245, 2: 200, 3: 200, 4: 200}. Reportes: reports/validation_2026-11-20_reduced_job2246689.json, reports/diagnose_2026-11-20_reduced_job2246689.json. Valores media +- sd entre 5 semillas.

| config | c1 | c2 | c2b | c3 | mrr_lb_est | R@25 c1 | R@25 c2 | R@25 c2b | R@25 c3 |
|---|---|---|---|---|---|---|---|---|---|
| Fase 1 pop1,coc1,lib2,an0 | 0.9208+-0.0062 | 0.1497+-0.0147 | 0.0110+-0.0024 | 0 | 0.1523+-0.0019 | 0.9959 | 0.581+-0.040 | 0.111+-0.020 | 0 |
| HONESTA pop1,coc0,lib2,an0 | 0.9152+-0.0056 | 0.1034+-0.0159 | 0.0176+-0.0024 | 0 | 0.1544+-0.0016 | 0.9959 | 0.456+-0.028 | 0.171+-0.022 | 0 |
| an1 | 0.9214+-0.0062 | 0.2825+-0.0261 | 0.0795+-0.0101 | 0 | 0.1832+-0.0041 | 1.0000 | 0.729+-0.026 | 0.443+-0.006 | 0 |
| an3 | 0.9231+-0.0059 | 0.3349+-0.0308 | 0.1816+-0.0172 | 0 | 0.2294+-0.0079 | 1.0000 | 0.761+-0.024 | 0.644+-0.040 | 0 |
| an10 | 0.9177+-0.0059 | 0.3958+-0.0295 | 0.4653+-0.0045 | 0 | 0.3562+-0.0016 | 0.9918 | 0.780+-0.025 | 0.877+-0.016 | 0 |

c3 = 0 en todas: el pool reducido no contiene la verdad de c3 (E2 truth_in_pool c3 = 0.03); c3 solo es medible con el pool completo (PubChem).

Bootstrap pareado contra la primera entrada (honesta), sobre mrr_mean (845 moleculas): coconut=1 +0.0110 (0.0087, 0.0134); an1 +0.0537.. lo 0.0534; an3 lo 0.0889; an10 diff +0.1759 CI95 (0.1659, 0.1855). Nota: el IC es del mrr_mean global, no especifico de c2b.

E1-E4 (holdout s0): truth_in_pool c1 1.00, c2 0.935, c3 0.03, c2b 1.00. n_pool mediana c1 59, c2 50, c3 39, c2b 109.5. Azar mrr c1 0.19, c2 0.23, c3 0.010, c2b 0.195. E3 max_tanimoto de c2b: >=0.85: 3, 0.70-0.85: 33, 0.50-0.70: 105, <0.50: 59 -> 36/200 = 18% con max_tanimoto >= 0.7. E4 frac_in_coconut_in_pool (c2b) = 0.0.

Decision (criterio de salida): mejor analog = 10. c2b 0.4653 >= 0.0176 + 0.08 (diff +0.448), bootstrap lo = +0.166 > 0, c1 0.9177 vs 0.9152 (sin caida; R@25 c1 0.9959 -> 0.9918). Cumple -> DEFAULT_WEIGHTS = 'pop=1,coconut=0,lib=2,analog=10'. coconut=1 NO gana en c2b (0.0110 < 0.0176) -> coconut=0. Estimacion local mrr_lb_est 0.154 -> 0.356 (los datos locales no son el LB; c3 no medido).
Cautelas: (1) analog=10 es el borde de la grilla; la curva sigue subiendo (0.08, 0.18, 0.47), conviene explorar 30/100. (2) Con solo 18% de consultas c2b con vecino >= 0.7 (< 30%) el techo por vecindad es bajo segun la regla del brief, pero c2b ya sube a 0.47; el resultado es sospechosamente alto frente a E3 y debe confirmarse contra fuga (indice de validacion sin enveda-np-examples, verificar que la verdad c2b no este en el indice por otra fuente) antes de confiar en el LB. (3) Encoder de la Fase 2 sigue pendiente por la regla de E3.
Timing infer.py --local con analogos (test visible, 400 moleculas, 4 workers, analog=3): 224 s, max_rss 1.41 GB (hijos 4.37 GB) << 30 min.
Pool completo: no disponible en disco (solo candidates_reduced.parquet); Step 5 no ejecutado. Step 6 (LB) no ejecutado: requiere confirmacion del usuario.


## Fase 1.5 — arnés v2 y propagación de análogos

Job 2246689 (POOL=reduced, commit 5cd58bd, 32 CPU, 1h05m, amdcpu-hpc-03). Pool 698,624 filas (COCONUT + train; sin PubChem). Cinco holdouts v2 (semillas 0-4, `--n-c2b 200 --c3-neighbour-tanimoto 0.7`), cada uno con per_class {1: 245, 2: 200, 3: 200, 4: 200} (845 moléculas, ~2,260 espectros). Índice de análogos de validación: 359,226 vectores, 273,681 identidades (sin `enveda-np-examples`); Kaggle: 359,231. Reportes: `reports/validation_2026-11-20_reduced_job2246689.json`, `reports/diagnose_2026-11-20_reduced_job2246689.json`.

Resultados (media ± sd entre 5 semillas; tau 0.8). Bootstrap pareado contra la honesta, sobre todas las moléculas de los 5 holdouts (diff, IC95):

| config | c1 | c2 | c2b | c3 | mrr_lb_est | recall25 c2b | bootstrap vs honesta |
|---|---|---|---|---|---|---|---|
| honesta `coconut=0,analog=0` | 0.9152 ± 0.0056 | 0.1034 ± 0.0159 | 0.0176 ± 0.0024 | 0.0000 | 0.1544 ± 0.0016 | 0.171 | — |
| Fase 1 `coconut=1,analog=0` | 0.9208 ± 0.0062 | 0.1497 ± 0.0147 | 0.0110 ± 0.0024 | 0.0000 | 0.1523 ± 0.0019 | 0.111 | +0.0110 (+0.0087, +0.0134) |
| `analog=1` | 0.9214 ± 0.0062 | 0.2825 ± 0.0261 | 0.0795 ± 0.0101 | 0.0000 | 0.1832 ± 0.0041 | 0.443 | +0.0588 (+0.0534, +0.0642) |
| `analog=3` | 0.9231 ± 0.0059 | 0.3349 ± 0.0308 | 0.1816 ± 0.0172 | 0.0000 | 0.2294 ± 0.0079 | 0.644 | +0.0959 (+0.0889, +0.1029) |
| `analog=10` | 0.9177 ± 0.0059 | 0.3958 ± 0.0295 | 0.4653 ± 0.0045 | 0.0000 | 0.3562 ± 0.0016 | 0.877 | +0.1759 (+0.1659, +0.1855) |

recall25 por clase (c1 / c2 / c3): honesta 0.996 / 0.456 / 0; Fase 1 0.996 / 0.581 / 0; analog=1 1.000 / 0.729 / 0; analog=3 1.000 / 0.761 / 0; analog=10 0.992 / 0.780 / 0.

Diagnóstico del pool (E1-E4, holdout s0): `truth_in_pool` c1 1.000, c2 0.935, c3 0.030, c2b 1.000; `random_mrr` c1 0.191, c2 0.230, c3 0.010, c2b 0.195; mediana de `n_pool` c1 59, c2 50, c3 39, c2b 109.5. E3 `max_tanimoto` vs biblioteca: c2b {>=0.85: 3, 0.70-0.85: 33, 0.50-0.70: 105, <0.50: 59} → 36/200 = 18% de las consultas 2b con max_tanimoto >= 0.7; c2 {29, 53, 39, 79}; c3 {0, 2, 72, 126}; c1 {212, 6, 10, 17}. E4: `frac_in_coconut_in_pool` (clase 4) = 0.0.

Decisión (criterio de salida mecánico): mejor análogo = `analog=10`. c2b 0.4653 - 0.0176 = +0.4477 >= 0.08; bootstrap pareado lo = +0.1659 > 0 (pooled sobre las 4 clases; no hay bootstrap solo de c2b, pero con 1,000 consultas 2b y rr en [0,1] el semiancho del IC95 es <= 0.031, muy por debajo de +0.4477, así que lo(c2b) > 0); c1 0.9177 vs 0.9152 (no baja; margen permitido 0.005). → `DEFAULT_WEIGHTS = 'pop=1,coconut=0,lib=2,analog=10'`. `coconut=1` pierde en c2b (0.0110 < 0.0176, aunque gana en c2 porque ahí la verdad está garantizada en COCONUT) → coconut queda en 0. Fracción E3 2b >= 0.7 = 18% (< 30%): según el plan el techo del enfoque de análogos sería bajo, pero el arnés mide c2b 0.465; ver advertencias.

Advertencias: (1) El óptimo está en el borde de la rejilla (1, 3, 10): subir más podría mejorar; no explorado. (2) Pool reducido: el pool contiene las estructuras train (incluye las verdades 2b: `truth_in_pool` 1.0, mediana de 109 candidatos) y no tiene PubChem, así que c2b/c2 están inflados frente al pool completo (c3 0.03 en pool). Con PubChem la ganancia será menor; repetir con POOL=full antes de fiarse del número absoluto. (3) `truth_in_pool` c1 = 1.0: la comparación de fórmula por cadena exacta no muestra problema (c2 0.935 tampoco). (4) Timing infer.py con análogos (`analog=3`, 4 workers, test visible, pool reducido): 224 s, max_rss 1.41 GB + 4.37 GB hijos (<30 min). (5) La Clase 1 no sufre: mrr_c1 0.9177 con analog=10 (recall25 0.992 vs 0.996 honesta).

Step 5: no existe `data/artifacts/candidates.parquet` (solo el pool reducido) → "full pool not available"; no se repitió con POOL=full. Step 6 (submission / `kaggle datasets version`) NO ejecutado: requiere confirmación explícita del usuario.
