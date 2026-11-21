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

## Fase 1.5 — arnes v2 y propagacion por analogos (POOL=reduced)

**Estado: DECISION REVISADA (revision final): `DEFAULT_WEIGHTS = 'pop=1,coconut=0,lib=2,analog=0'` (honesta) en `kaggle/inference/infer.py`, pendiente de repetir con POOL=full.** Causa: analog=10 cumplio el criterio de salida SOLO en el pool reducido, donde pop == 0 para todos los candidatos (`build_candidates` fija n_sid=n_pmid=0 en filas COCONUT/train), asi que analog nunca se peso contra pop; la decision no es transferible al pool completo. analog=10 sigue seleccionable con `--weights 'pop=1,coconut=0,lib=2,analog=10'`. Decision original (controlador): `analog=10`. Aritmetica con el job 2246790 (5 holdouts, bootstrap pareado por clase vs honesta): c2b +0.4477 [+0.4259, +0.4703] >= +0.08 con lo > 0; c1 +0.0025 [-0.0035, +0.0083], sin caida mayor a 0.005 (la media pasa de 0.9152 a 0.9177); analog=30 queda excluido porque su c1 es -0.0058 (> 0.005 de tolerancia) aunque c2b sea +0.5915; analog=3 cumple pero con menor c2b; coconut=1 pierde en c2b (-0.0066) -> coconut=0. Cautelas: (1) pool reducido (COCONUT U train, ~109 candidatos por molecula 2b, sin PubChem): c2b/c2 inflados frente al pool completo, que no existe en disco; (2) sd entre semillas de c2b en analog=10 (0.0045) inusualmente bajo y desajuste con E3 (18% de 2b con max_tanimoto >= 0.7 vs c2b 0.465) sin explicar; (3) analog=10 no es un maximo, sino el mejor punto que cumple el criterio (la curva c2b sube hasta 30); (4) pool completo pendiente: repetir validacion con POOL=full antes de fiarse del LB.

Job 2246689 (commit 5cd58bd, 32 CPU, 1h05m, amdcpu-hpc-03): pool 698,624 filas (COCONUT + train; sin PubChem). Cinco holdouts v2 (semillas 0-4, `--n-c2b 200 --c3-neighbour-tanimoto 0.7`), cada uno con per_class {1: 245, 2: 200, 3: 200, 4: 200} (845 moleculas, ~2,260 espectros). Indices de analogos: validacion 359,226 vectores / 273,681 identidades (sin `enveda-np-examples`); Kaggle 359,231. Reportes: `reports/validation_2026-11-20_reduced_job2246689.json`, `reports/diagnose_2026-11-20_reduced_job2246689.json`. Valores: media +- sd entre las 5 semillas (tau 0.8).

| config | c1 | c2 | c2b | c3 | mrr_lb_est | R@25 c1 / c2 / c2b / c3 |
|---|---|---|---|---|---|---|
| HONESTA `coconut=0,analog=0` | 0.9152 +- 0.0056 | 0.1034 +- 0.0159 | 0.0176 +- 0.0024 | 0 | 0.1544 +- 0.0016 | 0.996 / 0.456 / 0.171 / 0 |
| Fase 1 `coconut=1,analog=0` | 0.9208 +- 0.0062 | 0.1497 +- 0.0147 | 0.0110 +- 0.0024 | 0 | 0.1523 +- 0.0019 | 0.996 / 0.581 / 0.111 / 0 |
| `analog=1` | 0.9214 +- 0.0062 | 0.2825 +- 0.0261 | 0.0795 +- 0.0101 | 0 | 0.1832 +- 0.0041 | 1.000 / 0.729 / 0.443 / 0 |
| `analog=3` | 0.9231 +- 0.0059 | 0.3349 +- 0.0308 | 0.1816 +- 0.0172 | 0 | 0.2294 +- 0.0079 | 1.000 / 0.761 / 0.644 / 0 |
| `analog=10` | 0.9177 +- 0.0059 | 0.3958 +- 0.0295 | 0.4653 +- 0.0045 | 0 | 0.3562 +- 0.0016 | 0.992 / 0.780 / 0.877 / 0 |

c3 = 0 en todas: el pool reducido casi no contiene la verdad de c3 (E2 truth_in_pool c3 = 0.03); c3 solo es medible con el pool completo.

Bootstrap pareado contra la honesta (job 2246689): fue sobre TODAS las moleculas de los 5 holdouts juntas (4,225 moleculas, las 4 clases mezcladas; c3 y c1 aportan diferencias ~0), no especifico de c2b: coconut=1 +0.0110 (0.0087, 0.0134); analog=1 +0.0588 (0.0534, 0.0642); analog=3 +0.0959 (0.0889, 0.1029); analog=10 +0.1759 (0.1659, 0.1855). No se puede leer como IC de c2b. Una cota para c2b (1,000 consultas, diferencia pareada en [-1, 1]): semiancho IC95 <= 1.96/sqrt(1000) = 0.062. `scripts/run_validation.py` ahora tambien reporta el bootstrap por clase (`bootstrap_vs_first_by_class`, c1/c2/c3/c2b); los numeros por clase estan en la tabla del job 2246790 (abajo).

E1-E4 (holdout s0): truth_in_pool c1 1.00, c2 0.935, c3 0.03, c2b 1.00 (la comparacion de formula por cadena exacta no muestra problema). n_pool mediana c1 59, c2 50, c3 39, c2b 109.5. Azar mrr c1 0.19, c2 0.23, c3 0.010, c2b 0.195. E3 max_tanimoto de c2b: >=0.85: 3, 0.70-0.85: 33, 0.50-0.70: 105, <0.50: 59 -> 36/200 = 18% con max_tanimoto >= 0.7 (< 30%, techo por vecindad bajo segun el brief). E4 frac_in_coconut_in_pool (c2b) = 0.0.

Criterio de salida (version del job 2246689, antes de los controles): analog=10 cumpliria (c2b 0.4653 >= 0.0176 + 0.08, diff +0.448; bootstrap global lo +0.166; c1 0.9177 vs 0.9152 sin caida; coconut=1 no gana en c2b -> coconut=0). PERO el resultado esta sin resolver: el sd entre semillas de c2b (0.0045) es ~5 veces menor que el esperado (~0.02-0.03) y c2b es sospechosamente alto frente a E3; ademas en el pool reducido (COCONUT U train) las verdades 2b nunca estan en COCONUT (E4 = 0), por lo que el analog_score podria premiar "se parece a la biblioteca de entrenamiento". Cautelas adicionales: analog=10 es el borde de la rejilla (0.08, 0.18, 0.47; no se exploro 30/100); sin PubChem c2b/c2 estan inflados frente al pool completo; el pool completo no existe en disco (solo candidates_reduced.parquet) -> Step 5 no ejecutado. Step 6 (LB) no ejecutado: requiere confirmacion del usuario.

Timing infer.py --local con analogos (test visible, 400 moleculas, 4 workers, analog=3, pool reducido): 224 s, max_rss 1.41 GB (hijos 4.37 GB) << 30 min.

### Validacion repetida con bootstrap por clase (job 2246790, commit d4e1fc4, 52 min, holdouts v2 s0-s4, pool reducido, `--analogs analogs_val`)

Honesta PRIMERA (linea base del bootstrap), luego Fase 1, luego analog en {3, 10, 30}; coconut=0, lib=2, pop=1. Reporte: `reports/validation_2026-11-20_reduced_val_job2246790.json`. Los numeros por configuracion coinciden con el job 2246689 (deterministico). Media +- sd entre 5 semillas; bootstrap pareado vs honesta por clase: diff [lo, hi] (c1 n=1,225; c2b n=1,000; 2,000 remuestreos).

| config | c1 | c2 | c2b | mrr_lb_est | R@25 c1 / c2b | bootstrap c1 vs honesta | bootstrap c2b vs honesta |
|---|---|---|---|---|---|---|---|
| honesta `coconut=0,analog=0` | 0.9152 +- 0.0056 | 0.1034 +- 0.0159 | 0.0176 +- 0.0024 | 0.1544 +- 0.0016 | 0.996 / 0.171 | — | — |
| Fase 1 `coconut=1,analog=0` | 0.9208 +- 0.0062 | 0.1497 +- 0.0147 | 0.0110 +- 0.0024 | 0.1523 +- 0.0019 | 0.996 / 0.111 | +0.0056 [+0.0027, +0.0091] | -0.0066 [-0.0084, -0.0050] |
| `analog=3` | 0.9231 +- 0.0059 | 0.3349 +- 0.0308 | 0.1816 +- 0.0172 | 0.2294 +- 0.0079 | 1.000 / 0.644 | +0.0079 [+0.0030, +0.0129] | +0.1640 [+0.1486, +0.1811] |
| `analog=10` | 0.9177 +- 0.0059 | 0.3958 +- 0.0295 | 0.4653 +- 0.0045 | 0.3562 +- 0.0016 | 0.992 / 0.877 | +0.0025 [-0.0035, +0.0083] | +0.4477 [+0.4259, +0.4703] |
| `analog=30` | 0.9094 +- 0.0057 | 0.4325 +- 0.0311 | 0.6091 +- 0.0167 | 0.4196 +- 0.0075 | 0.990 / 0.940 | -0.0058 [-0.0136, +0.0017] | +0.5915 [+0.5692, +0.6142] |

c2 (n=1,000) vs honesta: analog=3 +0.2314 [+0.2113, +0.2527]; analog=10 +0.2924 [+0.2703, +0.3151]; analog=30 +0.3291 [+0.3061, +0.3533]; Fase 1 +0.0463 [+0.0383, +0.0550]. c3 = 0 y bootstrap c3 = 0.0000 en todas (pool reducido). Lectura: el IC de c2b vs honesta es > 0 para todos los analog (lo +0.149 / +0.426 / +0.569), c1 no baja en ninguno mas de 0.005 respecto a la honesta (analog=30: -0.0058, IC incluye 0; analog=10: +0.0025). La curva en c2b sigue subiendo en 30 (0.18 -> 0.47 -> 0.61), asi que el optimo no esta acotado por esta rejilla.

### Controles de analogos (job 2246789, holdout v2 s0, `scripts/analog_controls.py`, ejecutado en d4e1fc4 (script en cf29fd6); permutacion = DERANGEMENT)

La version anterior (job 2246770) permutaba con `rng.permutation` dentro de bloques de 10, que deja ~10% de las consultas con sus propios vecinos; ahora `permute_in_blocks` es un desplazamiento ciclico aleatorio de 1..len-1 dentro de cada bloque (bloque restante de tamano 1 se une al anterior), probado para que ningun p[k] == k. 200 moleculas 2b, indice `analogs_val`, n_neigh medio 12.0. Con vecinos reales: c2b 0.0169 (honesta) / 0.1685 (analog=3) / 0.4626 (analog=10), igual que la validacion de s0.

Control negativo (vecinos de OTRA molecula 2b de masa parecida; semillas 0, 1, 2):

| config | c2b real | c2b permutado (s0 / s1 / s2) | media permutada |
|---|---|---|---|
| honesta | 0.0169 | — | — |
| analog=3 | 0.1685 | 0.0289 / 0.0234 / 0.0281 | 0.0268 |
| analog=10 | 0.4626 | 0.0333 / 0.0281 / 0.0326 | 0.0313 |

Con derangement, analog=10 cae de 0.4626 a 0.031 (honesta 0.017): desaparece ~97% de la ganancia (0.4457 -> 0.0144); el residuo sobre la honesta es +0.014 (analog=3: +0.010). Era el sesgo de la permutacion anterior (consultas conservando sus vecinos) lo que daba el "+0.07 residual". Ranks de la verdad (analog=10, real): 1: 59, 2: 34, 3: 20, 4-5: 21, 6-10: 27, 11-25: 20, >25: 19; permutado (s0): 1: 1, 2: 0, 3: 4, 4-5: 4, 6-10: 10, 11-25: 33, >25: 148. rr por molecula (reales y permutados) en `runs/2246789/rr_*.json`.

Chequeos de fuga (analog=3 y 10): 0 de 200 con vecino de identidad = verdad (tampoco por ik14; assert duro, paso). `tanimoto_eq_1` ahora solo se reporta: 1 molecula, h4_0086 (Tanimoto 1.0 con un vecino de identidad e ik14 distintos: isomero con la misma huella Morgan r2 2048, no es fuga). Diagnostico informativo (nunca feature): la verdad esta en train 100% y en COCONUT 0%; rank-1 en train 100% y en COCONUT 1.5% -> en el pool reducido in_train no discrimina. rank-1 es la verdad 29.5% (analog=10); si es falso, 33% es una estructura vecina (23.5% global). analog_score mediano verdad 0.292 vs rank-1 0.269; el rank-1 supera a la verdad en score en 27%.

Interpretacion: la ganancia de analog en c2b es analogia espectral con la propia molecula (permutar vecinos la elimina casi por completo), no un proxy de in_train ni de "se parece a la biblioteca"; quedan sin explicar el sd bajo entre semillas de c2b en analog=10 (0.0045; analog=30 tiene 0.0167) y el desajuste con E3, y el nivel absoluto depende del pool reducido (~109 candidatos por molecula, todos de train). DEFAULT_WEIGHTS sigue en la honesta (provisional); decide el coordinador.

## Fase 1.5 con POOL=full (PubChem + COCONUT + train)

Datos: archivos de PubChem Extras copiados a mano por el usuario, verificados (gzip -t, sha256) en el job 2246999 y registrados en `data/external/SOURCES.md`. Job 2247000 (phase1, commit 55e70cb, 10 min): pool de 92,004,192 filas (73 s, MaxRSS 81 GB). Job 2247001 (phase15, 1h23m): 5 holdouts v2 sobre el pool completo (`holdout_v2_s{0..4}`, 845 moleculas cada uno). Job 2247012 (commit 896c226): grilla extendida. Media +- sd en 5 semillas, tau 0.8, `--analogs analogs_val`.

E1-E4 (s0): candidatos por molecula (mediana) c1 5,637 / c2 5,428 / c3 5,308 / c2b 10,876 (reducido: 59 / 50 / 39 / 110). Misma formula c2b 3,555 (reducido 51). Azar c2b 0.005 (reducido 0.195). truth_in_pool c3 0.09.

| config | c1 | c2 | c2b | mrr_lb_est | bootstrap vs honesta: c1 / c2 / c2b |
|---|---|---|---|---|---|
| honesta `pop=1,lib=2,analog=0` | 0.906 | 0.259 | 0.001 | 0.145 | — |
| `coconut=1` | 0.907 | 0.308 | 0.001 | 0.146 | +0.001 / +0.049 / 0.000 |
| `analog=1` | 0.909 | 0.276 | 0.001 | 0.146 | +0.003 / +0.017 / +0.000 |
| `analog=3` | 0.909 | 0.303 | 0.002 | 0.146 | +0.003 / +0.045 / +0.001 |
| `analog=10` | 0.913 | 0.379 | 0.020 | 0.155 | +0.007 / +0.120 / +0.019 |
| `analog=30` | 0.926 | 0.456 | 0.265 | 0.267 | +0.020 / +0.198 / +0.264 |
| **`analog=100`** | **0.914** | **0.458** | **0.485** | **0.365** | +0.008 [-0.001, +0.017] / +0.199 / +0.484 [+0.460, +0.510] |
| `analog=300` | 0.899 | 0.404 | 0.495 | 0.367 | -0.007 / +0.145 / +0.494 |
| `pop=0.3,analog=10` | 0.927 | 0.439 | 0.260 | 0.265 | +0.022 / +0.180 / +0.259 |
| `pop=0.3,analog=30` | 0.919 | 0.444 | 0.467 | 0.357 | +0.013 / +0.185 / +0.466 |
| `pop=0,analog=10` | 0.913 | 0.277 | 0.383 | 0.318 | +0.007 / +0.018 / +0.382 |

Lectura: `pop` = ln(1+n_sid) + ln(1+n_pmid) llega a ~20 y `analog_score` esta en [0, 1], asi que con analog <= 10 el prior de popularidad entierra a los productos naturales raros entre miles de isomeros. Con analog 30-100 los analogos ordenan y `pop` desempata; `pop=0` pierde en c2 (el prior si sirve para la Clase 2). analog=300 empieza a costar c1 y c2.

Ruling: `DEFAULT_WEIGHTS = 'pop=1,coconut=0,lib=2,analog=100'` (commit 6bbf7a1) — cumple el criterio de salida (c2b +0.484 con lo > 0; c1 +0.008, sin caida) y tiene la mejor c2 junto con analog=30; analog=300 da +0.002 de mrr_lb_est a costa de c1 -0.015 y c2 -0.054 — si es demasiado, analog=30 es la alternativa conservadora (mejor c1 y mrr_mean). Cautelas: misma sobreestimacion de 2b que en el pool reducido (en el LB se tradujo ~30%); sd de c2b otra vez baja (0.015). Inferencia con analogos y pool completo: 389 s el test visible con 4 workers, ~5.5 GB por worker (job 2247001).
