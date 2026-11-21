Vamos a implementar la **Fase 2 (encoder + ranker aprendido)** de CASMI 2026 (Kaggle, Enveda: MS/MS → estructura, MRR@25 sobre InChIKey14). Responde en español.

## Antes de nada
1. Lee `CLAUDE.md` y respétalo en todo momento: login node sin Python/pytest/unzip (todo por `sbatch`, cuenta `p082`, partición `cpu`; antes de enviar, `check_slurm.py` + `sbatch --test-only`; `squeue`/`sacct` como mucho cada 60 s), nada de `rm -r`/`nohup`/`curl | sh`, no desactivar TLS, no leer secretos, no tocar `kaggle_data/`, `envs/`, `nllb/`. Carga la skill `yuca-hpc-ops` antes de actuar en el clúster (usuario `jcastro`).
2. Lee, en este orden: `docs/CONTEXTO_YUCA.md`, `docs/superpowers/specs/2026-11-19-ruta3-hibrida-design.md` (el spec; la Fase 2 está en su tabla de fases), `reports/fase1_ledger.md` (sobre todo las secciones "Fase 1.5" y "Fase 1.5 con POOL=full") y `reports/lb_log.md`.
3. Trabaja en una rama nueva `fase2` creada desde `fase1-5` (que aún no está mergeada en `main`).

## Reglas que no se negocian
- Reproducibilidad: todo peso o artefacto lo genera código de este repo a partir de datos públicos registrados en `data/external/SOURCES.md`. NIST prohibido. Nada de intermedios de otros participantes.
- **Nunca** uses `in_train` (ni nada equivalente, como "el candidato viene de train") como feature.
- Decide con el arnés local (`scripts/run_validation.py`, 5 holdouts v2), no con el LB público (~125 moléculas, ±0.004 por molécula).
- TDD (test que falla → implementación → suite verde, por `jobs/casmi_tests.slurm`) y commits pequeños.
- No hagas submissions de Kaggle: consumen 1 de 5 diarias y requieren confirmación explícita del usuario. Kaggle no es alcanzable desde yuca; el usuario sube desde su laptop con el zip de `jobs/casmi_pack_submission.slurm`.

## Estado de partida (2026-11-21)
- Pool completo en `data/artifacts/candidates.parquet` (PubChem + COCONUT + train, 92 M filas; `pop = ln(1+n_sid) + ln(1+n_pmid)`). Librería en `data/artifacts/library`, índices de análogos `data/artifacts/analogs_val` (validación, sin enveda-np-examples) y `analogs_kaggle`, holdouts `data/artifacts/holdout_v2_s{0..4}` (845 moléculas: c1 245, c2 200, c3 200, c2b 200).
- Ranker actual (regla, `casmi/ranker.py::rank_molecule`): `score = pop·w_pop + in_coconut·w_coconut + lib_cos·w_lib + analog_score·w_analog`. Default `pop=1,coconut=0,lib=2,analog=100` (`kaggle/inference/infer.py`).
- Referencia local con el pool completo (media de 5 holdouts, job 2247012): **c1 0.914 / c2 0.458 / c2b 0.485 / c3 0 / `mrr_lb_est` 0.365** (`mrr_lb_est = 0.16·c1 + 0.45·c2b + 0.39·c3`).
- Diagnóstico: el problema es ordenar isómeros. Mediana de ~5.4 k candidatos por molécula en c2 y ~10.9 k en c2b (3.5 k con la misma fórmula); en c2 la verdad está en el top-25 en ~65–80 % de los casos, pero el MRR es 0.46.
- LB público: 0.166 (Fase 1), 0.227 (pool reducido, analog=10), **0.250 (pool completo, analog=100; la referencia actual)** (ver `reports/lb_log.md`). La 2b del arnés sobreestimó la ganancia de los análogos: en el LB se tradujo ~30 %.

## Alcance de la Fase 2
Escribe primero el plan con `superpowers:writing-plans` en `docs/superpowers/plans/2026-11-2X-fase2-encoder-ranker.md`, pídeme que lo revise, y luego ejecútalo con `superpowers:subagent-driven-development`. El plan debe cubrir:

0. **Arnés más honesto para la 2b** (antes de entrenar nada): hoy los vecinos espectrales pueden ser de la misma serie química que la verdad, lo que infla la 2b. Añade una variante en la que se excluyen los vecinos de la librería con Tanimoto ≥ umbral (p. ej. 0.85) contra la verdad, reporta ambas y úsala para decidir. Que el ranker aprendido no pueda explotar ese sesgo.
1. **2a — Ranker aprendido (LightGBM LambdaRank, CPU en yuca).** Por cada (molécula, candidato) del top-K del ranker actual (K≈200–500, medir el recall@K), features: coseno con la librería, `analog_score` y estadísticos de los vecinos (n, mcos máx/medio, Tanimoto máx con vecinos), `pop`, `n_sid`, `n_pmid`, `in_coconut`, error de masa, aducto/modo, número de candidatos con la misma fórmula, rango en el ranker actual. Entrena con los holdouts, **agrupando por identidad de la verdad (InChIKey14 de la métrica) con GroupKFold entre semillas**, porque las semillas comparten moléculas. Reporta MRR por clase out-of-fold frente a la referencia, con bootstrap pareado por clase. Integra el modelo en `rank_molecule` / `infer.py` detrás de un flag, con fallback al ranker de regla.
2. **2b — Encoder espectro → fingerprint (GPU).** Transformer sobre picos (m/z, intensidad, precursor, aducto) que predice el Morgan del candidato; entrenado solo con espectros permitidos de train, excluyendo las moléculas de los holdouts. Su similitud (coseno/Tanimoto) con cada candidato entra como feature del ranker 2a. Antes de decidir dónde entrenar, verifica opciones: Kaggle GPU (~30 h/semana, `kaggle kernels push` desde la laptop) o las MI210 de yuca (ROCm, **no CUDA**; PyTorch ROCm tiene que llegar como bundle desde fuera por el Fortinet; primero un job con `rocminfo`). Pregúntame si la decisión depende de algo que no puedas verificar.
3. **Inferencia en Kaggle:** presupuesto ≤ 9 h, internet off, CPU de 4 núcleos (~5.5 GB por worker hoy con el pool completo); el modelo y los pesos del encoder van al dataset de assets vía `scripts/stage_kaggle_assets.sh`.

## Criterio de salida (del spec)
Clase 2 local ≥ +0.10 sobre la referencia (c2 0.458 → ≥ 0.558) con IC del bootstrap > 0, sin bajar c1 más de 0.005, medido también en la variante honesta de la 2b. Registra todo en `reports/fase2_ledger.md` y actualiza `docs/CONTEXTO_YUCA.md` al cerrar.
