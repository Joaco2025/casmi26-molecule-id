# Contexto para continuar en yuca

Escrito el 2026-11-20 al cerrar la sesión del laptop; actualizado el 2026-11-21 al cerrar la Fase 2 (sección 9) y el 2026-11-23 con el estado de la Fase 3 (sección 10) y el 2026-11-24 con la auditoría (sección 12, **la más reciente: empieza por ahí**). Es la memoria de trabajo del proyecto: léelo completo antes de actuar.

## 1. Quién, dónde, qué

- **Usuario:** en yuca trabaja como **`jcastro`**. La skill `yuca-hpc-ops` se escribió para `owen`: donde diga "Owen", entiende "el usuario de esta sesión (jcastro)". El hook del guardarraíl toma el usuario del login real.
- **Proyecto:** `~/casmi26/` = `/lustre/home/jcastro/casmi26/` (`CASMI_ROOT`). El repo está en `code/`, el entorno offline en `bundle/` y los datos en `data/` (`code/data` es un enlace a `../data`).
- **Copia compartida con gcons (desde 2026-11-25):** `data/`, `bundle/`, `pydeps/` y `external_code/` de `~/casmi26` son enlaces a `/lustre/proyectos/p082/casmi26/` (grupo p082; jobs `casmi_share_p082*.slurm` y `casmi_share_migrate.slurm`, job 2248997). Todo lo que escriben los jobs en `data/` cuenta contra la cuota de p082 (700 GB compartidos). gcons trabaja con `CASMI_ROOT=/lustre/proyectos/p082/casmi26` y su propio `code/` ahí; guía en `docs/COLABORAR_GCONS.md`. Los directorios viejos quedaron en `~/casmi26/_to_delete/migrated_20261125_141452/` (26 GB) para que el usuario los borre a mano.
- **Kaggle:** usuario `jqnx25`. Competencia `enveda-CASMI26-molecule-id-mass-spectra`, con deadline final el **2026-12-14 23:59 UTC**; la inscripción y la fusión de equipos cierran el 12-07. Hay 5 submissions diarias y se eligen 2 finales.
- **Tarea:** a partir de los espectros MS/MS (timsTOF) de una molécula, entregar hasta 25 SMILES ordenados. La métrica es MRR@25 sobre el InChIKey14, con canonicalización de tautómeros y RDKit 2026.03.3. El test oculto tiene ~400 moléculas y ~1,500 espectros, en tres clases:
  - Clase 1: con espectros públicos.
  - Clase 2: en PubChem o COCONUT, sin espectros.
  - Clase 3: estructura nueva.
- **Restricciones de la competencia:**
  - **Inferencia:** notebook de ≤ 9 h, sin internet.
  - **Datos externos:** se permiten si son públicos y gratuitos (CC-BY-NC incluido); NIST está prohibido.
  - **Reproducibilidad:** todo peso o intermedio usado necesita su código generador. Si no, la submission puede ser **eliminada del leaderboard** (foro, hilos 748882 y 756893).

## 2. Lo que investigamos (detalle en `research/`)

- `research/analisis_notebooks.md`, `research/forum_digest.md` (174 hilos) y `research/github_sota.md`. Los notebooks públicos descargados están en `research/notebooks/` y los hilos crudos en `research/forum/`.
- **Monocultivo:** ~90% de los notebooks públicos ≥ 0.46 son el mismo pipeline (assets de dmitriigluzdov, modelo neural de sanpier y capas de reranking), con techo de ~0.495–0.498. Ningún miembro del top-10 publica notebooks.
- **Tablero (2026-11-19):** el líder tenía 0.552 y el oro estaba en ~0.503–0.507. El público usa ~125 moléculas, así que 1 molécula vale ~0.004.
- **Ajustar parámetros ya no rinde** (el mejor dio +0.006). Lo que movió el tablero fueron señales nuevas: candidatos generados, la red entre espectros del test, re-rankers de fragmentos y forward models (ICEBERG/GLACIER).
- **Dónde está el margen:**
  - isómeros con la misma fórmula: ~95% del gap de la Clase 2;
  - Clase 3: nadie ha demostrado ganancias en el tablero;
  - métodos poco explotados: FRIGID (autorizado por el host), MIST + decoder de fingerprint a estructura, espectro → embedding de un modelo de lenguaje químico, y FraGNNet.

## 3. Decisión: ruta 3 híbrida

Spec: `docs/superpowers/specs/2026-11-19-ruta3-hibrida-design.md`. Un pipeline **propio y 100% reproducible**, más señales nuevas donde está el margen. Fases:

| Fase | Estado |
|---|---|
| 1 Fundaciones (métrica, librería espectral, pool PubChem∪COCONUT con prior propio, holdout de 3 clases, ranker base, kernel de Kaggle) | **hecha** (plan `docs/superpowers/plans/2026-11-19-fase1-fundaciones.md`, ledger `reports/fase1_ledger.md`) |
| 2 Encoder de espectros multi-cabeza (fingerprint + InfoNCE) + LightGBM LambdaRank | **hecha** (2026-11-21; criterio de salida CUMPLE en std y honest; plan `docs/superpowers/plans/2026-11-21-fase2-encoder-ranker.md`, ledger `reports/fase2_ledger.md`, sección 9 de este doc) |
| 3 Juez de isómeros con forward model + red test-test | **en curso** (sección 10): hechos el arnés v3/v3.1/v3.2, los candidatos generados (`ltr_gen`), la fragmentación in silico y el barrido de encoders; el forward model no se ha empezado; la red test-test no dio ganancia |
| 4 Clase 3: FRIGID + análogos con más padres | adelantada en parte dentro de la Fase 3 (generación por ediciones y decoder de novo propio); FRIGID pendiente |
| 5 Ensamble, presupuesto ≤ 9 h, 2 finales reproducibles | 12-11 a 12-14 |

## 4. Estado de la Fase 1

- **Código:** paquete `casmi/` (métrica, química, espectros, datos, librería, candidatos, ranker, validación, submit). Scripts en `scripts/` y kernel en `kaggle/inference/infer.py`. Hay 60 tests en verde (`.venv/bin/pytest -q`, pero en yuca **solo dentro de un job**).
- **Validación local** con el pool reducido (COCONUT + train, sin PubChem), tau 0.8: Clase 1 **0.9145**, Clase 2 **0.127**, Clase 3 **0**, media 0.347. La Clase 2 está baja porque falta el prior de popularidad de PubChem.
- **Kaggle:**
  - Dataset privado `jqnx25/casmi26-ruta3-assets` (pool reducido) y kernel `jqnx25/casmi26-ruta3-infer` v2, que corre en CPU en 198 s.
  - Submission **ref 58597662**, enviada el 2026-11-20 por orden del usuario. Público: **0.166** (ver `reports/lb_log.md`): el test oculto parece ser casi todo Clase 2/3, así que el margen está ahí.
- **Revisión final:** se corrigieron, con tests, el fallback con tautómeros, la búsqueda por modo de ionización, los isotopólogos de PubChem y el sesgo del holdout. Los menores diferidos están en el ledger.
- **Sesgo del arnés:** en las Clases 2 y 3 la verdad siempre es de train y de COCONUT. **Nunca uses `in_train` como feature** (lo protege `test_ranking_ignores_in_train_flag`).

## 5. Cómo operar en yuca (obligatorio)

Carga la skill `yuca-hpc-ops` antes de tocar el clúster y respeta sus niveles de riesgo.

- **Nada pesado en el login:** ni Python, ni pytest, ni unzip. Todo va por `sbatch` en la partición `cpu`, cuenta `p082`, con logs en `code/logs/`, y antes se pasa `python3 .claude/hooks/check_slurm.py jobs/X.slurm` y `sbatch --test-only`.
- **Red:** el Fortinet de UniSon inspecciona HTTPS. **Nunca desactives TLS.** Si algo falla por certificado, para y reporta.
- **Kaggle desde yuca (verificado 2026-11-22, job 2247503):** login y nodos de cómputo alcanzan la API de Kaggle, GCS y PyPI con TLS verificado (bundle del sistema `/etc/pki/tls/certs/ca-bundle.crt`). kaggle CLI 2.2.5 está en `$CASMI_ROOT/kaggle-cli-venv` (venv aparte, no toca `.venv`). Se usa **solo por job**: `sbatch jobs/kaggle_cli.slurm <args de kaggle>` (datasets version, kernels push/status, competitions submissions). `competitions submit -k jqnx25/<kernel> -v <N> -f submission.csv -m ...` exige `sbatch --export=ALL,KAGGLE_SUBMIT_OK=1` y **cada submission requiere confirmación explícita del usuario**. Token instalado en `~/.kaggle/access_token` (600) con `jobs/kaggle_install_token.slurm`; Claude no lo lee. Comprobado con `competitions submissions` (job 2247509). kaggle 2.2.5 necesita `six` aparte (ya instalado por `jobs/kaggle_net_probe.slurm`).
- **Borrar:** no se borra con `rm -r`; se mueve a `_to_delete/` y el usuario decide.
- **Verificar un candidato antes de enviarlo (desde 2026-11-26):** `export VERIFY_ARGS="--assets kaggle/assets/V --model data/artifacts/M --infer-log logs/inf_J.out --tests-log logs/t-full_J.out --delta reports/lessons/X.json --delta-ref V_MEJOR [--kernel-log ../runs/J/kernel_output/casmi26-ruta3-infer.log]"; sbatch jobs/casmi_verify_candidate.slurm` (o `--diagnostic "<decisión>"` en lugar de `--delta`). `scripts/verify_candidate.py` revisa de una vez la regla de envío de `CLAUDE.md`: tests, paridad código y modelo con los assets, `prior` del log contra `prior.json`, `submission valid` y WARNING inesperados, tiempo proyectado (yuca × 9; fase3h tardó 8.7× más en Kaggle), Δ contra la **mejor** enviada según `lb_log` (alguna clase del arnés con IC > 0 y ni c1 ni c2 popular con IC < 0), no repetida (contenido de los assets), anotada en `lb_log` y reserva diaria. Escribe `reports/verify/<versión>.md` y `.json` (sin sobrescribir). Veredicto: `NO LISTO`, `LISTO PARA CORRER EL KERNEL` o `LISTO PARA ENVIAR`. No envía nada. Probado con fase3h: todo en verde salvo `motive` (lo mismo que la evaluación manual); su score fue 0.343, frente a 0.346 de la base.

| job | qué hace | recursos |
|---|---|---|
| `jobs/casmi_setup.slurm` | crea `code/.venv` offline desde `bundle/` (Python 3.12 portable + uv + wheels), enlaza `code/data` y corre los tests | 4 CPU, 8 GB, 30 min |
| `jobs/casmi_phase1.slurm` | librería, pool, holdout, validación y timing; `POOL=reduced` (sin PubChem) o `POOL=full` | 32 CPU, 96 GB, 6 h |
| `jobs/casmi_fetch_external.slurm` | intenta bajar PubChem (~13 GB) desde un nodo de cómputo; **nivel 2**, pide aprobación; si el certificado falla, se detiene | 4 CPU, 6 h |

## 6. Siguientes pasos, en orden

1. `sbatch jobs/casmi_setup.slurm` y confirmar que pasan los 60 tests.
2. `POOL=reduced sbatch jobs/casmi_phase1.slurm` para reproducir los números locales en yuca.
3. **PubChem:** probar `jobs/casmi_fetch_external.slurm`, con aprobación. Si el Fortinet lo bloquea, el usuario baja `scripts/download_external.sh` fuera de UniSon y copia `data/external/` (~7 GB). Luego `sbatch jobs/casmi_phase1.slurm` con `POOL=full`.
4. Llevar el pool completo al laptop y versionar el dataset de Kaggle: `scripts/stage_kaggle_assets.sh` y luego `kaggle datasets version`. Hacer una submission solo con confirmación.
5. **Fase 2, en las GPUs MI210 de yuca** (ROCm 7.2, **no CUDA**):
   - Escribir primero el plan con `superpowers:writing-plans`.
   - Los wheels de PyTorch ROCm deben llegar en un bundle desde fuera, porque el Fortinet bloquea descargas.
   - Antes de instalar PyTorch, verifica la versión de ROCm con un job en el nodo GPU (`rocminfo`).
   - Para entrenar, un job de 1 GPU (más es nivel 2).
   - Los pesos resultantes deben ser reproducibles: código de entrenamiento en el repo y datos permitidos.

## 7. Skills y herramientas instaladas

- **Skills del proyecto** en `.claude/skills/`:
  - `yuca-hpc-ops`, con un hook que acepta `YUCA_GUARD_USER`;
  - 123 skills tabulares de ds-skills;
  - 12 `kaggle-*` de Olix (más 3 agentes en `.claude/agents/`);
  - `kaggle` de shepsci;
  - `kaggle-top-solutions`: biblioteca de 7,237 write-ups ganadores en `vendor/`.
- **Procedencia y revisión de seguridad:** `docs/vendor-skills.md`.
- **Grandmaster** (`vendor/claude-code-kaggle-grandmaster/`) **no está instalado**: sus hooks alteran los kernels que se empujan a Kaggle. Si el usuario lo quiere: `/plugin marketplace add ./vendor/claude-code-kaggle-grandmaster`.
- **Superpowers:** si está disponible en yuca, úsalo para planear (`writing-plans`) y ejecutar con TDD.

## 8. Memoria del laptop

Copia en `docs/context/memory/`: preferencias y hechos guardados durante la sesión, como usar solo la API oficial de Kaggle y la referencia de yuca.

## 9. Estado de la Fase 2 (cerrada el 2026-11-21)

**Resultado:** ranker LightGBM LambdaRank (M2, con features del encoder) sobre candidatos del pool completo. `mrr_lb_est` local 0.3646 (regla) -> 0.4095 (std) / 0.4105 (honest); c2 +0.12 (std) / +0.16 (honest) sobre la regla, c1 0.9174 (>= 0.9137). Veredicto: **CUMPLE** en ambas variantes. Proyección al LB: ~0.250 + ~0.013 (aproximada: en la Fase 1.5 solo ~30 % de la ganancia local llegó al LB). Detalle en `reports/fase2_ledger.md`.

- **Inferencia:** `DEFAULT_RANKER = 'ltr'`; cascada `ltr_enc -> ltr -> rule` (cada salto deja `WARNING fallback`). El encoder corre en un subproceso (`predict_encoder.py`, CPU). El padre nunca importa lightgbm (deadlock libgomp tras fork). Timing en 4 CPU: 400 moléculas visibles en 342 s; holdout s0 (845) en 919 s.
- **Dependencias (`pydeps`):** `$CASMI_ROOT/pydeps` + `casmi_pydeps.pth` (instalado por jobs, no desde el login): lightgbm 4.7.0, narwhals 2.27.1, scipy, torch 2.8.0+rocm6.4 (funciona en las MI210), setuptools. En Kaggle, lightgbm y narwhals van en `pylib/` del dataset.

### Jobs nuevos

| job | qué hace | resultado |
|---|---|---|
| 2247054 | holdouts honestos (`holdout_v2h_s*`) + validación std/honest analog=100 | reproduce la ref: c1 0.9137 / c2 0.4579 / c2b 0.4854 / lb 0.3646; honest c2 0.4394 / lb 0.3640 |
| 2247069 | dataset LTR (primer intento) | **falló**: `pd.concat` con `attrs` de fps numpy (ValueError) |
| 2247098 | dataset LTR `ltr_data_2247098` (K=500, recall@1000 c2 0.893) | 1 h 21 min |
| 2247101 | encoder, 20 épocas en 1 MI210 | 39 min; mejor época 18: val_cos 0.631, val_tani 0.3725 |
| 2247111 | LTR sin encoder (M1) | 1 h 31 min; honest lb 0.4015 |
| 2247113 | LTR con encoder (M2) + dataset `ltr_data_enc_2247113` | 1 h 33 min; honest lb 0.4105; veredicto CUMPLE |
| 2247143 | M2 vs M1, bootstrap pareado por clúster | c2b +0.020 [+0.010, +0.030]; all +0.006/+0.007 con IC > 0 |
| 2247151 | timing de inferencia | **colgó** (libgomp en el fork); corregido en 553cd01 |
| 2247190 | timing de inferencia (corregido) | 342 s / 919 s; `submission valid` |
| 2247205 | empaquetado de la submission | zip 2.68 GB |
| 2247225 / 2247226 | re-empaquetado con el código final (v2026-11-21-fase2b) y timing de verificación | zip 2.68 GB; test 400 mol en 343 s, válido |

### Artefactos nuevos (`data/artifacts/`, no versionados)

- `holdout_v2h_s*` (holdouts honestos, 5 semillas); `ltr_data_2247098` (candidatos+features); `enc_pred_2247113` y `ltr_data_enc_2247113` (+ features del encoder); `encoder_excl.json` (identidades excluidas del entrenamiento del encoder); `encoder/` (mejor época); `ltr_noenc/` (M1) y `ltr_enc/` (M2).
- Kaggle (**usar este**): `kaggle/assets/v2026-11-21-fase2b` y `runs/2247225/casmi26_submission_v2026-11-21-fase2b.zip` (2.68 GB, código final tras la revisión: paridad 0/4225, job 2247214). El zip anterior `runs/2247205/...fase2.zip` queda obsoleto. **Subido y enviado el 2026-11-22 desde yuca:** dataset `jqnx25/casmi26-ruta3-assets` nueva versión (job 2247511), kernel v5 (job 2247514), submission **58734378 → 0.293** público.

### Siguientes pasos (históricos; los vigentes están en la sección 10)

1. **Fase 3** (juez de isómeros + red test-test): en curso, ver la sección 10. No se escribió plan en `docs/superpowers/plans/`; el trabajo está en los informes `reports/fase3_*.md` y `reports/harness_v3.md`.
2. **Submission de la Fase 2: HECHA** (58734378, 0.293, ver `reports/lb_log.md`). Flujo desde yuca: `jobs/kaggle_cli.slurm datasets version ...` → `jobs/kaggle_kernel_run.slurm <kernel dir>` (push + espera + log) → `sbatch --export=ALL,KAGGLE_SUBMIT_OK=1 jobs/kaggle_cli.slurm competitions submit ... -v <N>` → `jobs/kaggle_wait_submission.slurm <ref>`. Texto anterior: se sube y se envía desde yuca con `jobs/kaggle_cli.slurm` (o desde el laptop) cuando el usuario haya puesto su token. Requiere su **confirmación explícita** (consume 1 de 5 diarias). Cuando haya LB, anotarlo en `reports/lb_log.md` y comparar con la proyección ~0.263.
3. Preguntas abiertas al usuario (ledger, Task 12): (a) umbral honesto 0.85 apenas esconde nada, considerar 0.6-0.7; (b) ~40 % de la ganancia de c2 viene del atajo `in_coconut` del arnés (c2b no); (c) el encoder llegó a su mejor época en 18/20: entrenar más es un experimento barato; (d) falta la sanidad in-sample del camino de Kaggle (no hay scorer de submissions).
4. Pendiente de aprobación: añadir los hechos de GPU (driver 6.12.12, ROCm 6.4.3/7.2.2, `gpu:MI210:2` por nodo, torch 2.8.0+rocm6.4 desde pydeps, encoder 20 épocas = 39 min) a `.claude/skills/yuca-hpc-ops/references/entorno-yuca.md`.

## 10. Estado de la Fase 3 (en curso; escrito el 2026-11-23)

**En una línea:** el mejor público es **0.353** (Fase 3g-ICE: fase3g + ICEBERG en GPU, kernel `casmi26-gpu-infer` v3, 59025810, 2026-11-28), +0.007 sobre el 0.346. Soltar el líder de ICEBERG (59061000) dio 0.349: −0.004, dentro del ruido. El diagnóstico MULTIPLEX (59081101, el 0.353 + overlay de rank 1) dio 0.354: neutro (+0.001). El diagnóstico «solo rank 1» (59132439) dio 0.275: los puestos 2–25 valen 0.078 y se protegen. Antes: **0.346** (Fase 3g, ranker entrenado con la mezcla v2h ∪ v3.1 y 500 rondas, 58898379, 2026-11-25): +0.025 sobre el 0.321, el primer salto grande desde selG. Añadir el panel timsTOF al entrenamiento (Fase 3h, 58920399) dio 0.343: neutro. El diagnóstico `lib_hit` (58889500) dio 0.103: 0.218 del 0.321 viene de moléculas sin hit de librería. Antes: 0.321 (Fase 3e, selG sin prefijo de librería, 58834990, 2026-11-24): +0.001 sobre selG (0.320, 58792113), cuando se esperaba +0.015 a +0.03. El diagnóstico COCONUT primero (58804671) dio 0.310: −0.010, entre las dos hipótesis. Antes: 0.301 (Fase 3b, G-frag-top100 con pop, 58780886). Antes: **0.293** (Fase 2b, M2). La submission de la Fase 3a (G-nopop) bajó a **0.275** cuando el arnés esperaba +0.022. La mejora de fragmentación (+0.041 local) está integrada en inferencia con paridad 0/845; su variante con pop es la que dio 0.301.

### Leaderboard (detalle en `reports/lb_log.md`)

| fecha | ref | qué | público |
|---|---|---|---|
| 11-20 | 58597662 | Fase 1 | 0.166 |
| 11-20 | 58636666 | Fase 1.5, análogos | 0.227 |
| 11-21 | 58662021 | pool completo | 0.250 |
| 11-22 | 58734378 | Fase 2b, M2 (`ltr_enc`) | **0.293** |
| 11-22 | 58744287 | Fase 3a, G-nopop (`ltr_gen`), kernel v6 | 0.275 |
| 11-23 | 58780886 | Fase 3b, G-frag-top100 **con pop** (`ltr_gen_frag_v2_pop_top100`), kernel v7, enviado por orden del usuario | **0.301** |
| 11-23 | 58792113 | Fase 3c, selG (selección ampliada + reentreno), kernel v8 | **0.320** |
| 11-24 | 58804671 | **Diagnóstico** COCONUT primero sobre selG, kernel v9 | 0.310 |
| 11-24 | 58834990 | Fase 3e, selG sin prefijo forzado de librería (`prefix: none`), kernel v10 | **0.321** |
| 11-25 | 58889500 | **Diagnóstico** partición `lib_hit`: predicciones del 0.321 solo para moléculas con hit de librería, kernel v11 | 0.103 (lado sin hit: 0.218) |
| 11-25 | 58898379 | Fase 3g, ranker `ltr_gen` entrenado con la mezcla v2h ∪ v3.1 y 500 rondas (`…_v2_mix_r500_pfxnone`), kernel v12 | **0.346** |
| 11-26 | 58920399 | Fase 3h, ranker entrenado además con el panel timsTOF (`…_v3_mix_nph_r500_pfxnone`), kernel v13, por orden del usuario | 0.343 |
| 11-26 | 58925162 | **Diagnóstico** partición `no_lib_hit&top1_coconut` sobre el 0.321, kernel v14 | 0.172 (resto sin hit: 0.046) |
| 11-28 | 59025810 | Fase 3g-ICE: fase3g + etapa ICEBERG en GPU (leader-safe top 50, λ 0.5), kernel `casmi26-gpu-infer` v3 | **0.353** |
| 11-28 | 59061000 | Fase 3g-ICE libre: el 0.353 con ICEBERG pudiendo mover el rank 1 (`lock_first: false`), kernel `casmi26-gpu-infer-free` v2 | 0.349 |
| 11-29 | 59081101 | Diagnóstico MULTIPLEX: el 0.353 + overlay de rank 1 desde GNPS MULTIPLEX-SYNTHESIS, kernel `casmi26-gpu-infer-mx` v1 | 0.354 |
| 11-30 | 59132439 | Diagnóstico «solo rank 1»: el 0.353 con `KEEP_TOP = 1`, kernel `casmi26-gpu-infer-top1` v1 | 0.275 |
| 11-30 | 59138790 | Diagnóstico «grupo débil»: el 0.353 contestando solo moléculas sin hit y todo positivo, kernel `casmi26-gpu-infer-weak` v1 | 0.080 |
| 11-30 | 59139655 | **Vía rápida**: clon exacto de la mejor libreta pública (alexchilton 77-arms = junlaii v35-kmax1), kernel `casmi26-rapida-clon` v1; pesos de terceros, solo en `~/casmi26/rapida/` | **0.511** |
| 11-30 | 59168040 | **Vía rápida** `ours-a`: clon 0.511 + top-1 de nuestro motor (0.353) en el rank 2 de todas; kernel `casmi26-rapida-ours-a` v2 | **0.505** (−0.006: la inserción sin filtro no paga; b06 no va) |
| 12-01 | 59182301 | **Vía propia** cabeza de lista v1: el 0.353 + etapa de cabeza solo ICEBERG (`reorder`, ~2 % de cambios de líder), kernel `casmi26-gpu-infer-head` v1 | **0.366** (+0.013; mejor de la vía propia) |
| 12-01 | 59186968 | **Vía rápida** `ours-c`: clon 0.511 + nuestro líder en rank 2 solo en el grupo débil (270 moléculas), kernel `casmi26-rapida-ours-c` v1 | **0.508** (−0.003; la fusión se cierra) |
| 12-01 | 59187210 | **Vía propia** diagnóstico red test-test: 0.366 + red test-test como post-proceso (rank 1 bloqueado), kernel `casmi26-gpu-infer-net` v1 | **0.367** (+0.001, neutral: se decide por el arnés) |
| 12-01 | 59192183 | **Vía propia** ens4 + cabeza: ranker con 4 encoders (f59ef32) + etapa de cabeza solo ICEBERG reentrenada sobre ens4 (umbral 1.2947), kernel `casmi26-gpu-infer-ens4-head` v1 | **0.375** (+0.009; mejor de la vía propia, pasa a producción) |
| 12-03 | 59287276 | **Vía propia** diagnóstico `libhit`: ens4 + cabeza respondiendo solo moléculas con hit de librería (resto `C`), kernel `casmi26-gpu-infer-libhit` v1 | **0.108** (lado con hit ≈ igual que en el 0.321: la brecha no está en nuestros hits) |

### Arnés: qué usar para decidir (`reports/harness_v3.md`)

- **v2** (el de la Fase 2) sobreestima: solo ~30 % de su ganancia llegaba al LB. No usarlo para proyectar.
- **v3** (`holdout_v3_s0..4`): clase c2′ = productos naturales impopulares sin espectros. Sigue bien los cambios de ranker, ordena mal los cambios de pool.
- **v3.1** (`holdout_v31_s0..4`): añade c2′′ (solo PubChem). `mrr_lb_est_v31 = 0.13·c1 + 0.35·c2′ + 0.19·c2′′ + 0.33·c3`. Falló el signo con G-nopop (predijo +0.022, el LB dio −0.018; p ≈ 0.02–0.04).
- **v3.2** (análisis, `scripts/lb_v32.py`, job 2248043): los 5 puntos del LB solo se explican si ~20 % del test se comporta como **c2 popular** (c2pop, la clase 2 de v2) y si c3 pesa poco (~0.03–0.11). Estimador propuesto: **0.14·c1 + 0.17·c2pop + 0.12·c2′ + 0.06·c2′′ + 0.11·c3**. Son 5 pesos con 5 puntos: orientativos.
- **Reglas de decisión vigentes:**
  - toda variante reporta c2pop por separado; no se adopta nada que empeore c2pop o c1;
  - no confiar en ganancias de c3 del arnés mientras no se mida cuánto llega al LB;
  - ruido del LB: una Δ pareada tiene sd ≈ 0.02; solo |Δ| ≥ 0.04 informa por sí solo.
- **Exclusiones:** `data/artifacts/encoder_excl_v31.json` (17,178 identidades) deja encoder y generador fuera de muestra en v3.1.
- **Pendiente:** añadir c2pop a `holdout_v31` como clase del arnés (hoy es un análisis aparte).

### Líneas de trabajo

| línea | resultado local | estado | informe |
|---|---|---|---|
| Barrido LTR (20 configs) y features de red test-test | ninguna supera a M2 con IC > 0 | cerrada, sin modelo nuevo | `reports/fase3_ltr_sweep.md` |
| Candidatos generados por ediciones + LTR (G, G-nopop) | c3 de 0 a ~0.08; G-nopop lb_v31 +0.022 vs M2 | enviado G-nopop: **0.275, peor que M2** | `reports/fase3_ltr_gen.md`, `reports/fase3_c3_reachability.md` |
| Diagnóstico de la caída | quitar `pop` cuesta −0.085 en c2pop y −0.013 en c1 | **recomendación: G con pop** (`ltr_gen_v1`), menor regret en el peor caso (0.017 vs 0.032 de G-nopop y 0.049 de M2) | `reports/harness_v3.md` §v3.2 |
| Decoder de novo (GD-nopop) | lb_v31 +0.0065 vs G-nopop2; 29.6 s/molécula; compuerta `lib_cos_max < 0.5` conserva 88 % en ~1.1 h | etapas A/B/C integradas en `infer.py` (commit 233cef4); no enviado | `reports/fase3_ltr_gen.md` §3c |
| Fragmentación in silico (`casmi/fragscore.py`) | lb_v31 **+0.041 [+0.034, +0.049]** sobre G-nopop (top-100; c2′ +0.046, c2′′ +0.112); 0.19 s/molécula | integrada en `infer.py`/`gen_rank` (commit a714998), paridad 0/845 (3a6ab70); **no enviada** | `reports/fase3_fragscore.md` |
| Encoder d512L6augreg + ensemble de semillas | val_cos 0.631 → 0.662; ensemble s1+s2 0.682; robusto al precursor medido | s1, s2 listos; s3, s4 entrenando; **falta reentrenar el LTR con sus features y validarlo en el arnés** | `reports/fase3_encoder_sweep.md` |

**Cautela sobre la fragmentación:** los modelos guardados (`data/artifacts/ltr_gen_frag_v1` y `ltr_gen_frag_v1_top100`) están montados sobre **G-nopop**, la variante que perdió en el LB. Antes de enviar, hay que tener la variante con `pop` + fragmentos y medirla con c2pop.

### Inferencia y Kaggle

- **Cascada actual:** `ltr_gen → ltr_enc → ltr → rule`, con etapa de fragmentos opcional (`frag.json` + `topn_ranker`) y etapas de novo opcionales. Cada caída deja `WARNING fallback`.
- **Tiempo:** el kernel v6 tardó **4,338 s** en Kaggle para las 400 visibles (672 s en yuca): Kaggle es ~6.5× más lento por molécula. Sin comprobar: si en el test oculto el presupuesto de generación se agota y cae a `ltr_enc`; revisar los `WARNING fallback` del log del kernel.
- **Dataset de Kaggle vigente:** `jqnx25/casmi26-ruta3-assets` versión `v2026-11-23-fase3b-popfrag2` (job 2248087, subida job 2248112), kernel v7: 3,012 s para las 400 visibles en Kaggle, `ranker=ltr_gen`, `frag=top100`, sin `WARNING fallback`; puntuar el oculto tardó ~1 h 50 min. El anterior mejor público (M2) es el de la Fase 2b (`v2026-11-21-fase2b`, kernel v5).
- **Tests:** 362 en verde en la última suite completa registrada (job 2247993).

### Al escribir esto (2026-11-23, madrugada)

- **Jobs en cola de `jcastro`** (lanzados por la sesión anterior; revisar su salida en `logs/` antes de relanzar nada): `enc-augreg-v31-s3` (2248030) y `-s4` (2248031) en GPU; `casmi-enc-pred` (2248046) y `enc-ens-eval` (2248045) esperando a esos dos; `casmi-ltrfrag` (2248039); `casmi-c3-dndec` (2248044, 2248047); `casmi-c3-gentime` (2248042); `casmi-tests` (2248048).
- **Sin commitear:** cambios en `scripts/train_ltr_frag.py`, `scripts/eval_frag_v31.py`, `reports/fase3_encoder_sweep.md` y `reports/lb_log.md`; nuevo `scripts/c3_denovo_recall.py`; muchos JSON en `reports/` y `reports/fase3_sweep/`.
- **Submissions (desde el 2026-11-23):** Claude las envía sin preguntar si cumplen las condiciones de la regla "Kaggle" de `CLAUDE.md`; esa regla sustituye a los "requiere confirmación explícita" de las secciones anteriores de este documento. Las 2 finales las elige el usuario.
- **Forma de trabajo acordada:** sin subagentes desde el 2026-11-23 (trabajo en línea); explotar yuca con muchos jobs en paralelo (tope de CPU del grupo ~500, compartido).

### Siguientes pasos, en orden

1. **Cerrar el arnés v3.2:** c2pop como clase de `holdout_v31` y el estimador de 5 clases en `run_validation.py`, para que cada variante salga con c2pop.
2. **Variante con `pop` + fragmentos:** entrenar G (con pop) + frag top-100, evaluarla en v3.1 + c2pop frente a M2 y G, repetir la paridad y empaquetar. Es el siguiente candidato a submission (requiere confirmación del usuario).
3. **Encoder nuevo:** cuando terminen s3/s4, re-extraer features con el ensemble, reentrenar el LTR y medir en el arnés.
4. **Forward model para isómeros de la Clase 2** (la apuesta grande que queda de la Fase 3): no empezado; necesita plan y GPU.
5. **Clase 3 / de novo:** no invertir más hasta medir en el LB cuánto de c3 llega (una submission cuya única diferencia sea c3; requiere el OK del usuario).
6. **Del 12-11 al 12-14:** ensamble, presupuesto de 9 h y las 2 finales reproducibles. La fusión de equipos cierra el 12-07.

Siguen abiertas las preguntas 3 y 4 de la sección 9 (umbral honesto, atajo `in_coconut`, hechos de GPU para la skill).

## 11. Cartera hacia 0.40 (sesión "cartera"; abierta el 2026-11-23)

Tablero y detalle: `reports/fase3_portfolio.md`. Esta sección solo guarda las decisiones.

### Lectura del score de la Fase 3b (popfrag2: 0.301 público, +0.008 sobre M2)

- El arnés v3.1 esperaba +0.055 y llegó ~15 %: **acertó el signo y falló la magnitud**. El v3.2 (con c2 popular) proyectaba algo cercano a M2, que es lo que salió.
- La ganancia de fragmentos estaba sobre todo en c2″ (+0.11), que en el arnés son estructuras sintéticas de enveda-180. El test son productos naturales de extractos (`reports/intel_competencia.md`: E180X manda esas estructuras al final y gana). **c2″ no representa al test**: no se decide nada por c2″.
- Decisión: las proyecciones de la cartera se hacen con los pesos v3.2 (0.14·c1 + 0.17·c2pop + 0.12·c2′ + 0.06·c2″ + 0.11·c3) y se informa c2′ y c2 popular por separado; lb_v31 queda como dato secundario.

### Resultados de la cartera (semillas 0–2 de `holdout_v31`; s3 y s4 reservadas)

| pieza | efecto sobre la línea base Gpop-frag100 | con pesos v3.2 |
|---|---|---|
| Juez de isómeros J512 (`casmi/judge.py`), fusión z 0.5 | c2′ +0.016, c2″ +0.019, c1 = ; lb_v31 +0.0113 [+0.0075, +0.0152] | ≈ +0.003 |
| ICEBERG (MassSpecGym) + juez | c2′ +0.022, c2″ +0.030, c1 −0.003 (n.s.); lb_v31 +0.0150 [+0.0102, +0.0199] | ≈ +0.004 |
| **Selección de candidatos** (`casmi/select.py`: regla 500 ∪ COCONUT ∪ encoder hasta 800), sin reentrenar | c2′ +0.046, c2″ +0.055, c1 = , c3 −0.018 | ≈ +0.007, sin contar c2 popular (sin medir) |
| Encoders nuevos (cadena B, ensemble s1+s2) | no concluyente (el encoder viejo vio las verdades de v3.1) | — |
| Librerías MassBank/MoNA | solo ~1 % de identidades nuevas | — |

- **El techo era de recall:** con el corte "500 primeras por la regla", el 29–31 % de las verdades de clase 2 no llegaba al ranker (`scripts/recall_stages.py`). Reentreno con la selección en curso (job 2248137; interruptor `CASMI_SELECT`, apagado por defecto).
- **Recursos externos aprobados por el usuario el 11-23** y registrados en `data/external/SOURCES.md`: código ms-pred e2fc3a9 + pesos ICEBERG/GLACIER de MassSpecGym (copiados a mano desde Dropbox), DreaMS (Zenodo 10997887), MassBank 2026.11, MoNA. Entorno aparte para ms-pred: `$CASMI_ROOT/mspred-venv-b` (torch 2.2.1 CPU, dgl 2.1.0; `jobs/casmi_mspred_env.slurm`).

### Reordenación tras el 0.301

1. **Prior de producto natural / canal COCONUT primero** (en medición): el linaje público ordena primero dentro de train + COCONUT y trata PubChem como canal secundario. Es la diferencia estructural más grande con nuestro pipeline y el arnés no puede medir cuánto llega: hace falta una submission de diagnóstico (decisión del usuario).
2. Selección de candidatos reentrenada (apuesta G).
3. Juez + ICEBERG solo en los rangos 2–25 (composición "leader-safe").
4. Cerradas o en pausa: librerías externas nuevas, encoders nuevos salvo que la ronda de 4 semillas dé IC > 0, GLACIER (solo [M+H]+).

**Proyección honesta al escribir esto:** 0.301 + ~0.01–0.02 con lo ya medido. No llega a 0.40 sin un cambio de base como el del punto 1.

### Cierre de la ronda (2026-11-23, 11:05)

- **Zip candidato, sin enviar:** `runs/2248189/casmi26_submission_v2026-11-23-fase3c-selG.zip` (assets `kaggle/assets/v2026-11-23-fase3c-selG`, modelo `data/artifacts/ltr_gen_sel_v1_pop_top100`). Es la línea base con la selección de candidatos y reentrenada sobre ella (K = 800). El modelo lleva `select.json`; `infer.py` lo lee y activa `casmi.gen_rank.SELECT`. Sin ese archivo, todo se comporta como antes.
- **Medido:** c2′ +0.056 [+0.036, +0.076] en las semillas 0–2 y +0.064 [+0.036, +0.093] en las reservadas 3–4; c1 −0.004 (n.s., casi una sola molécula); c2 popular igual en v2h OOF (no pareado). Con pesos v3.2 sin c2 popular: +0.011 a +0.014, IC > 0. Proyección ≈ 0.31.
- **Verificado:** paridad arnés ↔ `rank_molecule_gen`, `infer.py --local` válido y sin WARNING, mismo tiempo que la línea base (586 s vs 582 s en yuca para las 400 visibles).
- **No adoptado:** juez (baja c1; con rank 1 bloqueado aporta poco) e ICEBERG (no cabe en CPU en el kernel). Quedan integrados como etapas opcionales apagadas (`judge.json` del modelo; `scripts/iceberg_score.py`).
- **Informe:** `reports/fase3_portfolio_informe.md`, con lo que haría falta para acercarse a 0.40 (submissions de diagnóstico para clase 3 y para el canal de productos naturales, kernel con GPU).
- **Enviado por orden del usuario: ref 58792113, kernel v8 → 0.320 público, nuevo mejor (+0.019 sobre 0.301).** El arnés con pesos v3.2 esperaba +0.011 a +0.014: signo acertado y magnitud dentro del ruido (sd ≈ 0.02). **La selección de candidatos queda adoptada**; la línea base pasa a ser `data/artifacts/ltr_gen_sel_v1_pop_top100` (dataset de Kaggle `v2026-11-23-fase3c-selG`). Detalle en `reports/lb_log.md`.
- **Reparto de trabajo (decidido por el usuario el 2026-11-23):** la sesión "cartera" prepara y verifica los zips y sigue experimentando; **los envíos a Kaggle los hace solo la sesión de envíos**. La cartera no sube datasets, no empuja kernels y no escribe filas en `reports/lb_log.md`.

#### Zips listos para la sesión de envíos

| zip | modelo | qué es | estado | qué se espera |
|---|---|---|---|---|
| `runs/2248209/casmi26_submission_v2026-11-23-fase3d-cocofirst.zip` (assets `kaggle/assets/v2026-11-23-fase3d-cocofirst`) | `data/artifacts/ltr_gen_sel_v1_pop_top100_cocofirst` | **Submission de diagnóstico, aprobada por el usuario ("va")**. Único cambio frente a la de 0.320 (58792113): en el orden final los miembros de COCONUT van por encima de los demás (`prior.json` del modelo: `{"coconut_first": true}`) | verificado: `infer.py --local` con `candidate selection: (500, 800, True); … prior: {'coconut_first': True}`, `submission valid`, 607 s para las 400 visibles en 4 CPU (job 2248210); arnés por la función real (job 2248203): c1 +0.000, c2′ +0.052 [+0.039, +0.067], c2″ −0.456, c3 −0.073; tests 53 en verde (2248202). **Sin enviar** | resuelve si las verdades de clase 2 del test son miembros de COCONUT: **≈ 0.29** si hay una parte apreciable solo-PubChem (pesos v3.2: −0.029); **≥ 0.32** si casi todas son miembros. No es candidato a final. Detalle en `reports/fase3_portfolio.md` ("Diagnóstico preparado") |

- **Resultado del diagnóstico COCONUT primero (sesión de envíos, 2026-11-24 01:33 UTC):** ref 58804671, kernel v9 (2,089 s en Kaggle, log limpio) → **0.310**, −0.010 frente a la base 0.320. Queda entre las dos hipótesis (≈ 0.29 si hay muchas verdades solo-PubChem; ≥ 0.32 si casi todas son COCONUT) y dentro del ruido (sd ≈ 0.02) de ambas. Lectura: poner COCONUT primero de forma dura no mejora; parece haber una parte de verdades de clase 2 fuera de COCONUT, pero menor de lo que suponen los pesos v3.2 (que esperaban −0.029). No abre la vía del pool de productos naturales como pool único, pero tampoco la cierra del todo: un prior COCONUT suave (no lexicográfico) sigue siendo plausible. Detalle en `reports/lb_log.md`.

- **Decisión de la cartera tras el 0.310 (zona gris):** no se prepara el zip "COCONUT primero + juez/ICEBERG sobre los miembros" (medido en el arnés: c2′ 0.492 → 0.523, fusión `r8_members`); la vía del pool único de productos naturales queda cerrada. También cerrados el 11-23: encoders nuevos (ni como features ni como canal de selección), GLACIER, y re-rankers sobre el top-10 (c2′ +0.023 con c1 −0.003; ≈ +0.003 con pesos v3.2). Proyección honesta con lo que hay: ~0.32–0.33.
- **Siguientes apuestas (requieren el OK del usuario por ser submissions o recursos nuevos):** diagnóstico de clase 3 (una submission cuya única diferencia sea la generación), canal de productos naturales como pool principal (LOTUS/NPAtlas serían recursos externos nuevos), y kernel con GPU para ICEBERG y el juez. Sin submission: juez con rank 1 bloqueado sobre la base nueva y más recall (el 12 % de c2′ que no está en la ventana de masa).
- **Pendiente de leer:** GLACIER (job 2248124) y cadena B de 4 semillas (2248103).

## 12. Auditoría (sesión "auditoría"; 2026-11-24) — **lo más reciente**

Informe completo: `reports/auditoria_2026-11-24.md`. Aquí solo las decisiones y el hand-off.

- **Hallazgo accionable:** el prefijo forzado de "hits de librería con coseno ≥ 0.8" (`casmi.ranker.assemble`, regla de la Fase 1 nunca re-medida) cuesta en todas las clases. Sin él, con el modelo de 0.320 y por la función real de inferencia: c1 +0.039, c2′ +0.028, c2″ +0.040, c3 +0.010 (s0–2); confirmado en las semillas reservadas (+0.037 / +0.019 / +0.036 / +0.010); c2 popular (v2h, en-muestra) 0.747 → 0.838; panel en dominio np2 0.792 → 0.924. c1 con ranker fuera de fold: +0.010.
- **Interruptor:** `prior.json` del modelo, clave `"prefix"`: `"none"`, `"agree"` (prefijo solo si el top-1 del ranker está en él) o un coseno mínimo. Sin la clave, todo igual que antes (`casmi.gen_rank._gated_first`, commit f0fc07c).
- **Panel np2** (nuevo, `data/artifacts/holdout_v31np_s{0,1,2}`; variante honesta `holdout_v31nph_s*`): las moléculas `enveda-np-examples` con todos sus espectros de librería ocultos. Es el único conjunto etiquetado en dominio (timsTOF, productos naturales) y el panel que usan los notebooks públicos. Sesgo conocido: verdades populares. En él estamos a la par del linaje público (0.63 sin popularidad y 0.73 con ella, con un ranker que no vio esas moléculas; público 0.61–0.73), así que **la brecha del LB no está en los scorers espectrales**.
- **Descartado:** evidencia negativa de librería como regla dura (baja c1); pool único de productos naturales (otra vez).
- **Medido y menor:** reentrenar el ranker con la mezcla v2h ∪ v3.1 (sin prefijo) da c2′ +0.040 pero c2 popular −0.013; con pesos v3.2 ≈ +0.005 (`scripts/ltr_union_cv.py`, jobs 2248399–401). Con todo fuera de fold, quitar el prefijo vale ≈ +0.018 (c2 popular +0.065).
- **Atlas ICEBERG de PubChem: medido en c2′ y no es un salto** (informe, sección 9; aprobado por el usuario por etapas el 2026-11-24 y registrado en `data/external/SOURCES.md`). Top-50 candidatos de las 200 moléculas c2′ de s0, 12,807 consultas a la API pública (`scripts/atlas_fetch.py`, job 2248417), fusión offline (`scripts/atlas_stage1_eval.py`): **c2′ 0.481 → 0.520, +0.039 [+0.021, +0.059]** con la fusión que solo reordena candidatos con predicción (`casmi.atlas.fuse_slots`, λ 0.5, elegida a posteriori). La variante fijada de antemano no confirmó en las 86 moléculas nuevas (−0.018 [−0.069, +0.032]); el +0.13 de las primeras 21–51 moléculas era ruido. Mismo orden que el +0.03 del ICEBERG propio; ≈ +0.005 de tablero. La verdad responde 403 (retenida por NIST'23) en el 11 % de los casos frente al 3.4 % de los candidatos: **esa señal no se usa** (sería pertenencia a NIST).
- **Atlas: línea CERRADA (2026-11-25, decisión del usuario).** En el panel timsTOF np2 (166 moléculas) no aporta: la verdad no tiene predicción en el 73 % de los casos (retenida por NIST'23) y la fusión da de −0.002 a −0.063 según la base. Descarga cancelada, nada del atlas entra en ningún modelo ni asset; datos y salidas movidos a `_to_delete/atlas_iceberg_2026-11-25/` (los borra el usuario si quiere). Bases fuera de fold de np2 que siguen sirviendo: `runs/np2_oof_2248348/oof.parquet` (0.967 con popularidad) y `runs/np2_oof_2248348_nopop/oof.parquet` (0.742 sin ella).

- **Lecciones del curso aplicadas (2026-11-24, noche; `reports/lecciones_curso_2026-11-24.md`):** batería fuera de fold del ranker (`scripts/ltr_union_cv.py`: `--params`, `--bag`, `--train-frac`, `--model linear`, `--permute`, `--in-sample`; salidas en `reports/lessons/`).
  - El ranker está cerca del techo de sus features: duplicar sus datos de entrenamiento vale ~+0.004 ponderado y bajando; menos capacidad empeora; xendcg, DART y un ranker lineal pierden; bagging ×5 solo sube c1 (+0.007).
  - **Lo aprovechable: 500 rondas fijas** en vez de parada temprana (producción: 294 árboles). Con la mezcla v2h ∪ v3.1: c2 popular +0.013, c2′ +0.015, c2″ +0.007, c3 +0.015 (todos con IC > 0), c1 ≈ 0; ponderado v3.2 +0.006. Con entrenamiento solo v2h (el de producción) más rondas **no** rinde (500 rondas: +0.001 ponderado y c1 −0.005; 1000: +0.002 y c1 −0.009). Solo rinde con la mezcla: **candidato «ranker v2» = mezcla v2h ∪ v3.1 + 1000 rondas fijas + bagging ×5**, +0.007 ponderado sobre U1 (c2 popular +0.020, c2′ +0.015, c2″ +0.012, c3 +0.016, todos IC > 0; c1 neutro) y ≈ +0.012 sobre el entrenamiento de producción. Sin construir: pide inferencia con varios boosters y gasta las semillas reservadas s3–4.
  - Auditoría de fuga del panel np2: limpia (ningún encoder vio sus 735 verdades). Importancia por permutación por canal: en c2′ el encoder casi no decide (0.005).
  - **Prior de aductos (APRIOR, lo que faltaba del linaje público):** implementado (`casmi/aprior.py`, `scripts/aprior.py`, `data/artifacts/aprior_v2`); como señal de ranking es nulo (np2 +0.002 [−0.002, +0.006]). Cerrado.
  - **Interruptor de diagnóstico por partición** listo e inerte: `prior.json` `{"answer_if": "lib_hit"|"no_lib_hit"|"top1_coconut"|"top1_not_coconut"}`. Enviar las predicciones de 0.321 solo para un lado de la partición deja en el score la contribución exacta de ese lado. Usarlo es decisión del usuario (envíos de diagnóstico); no hay zip construido (cuota de disco).
  - Nodos con problemas esa noche: `amdcpu-hpc-13` (prólogo colgado) y 14/15/16/24 drenados; enviar con `--exclude`.

#### Diagnóstico por partición listo para la sesión de envíos (2026-11-25; pedido por el usuario: «sigue la ruta que planteas»)

**Qué es.** Las mismas predicciones del 0.321 (58834990), pero solo para las moléculas de un lado de una propiedad binaria; las demás reciben un único intento de relleno (`C`, que nunca puede ser verdad). El score público de ese envío es **exactamente** lo que aporta ese lado (sin ruido: son las mismas listas), y el otro lado es 0.321 menos eso.

**Cómo se envía (un dataset, un kernel por partición):**

1. Dataset: `kaggle/assets/v2026-11-25-fase3f-partition` (job 2248718; enlaces duros, mismo modelo `…_pfxnone` del 0.321; el código nuevo es el del commit 29c2c26). Una sola versión sirve para todas las particiones.
2. Kernel: `kaggle/inference/infer.py` con **una línea cambiada**: `PRIOR_OVERRIDE = {'answer_if': 'lib_hit'}`. Valores posibles: `lib_hit`, `no_lib_hit`, `top1_coconut`, `top1_not_coconut`. Con `PRIOR_OVERRIDE = {}` el kernel reproduce el 0.321.
3. En el log del kernel debe leerse `prior: {'prefix': 'none', 'answer_if': 'lib_hit'}` y `submission valid`.

**Verificado (2026-11-25):**

| comprobación | resultado |
|---|---|
| Suite completa | 477 en verde (job 2248716) |
| Sin ajuste, código nuevo, test visible (2248719) | `submission_test.csv` **idéntico byte a byte** al del 0.321 (2248385); 602 s; `submission valid`; 0 WARNING |
| `lib_hit`, test visible (2248720) | idéntico al anterior (las 400 visibles tienen hit de librería: son copias de train) |
| `no_lib_hit`, test visible (2248721) | 400 de 400 filas con el relleno; `submission valid` |
| Código del dataset frente al repo | `diff -r casmi <assets>/code/casmi`: sin diferencias |
| Arnés v3.1 s0 por inferencia real (2248722–24) | la partición es aditiva: c1 0.837 + 0.153 = 0.990; c2′ 0.074 + 0.410 = 0.484; c2″ 0.074 + 0.447 = 0.521; c3 0.043 + 0.093 = 0.136 (lado con hit + lado sin hit = total) |

**Primera partición propuesta: `lib_hit`.** Decisión que resuelve: ¿de dónde sale el 0.321, de las moléculas con espectro público parecido o de las que no lo tienen? Lecturas previstas (estimación con los pesos v3.2 y las proporciones del arnés, no medición):

| score de `lib_hit` | lectura | qué haríamos |
|---|---|---|
| ≈ 0.15 (0.12–0.18) | el reparto del arnés es correcto: ~0.17 viene de moléculas sin hit | segunda partición entre las sin hit: `top1_coconut` |
| ≥ 0.20 | casi todo el score viene de moléculas con hit; la clase 2 real apenas puntúa | prioridad: recall y orden de la clase 2 real, no más librería |
| ≤ 0.10 | los hits de librería son más raros o menos fiables en el oculto que en el arnés | prioridad: librerías externas (GNPS MULTIPLEX; recurso nuevo, pide OK) y análogos |

Reglas: es un envío de **diagnóstico** (máximo 1 al día; se anota antes en `reports/lb_log.md`). Esta sesión no envía. Los modelos `…_pfxnone_lib` y `…_pfxnone_nolib` de `data/artifacts/` solo sirven para verificar en el arnés; no se empaquetan.

**Resultado (2026-11-25, 58889500, kernel v11): `lib_hit` = 0.103**, así que el lado sin hit aporta 0.218 del 0.321. Cae en el borde de la fila «≤ 0.10»: los hits de librería pesan menos en el oculto que en el arnés (≈ 0.15 esperado), y el lado sin hit rinde más de lo supuesto (≈ 0.17). Lectura completa en `reports/lb_log.md`. Diagnóstico del día usado.

#### Segunda partición lista: dividir el lado sin hit de librería (2026-11-25)

- **Dataset:** `kaggle/assets/v2026-11-25-fase3f-partition2` (job 2248865; mismo modelo `…_pfxnone` del 0.321; código del commit 26ba20c). Sustituye a `…-fase3f-partition` para los diagnósticos: añade particiones compuestas con `&` y `top1_generated` / `top1_not_generated`.
- **Kernel propuesto:** `PRIOR_OVERRIDE = {'answer_if': 'no_lib_hit&top1_coconut'}`. Su score es lo que aportan las moléculas sin hit cuyo primer candidato es un miembro de COCONUT; el resto del lado sin hit es 0.218 menos eso.
- **Verificado:** suite 479 en verde (2248862); sin ajuste, salida idéntica byte a byte al 0.321 (2248866, 586 s, `submission valid`); código del dataset = repo; en el arnés s0 la partición es aditiva dentro del lado sin hit (2248867–68): c2′ 0.375 + 0.036 = 0.410; c2″ 0.006 + 0.441 = 0.447; c3 0.026 + 0.067 = 0.093; c1 0.153 + 0.000.
- **Qué decide:** en el arnés, casi todo el c2′ (productos naturales poco populares) cae del lado «primer candidato en COCONUT» y casi todo el c2″ (sintéticos solo-PubChem) del otro. Si del 0.218 la mayor parte sale del lado COCONUT, la clase 2 real se parece a c2′ y el ranker de la mezcla (c2′ +0.063) es la apuesta correcta; si sale del otro lado, se parece a c2″ y pesa más ordenar isómeros de PubChem.
- Es un envío de diagnóstico (1 al día; el del 2026-11-25 UTC ya se usó). Los modelos `…_pfxnone_nolibcoco` y `…_pfxnone_nolibnotcoco` solo sirven para verificar en el arnés.
- **Resultado (2026-11-26 UTC, 58925162, kernel v14): 0.172.** Reparto del 0.321: con hit 0.103, sin hit y primer candidato COCONUT 0.172, sin hit y fuera de COCONUT 0.046. La clase 2 real se parece a c2′; las rutas que solo mejoran c2″ tienen techo pequeño en el público. Lectura en `reports/lb_log.md`. Diagnóstico del día usado.

#### Candidato listo para la sesión de envíos: ranker entrenado con la mezcla v2h ∪ v3.1, 500 rondas (2026-11-25)

- **Dataset:** `kaggle/assets/v2026-11-25-fase3g-mixr500` (job 2248859; enlaces duros). Kernel: `kaggle/inference/infer.py` con `PRIOR_OVERRIDE = {}`.
- **Único cambio frente al 0.321:** el ranker final (`ltr_gen/model.txt`, 500 árboles). Modelo `data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone`, entrenado por `scripts/train_ltr_from_exports.py` (job 2248856) sobre todas las filas que puntúa la inferencia en los exports de producción `runs/2248731/topn` (v2h) y `runs/2248346/topn` (v3.1): 8,450 moléculas, 7.7 M filas. Primera etapa (`topn_ranker`), selección, fragmentos, encoder y `prior.json` (`{"prefix": "none"}`) no cambian.
- **Por qué:** el ranker enviado se entrenó solo con v2h (verdades de clase 2 populares) y parada temprana (294 árboles). El diagnóstico `lib_hit` (58889500) dice que 0.218 del 0.321 viene de moléculas **sin** hit de librería: ahí es donde la mezcla mejora.
- **Medición (fuera de fold por identidad, features de producción, contra «solo v2h, 294 rondas»; `reports/lessons/prod_P*.json`):**

| clase | Δ MRR [IC95] |
|---|---|
| c1 (v2h / v3.1) | −0.005 [−0.017, +0.005] / +0.003 [−0.007, +0.013] |
| c2 popular | +0.003 [−0.008, +0.014] |
| c2b | −0.002 [−0.012, +0.009] |
| c2′ | **+0.063 [+0.047, +0.079]** |
| c2″ | **+0.043 [+0.032, +0.055]** |
| c3 (v2h / v3.1) | +0.014 [+0.007, +0.022] / +0.024 [+0.016, +0.033] |
| ponderado v3.2 | ≈ **+0.014** |

  La mezcla sola (294 rondas) ya da c2′ +0.050 y c2″ +0.043; las 500 rondas añaden c2′ +0.013 y c3 +0.010. Con solo v2h, 500 rondas no aportan nada.
- **Verificado:** suite 478 en verde (2248857); `infer.py --local` en el test visible: `prior: {'prefix': 'none'}`, `submission valid`, 0 WARNING, 617 s (2248858); `model.txt` del dataset idéntico al entrenado; código del dataset = repo; arnés s0 por inferencia real corre sin fallos (2248860; sus números son en-muestra, no cuentan como evidencia).
- **Cumple la regla de envío:** IC > 0 en c2′, c2″ y c3; c1 y c2 popular no empeoran.
- **Avisos:** (1) el modelo final entrena con v3.1 s0–4, así que las semillas reservadas s3–4 quedan gastadas y la única validación es la cruzada de arriba; (2) las dos últimas ganancias de c2′/c2″ del arnés (fragmentos, prefijo) no llegaron al público; esta es de otro tipo (mezcla de entrenamiento, como selG, que sí llegó), pero la proyección es +0.014 con sd ≈ 0.02 por envío. Esta sesión no envía.
- **Resultado (2026-11-25, 58898379, kernel v12): 0.346**, +0.025 sobre el 0.321 y por encima de lo proyectado (+0.014, sd ≈ 0.02). Es el nuevo mejor público. Lectura en `reports/lb_log.md`.

#### Candidato fase3h: mezcla + panel timsTOF en el entrenamiento del ranker (2026-11-25, tarde) — **APROBADO por el usuario para enviar**

- **Aprobación (2026-11-25, sesión de auditoría):** a la pregunta «¿Se envía el candidato del panel timsTOF (fase3h)?» el usuario respondió, literal: **«Sí, que se envíe»**. Es una orden expresa del usuario; cubre el hecho de que el candidato no cumple la regla de envío automático. Lo envía la sesión de envíos (antes, anotarlo en `reports/lb_log.md`).

- **Dataset:** `kaggle/assets/v2026-11-25-fase3h-mixnph` (job 2249063). Kernel: `infer.py` con `PRIOR_OVERRIDE = {}`.
- **Único cambio frente al 0.346 (58898379):** el ranker final se entrena además con el panel timsTOF honesto (`runs/2248922/topn`: las 735 moléculas `enveda-np-examples` de v3.1 s0–2 con su espectro de librería y sus vecinos ocultos). Modelo `data/artifacts/ltr_gen_sel_v3_mix_nph_r500_pfxnone` (`scripts/train_ltr_from_exports.py`, job 2249059; 9,185 moléculas, 8.4 M filas, 500 rondas). Inferencia, primera etapa y tiempos, iguales.
- **Medición (fuera de fold por identidad, features de producción; contra el entrenamiento del 0.346):** panel timsTOF 0.864 → 0.927, **+0.063 [+0.043, +0.083]**; sin features de popularidad la ganancia se mantiene (+0.059 [+0.042, +0.077]), así que no es el sesgo de popularidad del panel. Arnés: c2 popular +0.009 [−0.000, +0.018], c2′ +0.005 [−0.004, +0.014], c2″ +0.001, c2b −0.000, c3 −0.004 [−0.009, +0.001], c1 −0.005 [−0.013, +0.002] / −0.006 [−0.014, +0.002].
- **Verificado:** suite 482 en verde (2249064); `infer.py --local` en el test visible `submission valid`, 0 WARNING, 597 s (2249062); `model.txt` del dataset idéntico al entrenado; código del dataset = repo.
- **No cumple la regla de envío automático:** ninguna clase del arnés v3.1 tiene IC > 0 (la ganancia está en el panel timsTOF, que no es clase del arnés) y c1 baja −0.005 con el IC tocando el cero. Es el mismo tipo de cambio que dio +0.025 (datos de entrenamiento del ranker) y apunta al instrumento del test, pero **enviarlo es decisión del usuario**. Esta sesión no envía.
- **Resultado (2026-11-26 UTC, 58920399, kernel v13): 0.343**, −0.003 frente al 0.346 (ruido). El +0.063 del panel timsTOF no llegó al público; el mejor sigue siendo 0.346. Lectura en `reports/lb_log.md`.
- Rutas medidas el mismo día y no incluidas (detalle en `reports/lecciones_curso_2026-11-25_addendum.md`, sección 3): pesos por clase (descartada), 2000 candidatos y generación de 20 s (sin ganancia), primera etapa con la mezcla y fragmentos al top-300 (solo c2″ +0.02 a +0.03; pendiente de lo que diga el diagnóstico `no_lib_hit&top1_coconut`).

#### Ruta «más moléculas c2′ en el ranker» (2026-11-26) — **CERRADA (decisión del usuario); sin candidato para la sesión de envíos**

- **Decisión (2026-11-26):** a la pregunta «¿Lanzo el paso 5 (encoders por pliegues, varios días)?» el usuario respondió, literal: **«No, cerrar la ruta»**. No se lanzan encoders por pliegues ni más holdouts solo-c2′; no repetir.

Informe: `reports/lessons/c2x_ruta_2026-11-26.md`. Pasos 0–3 del traspaso `docs/prompts/sesion_siguiente_2026-11-26.md`.

- Solo había **3,203** c2′ honestas para el encoder de producción (no ~4,500), y 3,171 de ellas están cerca de la librería (Tanimoto ≥ 0.7) y son populares: la lista de exclusión del encoder son las verdades v2 y sus vecinas. Holdouts `data/artifacts/holdout_v31x_s{0..3}`, export `runs/2250047/topn` (features de producción).
- Validación cruzada por identidad, mismos pliegues, referencia = entrenamiento del 0.346 (jobs 2250048–50): con las 3,203 añadidas, **v31:c2p +0.012 [+0.001, +0.024]** (con la mitad, +0.010: curva plana), c2 popular +0.034, pero **c1 −0.017/−0.018 y v31:c3 −0.019, con IC < 0**. Ponderado v3.1 ≈ −0.004. No cumple la regla de envío; no se construyó modelo ni dataset.
- Por bins (`scripts/bin_effect.py`): en las c2′ originales la ganancia es +0.027 cerca de la librería, +0.020 a media distancia y **+0.000 lejos de ella** (465 de 1,000, la zona más parecida al test). Los datos ayudan a su propia zona.
- Paso 5 (encoders por pliegues) **no lanzado; cerrado por el usuario** (ver arriba). El train solo tiene 342 c2′ lejos de la librería y poco populares, y el muestreo de v3.1 ya usa ~325: esa zona está agotada. Se desbloquearían ~2,000 lejos de la librería (casi todas muy populares) y ~6,500 a media distancia, y habría que resolver además la caída de c1 y c3.

#### Techos por etapa y juez de isómeros (2026-11-26, jobs 2250563 y 2250565)

Informe: `reports/lessons/techos_isomeros_2026-11-26.md`. Investigación previa: `research/isomeros_metodos_clasicos_2026-11-26.md`.

- **Techos, con el ranker de producción fuera de fold** (`scripts/ceiling.py`):
  - **Juez de isómeros perfecto:** c2′ 0.54 → 0.85, c2″ 0.61 → 0.87, c2 popular 0.68 → 0.91.
  - **Juez de fórmula perfecto:** +0.01.
  - **Clase 3:** la verdad está en la lista solo el 32 % de las veces.
  - **En el estimador v3.2:** 0.361 → ≈ 0.48 con isómeros perfectos. Ni así se llega a 0.55, así que también hace falta la clase 3.
- **Pares verdad contra mejor isómero** (`scripts/isomer_pairs.py`):
  - encoder, fragmentos y popularidad están en ≤ 0.5;
  - ICEBERG (MSG) acierta **0.64 en c2′ y 0.69 en c2″**, y 0.56–0.67 donde el ranker falla. Trae información nueva, pero no basta.
- **Lectura de 40 fallos:**
  - 34 de 40 pierden contra un isómero de esqueleto distinto;
  - hay casos con Tanimoto 1.00 (triglicéridos con cadenas cambiadas), invisibles para todo lo basado en Morgan;
  - la popularidad hunde a 9 de 40.
- **Siguientes apuestas:**
  - (a) ICEBERG en el kernel con GPU: es la apuesta de gcons, `docs/gcons_apuesta_gpu.md`;
  - (b) forward model afinado con timsTOF de train;
  - (c) juez sobre el grafo con negativos de la misma fórmula;
  - además, diagnóstico de la clase 3 en el LB.

#### ICEBERG afinado con timsTOF de train (2026-11-27) — en curso

Informe: `reports/lessons/iceberg_tims_finetune_2026-11-27.md`.

- **Datos:** train tiene **1.15 M espectros timsTOF de 183k estructuras** (enveda-180).
  - El conjunto honesto `data/artifacts/iceberg_tims_s60k` tiene 60k estructuras y 119k espectros [M+H]+, sin verdades de ningún holdout ni vecinas.
  - Las preguntas c2′/c2″/c3 del arnés son Orbitrap/QTOF; para medir en timsTOF se usan v2h c1/c2b y el panel np2 (`jobs/casmi_iso_pairs.slurm`).
- **Prueba chica** (4k espectros):
  - pérdida de validación del generador −7 % e intensidades −9 %;
  - pares verdad contra isómero en c2b 0.639 → 0.654 (+0.015, n.s.) y en np2 0.759 → 0.763.
- **En curso:**
  - **Generador afinado con todo, 3 épocas: peor que MSG; se cierra.** Pares: c1 −0.038 [−0.061, −0.014], c2b +0.006 (n.s.), np2 −0.021 (n.s.). Sigue el generador MSG.
  - **Intensidades afinadas con todo:** relanzadas como job 2250728, reusando los DAGs de 2250615 (`DAGS=`), con 5 épocas.
  - **Caídas 2250609, 2250615 y 2250696:** los sockets del DataLoader vivían en `/hpc/scratch`, que es Lustre compartido, y se cortaron. Ahora `TMPDIR` va a `/tmp` local (commit f44856c). Se aplica a cualquier job con DataLoader de varios workers.
- **Corte:** si no suben al menos +0.03 en c2b y np2, la ruta se cierra.
- **La GPU de yuca no sirve aquí:** su DGL es solo de CPU y las GPUs son AMD. Todo esto corre en CPU.
- **El kernel de Kaggle con GPU + ICEBERG** lo lleva otra sesión, con el brief `docs/gcons_apuesta_gpu.md`.

#### Kernel GPU con ICEBERG en Kaggle (2026-11-27) — **hecho; enviado: 0.353, nuevo mejor público**

Encargo: `docs/gcons_apuesta_gpu.md`. Instrucciones del kernel: `kaggle/inference_gpu/README.md`. Las trampas del entorno están en la memoria `kaggle-gpu-stack-gotchas`.

1. **Kernel mínimo con GPU.**
   - La imagen de Kaggle GPU trae 2× T4, 4 CPU, Python 3.13 y torch 2.11+cu130; ahí no existe DGL con CUDA (sonda `kaggle/gpu_probe`, job 2250568).
   - Solución, con fuentes aprobadas por el usuario: un venv del `/usr/bin/python3.12` de la imagen, en subproceso, con torch 2.4.0+cu124, dgl 2.4.0 cu124 y torch-scatter pt24cu124.
   - `data.dgl.ai` rechaza el TLS desde yuca y desde Kaggle. DGL salió del canal conda `dglteam` (segunda aprobación) y quedó en `SOURCES.md`.
   - El stack offline (76 archivos, 3.2 GB) lo descarga yuca (`jobs/casmi_py312_cu124_wheels.slurm`) y vive en el dataset privado `jqnx25/casmi26-py312-cu124-wheels`.
   - **ICEBERG en GPU** (bench `kaggle/iceberg_gpu`, job 2250660), 50 moléculas × top 50 = 5,850 predicciones:

     | config | s por predicción (pared) |
     |---|---|
     | 1 T4 | 0.039 |
     | **2 T4, 4 workers, batch 32** | **0.017** |
     | yuca, 1 núcleo CPU (referencia) | 0.71 |
     | Kaggle, 1 núcleo CPU (referencia) | 1.25 |

     Se puntúan las mismas 2,100 de 2,500 filas que en CPU. Por aductos y energías, hay ~2.45 predicciones por candidato.
2. **El K que cabe.**
   - **Medido:** ICEBERG tardó 708 s en las 400 visibles con K=50 (48,900 predicciones, 0.0145 s cada una).
   - **Presupuesto:** con 7 h menos ~2 h de ranker en el oculto y 10 min de margen, quedan ~18,000 s → **K ≈ 1,200 candidatos por molécula**.
   - **Límite real:** hoy manda el volcado de 60 filas (`gen_rank.DUMP_ROWS`, el SHORTLIST de `assemble`), no el tiempo. Con K=50 la etapa añade ~12 min.
3. **Etapa integrada** (`casmi/iceberg_stage.py`, hook `gen_rank._dump_head`, `infer.py`):
   - el ranker escribe primero su submission;
   - un subproceso puntúa en las 2 T4 los 50 primeros de cada molécula, con tope de tiempo por deadline (7 h desde el arranque);
   - la fusión es `z(ranker) + 0.5·z(ICEBERG)` con el rank 1 bloqueado;
   - cualquier fallo deja la submission del ranker con un WARNING; el respaldo se probó en la v1 del kernel.
   - λ y K se eligieron fuera de fold con el ranker de producción (`scripts/iceberg_fuse_oof.py`, jobs 2250595 y 2250614): **Δ v3.2 +0.0016 [+0.0010, +0.0023]**, c1 +0.0004 [−0.0007, +0.0016], c2 popular +0.0030 [+0.0007, +0.0057]. Con el rank 1 libre se gana +0.004, pero c1 se vuelve ruidoso.
4. **Paridad y tiempo** (`scripts/iceberg_parity.py`):
   - **Ranker en yuca contra Kaggle GPU:** 400/400 listas idénticas.
   - **Scores ICEBERG, Kaggle GPU (2250670) contra yuca CPU (2250633)**, 400 moléculas: 18,550/18,550 filas, mismo patrón de NaN, Pearson 0.999994, mismo mejor candidato en 369/371.
   - **Submission final:** mismo top-1 en 400/400 y listas idénticas en el 91 %; el resto son intercambios entre casi-empates.
   - **Kernel `jqnx25/casmi26-gpu-infer` v2:** ranker 1,852 s + ICEBERG 716 s = **2,568 s**, `submission valid` dos veces, `changed_top1=0`.
- **Lectura honesta:** la etapa funciona y es barata, pero el MSG ICEBERG fuera de dominio aporta poco (≈ +0.002, por debajo del ruido del LB). Lo que vale es la infraestructura. Si el ICEBERG afinado con timsTOF de la subsección anterior pasa su corte, se sustituyen los checkpoints en `casmi26-iceberg-msg` y se vuelve a medir con `scripts/iceberg_fuse_oof.py`; el kernel no cambia.
- **Resultado en Kaggle (submission 59025810, kernel v3, job 2250687; enviada por la sesión de envíos):**
  - **LB público 0.353**, frente a 0.346 de fase3g (58898379): **+0.007, nuevo mejor público**. Se esperaba +0.002.
  - El +0.007 sigue dentro del ruido (sd ≈ 0.02 por Δ pareada; ~1 molécula de MRR en ~125). Lectura: confirma que la etapa no daña y apunta en la dirección del arnés, no que valga +0.007.
  - **El kernel GPU funciona en el oculto:** el score difiere del de fase3g con el mismo ranker, así que la etapa corrió y no cayó al respaldo; terminó dentro del tiempo. Visibles en la v3: ranker 2,365 s + ICEBERG 770 s = 3,135 s.
  - Pasa a ser la base: lo siguiente en GPU (ICEBERG afinado con timsTOF, K mayor) se mide contra 0.353.
- **K mayor que 50: no vale la pena** (2026-11-27, noche).
  - **Medición:** se puntuaron con ICEBERG MSG los rangos 0–200 del ranker de producción fuera de fold (filas: `scripts/iceberg_oof_cands.py`, jobs 2250699–2250702; scores: jobs 2250704–2250707, 64 CPU, 1.3–2.2 h cada uno). La cobertura de la cabeza sube de 0.446 a 0.617, que son todas las filas que ICEBERG puede puntuar.
  - **Δ v3.2 con el líder fijo y λ 0.5** (reportes `reports/lessons/iceberg_fuse_K100_2250704_2250705.json` y `iceberg_fuse_K200_2250704_2250707.json`):

    | K | Δ v3.2 [IC95] | c1 | c2 popular |
    |---|---|---|---|
    | 50 | +0.0018 [+0.0012, +0.0024] | +0.0004 | +0.0028 |
    | 100 | +0.0020 [+0.0013, +0.0027] | +0.0010 | +0.0034 |
    | 150 | +0.0020 [+0.0013, +0.0027] | +0.0010 | +0.0033 |
    | 200 | +0.0020 [+0.0012, +0.0027] | +0.0009 | +0.0032 |

  - **Lectura:** ICEBERG casi nunca rescata una verdad que está más allá del 50. El kernel se queda con K=50, porque más K solo cuesta tiempo en Kaggle.
  - **Con el líder libre:** se gana +0.0041 con K 50 y +0.0045 con K 100. En c1 da +0.0039 [−0.0011, +0.0097] y en c2 popular +0.0076 [+0.0003, +0.0150]. El IC de c1 todavía cruza cero. Soltar al líder es decisión del usuario; no se ha tocado.
  - **Auditoría pareada, libre contra fijo** (`scripts/iceberg_lead_audit.py`, job 2250713, `reports/lessons/iceberg_lead_audit_2250704_2250707.json`), medida por orden del usuario:
    - **Top 50, λ 0.5:** libre menos fijo da **+0.0023 [+0.0009, +0.0038]** en v3.2, y todas las clases salen positivas en el punto: c1 +0.0041 / +0.0020 y c2 popular +0.0031.
    - **Líderes correctos bajados contra respuestas subidas al 1:** en c1, 2+2 bajados contra 12+7 subidos, sobre 2,450 moléculas. En c2b, 15 contra 41; en c2q, 21 contra 40; en c3, 1+2 contra 5+9. El IC de c1 cruza cero porque hay pocos eventos, no porque haya daño: soltar casi nunca baja a un líder correcto.
    - **λ 1 libre es peligroso:** en c1 pierde tantos líderes como gana (11–15 contra 12–15). λ 0.25 libre es más conservador: +0.0017 y en c1 1 bajado contra 6–10 subidos.
    - **Lectura:** el candidato es **libre, top 50, λ 0.5**. Frente al ranker solo da +0.0041 y frente al 0.353 enviado, +0.0023 [+0.0009, +0.0038]. Cumple la regla automática (IC > 0, c1 y c2 popular sin daño). En el kernel bastaría con `lock_first: false` en `iceberg.json`. **No construido ni enviado**: falta decidir cómo entra el config sin tocar el dataset del 0.353.
    - **Construido** por orden del usuario (2026-11-28): dataset `jqnx25/casmi26-iceberg-free` (job 2250714; mismos checkpoints, `lock_first: false`), kernel `jqnx25/casmi26-gpu-infer-free` v1 (job 2250715) y zip `runs/2250720/casmi26_submission_v2026-11-28-gpu-fase3g-ice-free.zip` (job 2250720; assets e `infer.py` idénticos al zip del 0.353).
    - **Enviado** (59061000, kernel `casmi26-gpu-infer-free` v2, job 2250719: 2,793 s, `submission valid` ×2, `changed_top1=65`): **0.349**, −0.004 frente al 0.353 fijo cuando se esperaba +0.002. Con ~125 moléculas en el público es ruido compatible con la ganancia del arnés, pero no la confirma. El mejor público sigue siendo 0.353 (rank 1 bloqueado); las dos quedan como candidatas a final.
      - **Log:** 2,667 s, `submission valid` dos veces, los dos T4, `mismatch=0`, `changed_top1=65` de 371.
      - **Aviso:** ese 17.5 % de cambios de líder supera la tasa fuera de fold, que va de 0.020 en c1 a 0.146 en c2q (job 2250717). Instrucciones en `kaggle/inference_gpu_free/README.md`.
- **Cambio de checkpoints preparado** para cuando el afinado pase su corte. El procedimiento está en `kaggle/inference_gpu/README.md`.
  - `jobs/iceberg_swap_eval.sh` hace la comparación pareada contra el MSG en esas mismas filas (`iceberg_fuse_oof.py --ref-ice`).
  - `kaggle_iceberg_dataset.slurm` acepta `GEN_CKPT`, `INTEN_CKPT` y un `DS_ID` nuevo (`casmi26-iceberg-tims`); se niega a cambiar `casmi26-iceberg-msg`. La prueba sin subir (job 2250708) salió bien.
- **Aislamiento:** el kernel y los datasets GPU tienen ids propios (`casmi26-gpu-infer`, `casmi26-gpu-assets`, `casmi26-iceberg-msg`, `casmi26-py312-cu124-wheels`). No se tocó `casmi26-ruta3-*`.

#### Zip listo para la sesión de envíos

| zip | modelo | qué es | estado | qué se espera |
|---|---|---|---|---|
| `runs/2248384/casmi26_submission_v2026-11-24-fase3e-noprefix.zip` (assets `kaggle/assets/v2026-11-24-fase3e-noprefix`) | `data/artifacts/ltr_gen_sel_v1_pop_top100_pfxnone` | **Candidato.** Único cambio frente a la de 0.320 (58792113): `prior.json` `{"prefix": "none"}`; la lista final ya no antepone los hits de librería, el ranker ordena todo | verificado: 458 tests en verde (2248386); `infer.py --local` con `prior: {'prefix': 'none'}`, `submission valid`, 0 WARNING, 587 s para las 400 visibles en 4 CPU (2248385); arnés por la función real s0–2 (2248371) y reservadas s3–4 (2248377). **Sin enviar** | ≈ **0.34** (pesos v3.2, todo fuera de fold: +0.018; ruido sd ≈ 0.02, rango 0.32–0.36). Cumple la regla de envío: IC > 0 en c1, c2′, c2″ y c3; c2 popular sube. Alternativa conservadora ya construida: `..._pfxagree` |
| `runs/2250684/casmi26_submission_v2026-11-27-gpu-fase3g-ice.zip` (assets `kaggle/assets/v2026-11-27-gpu-fase3g-ice` = dataset `jqnx25/casmi26-gpu-assets`, ya subido; kernel `kaggle/inference_gpu` = `jqnx25/casmi26-gpu-infer`) | fase3g (`ltr_gen_sel_v2_mix_r500_pfxnone`, la de 0.346) + etapa ICEBERG en GPU | **Candidato GPU.** Único cambio frente a 0.346: reordenación leader-safe de ICEBERG (top 50, λ 0.5, rank 1 bloqueado) en las 2 T4 | verificado: tests en verde (2250658, 2250669); kernel v2 en Kaggle (job 2250670): `submission valid` dos veces, `changed_top1=0`, 2,568 s para las 400 visibles; paridad con yuca CPU (2250682). Leer `kaggle/inference_gpu/README.md` antes de enviar. **Enviado** (59025810, kernel v3): **0.353** | ≈ 0.346 + 0.002 (Δ v3.2 +0.0016 [+0.0010, +0.0023], c1 sin daño, c2 popular +0.003; por debajo del ruido del LB). Cumple el criterio de IC > 0, pero la ganancia es mínima: el usuario decide si gasta un envío |
| kernel `jqnx25/casmi26-gpu-infer-mx` v1 (carpeta `kaggle/inference_gpu_mx`, dataset nuevo `jqnx25/casmi26-multiplex-overlay`, job 2250783/2250785) | el 0.353 + overlay de rank 1 desde GNPS MULTIPLEX-SYNTHESIS (`casmi.overlay_stage`; coseno ≥ 0.80, ≥ 4 picos, sin match propio ≥ 0.90; banda 0.72–0.80 → rank 2) | **Diagnóstico.** Única diferencia frente al 0.353: el dataset del overlay | verificado: 573 tests (2250782); kernel v1 en Kaggle (job 2250787): `submission valid` tres veces, overlay 158 s, total 2,690 s; salida visible idéntica byte a byte al 0.353 (en el visible no se activa: copias de enveda-180). Arnés (2250772): 21 activaciones en 8,450 preguntas, 15 aciertos, 4 rank 1 rotos. **Enviado** (59081101): **0.354**, banda neutra (+0.001; ≥ 0.357 era adoptar) | ≥ 0.357: hay moléculas tipo MULTIPLEX en el test, se adopta; 0.353: neutro; ≤ 0.349: no se adopta. Leer `kaggle/inference_gpu_mx/README.md` |
| `runs/2250720/casmi26_submission_v2026-11-28-gpu-fase3g-ice-free.zip` (assets iguales a los de la fila anterior; kernel `kaggle/inference_gpu_free` = `jqnx25/casmi26-gpu-infer-free`, dataset `jqnx25/casmi26-iceberg-free`) | fase3g + ICEBERG con el líder libre | **Candidato.** Único cambio frente al 0.353 (59025810): `lock_first: false` en `iceberg.json` | verificado: tests en verde (2250712, 2250716); kernel v1 en Kaggle (job 2250715): `submission valid` dos veces, `mismatch=0`, `changed_top1=65`/371, 2,667 s. **Enviado** (59061000, kernel v2): **0.349** | ≈ 0.353 + 0.002 (libre menos fijo +0.0023 [+0.0009, +0.0038]; c1 +0.0020 / +0.0041; c2 popular +0.0031). Cumple la regla automática. Aviso: en el visible el líder cambia más que en el arnés (17.5 % frente a ≤ 15 %) |

Exportaciones con todas las features para experimentos offline de minutos (`scripts/ltr_offline_cv.py`, `scripts/ltr_transfer.py`, `scripts/lib_negative_evidence.py`, `scripts/np2_channels.py`): `runs/2248346/topn` (producción, v3.1 s0–4), `runs/2248347/topn` (base justa con ensemble augreg, v3.1 s0–4), `runs/2248348/topn` y `runs/2248344/topn` (panel np2).

#### Receta pública de 0.495: inventario y apuestas que salen de él (2026-11-28)

Inventario: `research/inventario_receta_publica_2026-11-28.md`.

- **La receta:** es una cadena de copias. Casi todo el valor está en la base (dmitriigluzdov v13 → v55, de 0.341 a 0.455); encima van unas 8 capas de +0.001 a +0.006.
  - Nuestro 0.353 se parece a su v17 (0.366).
  - Lo que nos separa de ellos es la **arquitectura de ensamble**: segundo motor, RRF por identidad y reglas de puesto fijo. No son mejores modelos.
- **Regenerar sus pesos no da su score.** Sus propios autores lo midieron: un FPNet propio perdió los 7 cambios (0.418–0.443 frente a 0.456), y el modelo neural propio bajó de 0.479 a 0.460, por la calibración en cadena.
  - Su segundo motor usa tablas sin generador: no es reproducible.
  - Decisión del usuario: no copiar la receta; traer sus **ideas**, reimplementadas.
- **Apuestas aprobadas por el usuario el 2026-11-28:**
  1. **GLACIER en el reorden final** (esta sesión).
     - Scores sobre las mismas filas que el ICEBERG del 0.353 (jobs 2250731–34): top 50 de los exports v3.1/v2h y rangos 0–100 fuera de fold.
     - Fusión: `casmi.iceberg_stage.combine_signals` (blend o GLACIER primero) y `scripts/iceberg_fuse_oof.py --gla`, con Δ pareado contra la misma config solo con ICEBERG (job 2250737 → `reports/lessons/glacier_fuse_oof_2026-11-28.json`).
  2. **Segundo motor propio + fusión RRF** (para gcons): `docs/gcons_apuesta_dos_motores.md`.
  3. **Recursos externos E4:** LOTUS, PubChemLite, ChEBI, LIPID MAPS y GNPS.
     - Índices en los jobs 2250740/41; descarga verificada con md5 en el job 2250743; se registran en `data/external/SOURCES.md`.
     - **Aviso del foro:** como candidatos aportan +0.1 % de cobertura sobre PubChem ∪ COCONUT, y las banderas de "está en una DB curada" lucen en holdout y perjudican en el LB. Su uso razonable es como pool reducido del segundo motor y como bonus NP del prior, siempre medido.
- **Del foro, relevante para el afinado de ICEBERG:** alguien reportó que afinar con timsTOF (enveda-180 es química drug-like) bajó el LB de 0.337 a 0.328. Coincide con nuestro generador afinado (c1 −0.038).

#### Segundo motor + fusión RRF: versión barata medida y negativa (2026-11-29, job 2250932)

Script `scripts/rrf_two_engines.py` (commit e57fe8c), informe `reports/lessons/rrf_two_engines_2250932.json`, log `logs/casmi-rrf2_2250932.out`. Motor 1 = ranker de producción fuera de fold (`runs/2250563/oof.parquet`); motor 2 = lista de 40 identidades ordenada por una señal de los exports, sin popularidad; fusión `1/(3+r1) + w2/(3+r2)` por identidad, 8,450 moléculas, bootstrap pareado por clúster.

- **Cada motor 2 solo es mucho más débil que el motor 1** (v3.2: motor 1 0.361; análogos 0.202; vecinos 0.191; encoder+análogos 0.167; encoder+fragmentos 0.137; encoder 0.105; fragmentos 0.108, con solo el 11 % de las filas puntuadas).
- **Ninguna de las 64 configuraciones mejora el v3.2.** La mejor es neutra (vecinos, w2 0.3, líder bloqueado: −0.0005 [−0.0009, +0.0000]); con el líder libre y w2 ≥ 0.6 se pierde de −0.02 a −0.11. c2 popular y c2′ bajan en todas (de −0.001 a −0.20).
- **Lo único positivo es c3** con los motores de encoder (v31:c3 +0.004 a +0.011, IC > 0), que con su peso de 0.11 vale ≈ +0.001.
- **Lectura:** las opciones (a) propagación de análogos y (b) huella sola de `docs/gcons_apuesta_dos_motores.md` ya son estas señales; como segundo motor no rinden. La fusión por rango solo ayuda con un motor 2 de fuerza parecida al 1 y errores distintos, y no tenemos ninguno (el de la receta pública sale de tablas no reproducibles). Queda sin medir la opción (c), pool más ancho, que el foro da en +0.1 % de cobertura. No se construye nada sobre esto.
- **Plazo del curso:** el profesor lo amplió hasta el 2026-12-05 como máximo (dicho por el usuario el 2026-11-29).

## 13. Sesión «objetivo 0.600» (2026-11-29, tarde) — **lo más reciente**

Orden del usuario: llegar a 0.600 sin detenerse y documentando todo. Desde hoy se permiten hasta 3 subagentes a la vez (Opus 5.5, esfuerzo medio).

### Inteligencia fresca (jobs 2250934, 2250937, 2250938; solo metadatos y código público, nada de pesos)

- **Tablero (2026-11-30 00:25 UTC, 6,314 equipos):** líder pjmathematician **0.569** (el 11-23 tenía 0.526); puestos 2–10 entre 0.554 y 0.536; el puesto 20, 0.527. Nosotros: **0.354, puesto 4,040**. 0.600 está por encima del líder.
- **Notebooks públicos:** subieron de 0.505 a **0.511–0.522**. Capas nuevas desde el 11-23, todas sobre la misma base congelada de 0.465:
  - **Tier de productos naturales virtuales** (ishankarnick, 0.505 → 0.509): las 710,701 estructuras del pool NP pasadas una vez por 45 transformaciones de un paso (metilo, OH o acetilo puesto o quitado; un azúcar; un doble enlace) → 47.7 M estructuras indexadas por masa. Las ~2,800 de la ventana de cada molécula se puntúan con los FPNet; entran al rank 1 solo con margen 1.5 y, si no, a los puestos 3–10. Sobre cinco bases dio de +0.001 a +0.008.
  - Ensamble de dos scorers neurales, sincronía de masa neutra entre modos, overlay de librería externa consciente del aducto, «congener» y «CE fix» (0.518–0.522; sin leer a fondo).
- **Sondas del tablero publicadas por ishankarnick, útiles para nosotros:**
  - Su «grupo débil» (sin match de librería > 0.825, sin cambio del overlay, solo espectros positivos) lleva 0.127 de su 0.500. Al invertir esas listas cayó a 0.006: **ahí la respuesta está en el rank 1 o no está**; reordenar esas listas no puede ayudar.
  - El top 25 del tier virtual, enviado solo, da 0.000 en el grupo débil y 0.024 fuera de él.
- **alexchilton, 205 envíos:** de 77 brazos de un solo parámetro, 5 ganaron más de +0.002 (máximo +0.006) y 42 perdieron. Su score subió copiando notebooks nuevos, no ajustando.
- Texto de los 16 notebooks leídos: `runs/2250937/kernels/`, `runs/2250938/kernels/`. Job nuevo: `jobs/intel_pull_refs.slurm <owner/slug> ...`.

### Lectura

- La distancia a los públicos (0.52) no es una pieza: es una base de 0.465 afinada con miles de envíos más ~15 capas de +0.001 a +0.008.
- Dos datos apuntan a lo mismo: en el arnés el rank 1 lleva casi todo el MRR (c2′ 0.435 de 0.536) y en el tablero de los públicos los puestos 2–25 del grupo sin evidencia valen ~0. Si a nosotros nos pasa igual, los puestos 2–25 se pueden dedicar a hipótesis alternativas (clase 3, otra fórmula, otro canal) sin riesgo.

### En curso

| qué | quién | estado |
|---|---|---|
| **Diagnóstico «solo rank 1»** del 0.353: `KEEP_TOP = 1` en `infer.py` (commit 1f0a49b, 590 tests en verde, job 2250947); kernel `jqnx25/casmi26-gpu-infer-top1` v1 (`kaggle/inference_gpu_top1`, job 2250951) | preparado por la sesión principal; **verificación del log y envío traspasados a la sesión de envíos** (2026-11-29) | **enviado** (59132439): **0.275**. Los puestos 2–25 valen 0.078 en el público (22 %; el arnés decía ≈ 14 %): ≤ 0.30 → **se protegen** |
| Slate de hipótesis en los puestos 2–25 sobre el OOF de producción (`scripts/slate_slots.py`) | subagente | en curso |
| Pertenencia a bases curadas E4 (LOTUS, PubChemLite, ChEBI, LIPID MAPS) como prior o canal (`scripts/curated_channel.py`, `data/artifacts/curated_e4_v1/`) | subagente | en curso |
| Tier de NPs virtuales propio con `casmi/generate.py` (`scripts/virtual_tier.py`, `data/artifacts/virtual_tier_v1/`): tamaño y recall en c3 | subagente | en curso |

**Regla de envíos, repetida por el usuario el 2026-11-29:** todo lo que sube a Kaggle (versión de dataset, push de kernel, submission) lo hace **solo la sesión de envíos** («Submissions a Kaggle desde Yuca»). Las demás sesiones construyen, verifican en local, commitean y le mandan el traspaso; además le dan al usuario un resumen sencillo de qué se sube, cómo está armado y por qué puede servir. El push del kernel `casmi26-gpu-infer-top1` v1 lo hizo esta sesión por error antes de esa aclaración; no se envió nada a la competencia.

#### Apuestas de la sesión «DreaMS / priors» (2026-11-29, tarde)

Todo medido fuera de fold con la config P1 (exports v2h + v3.1, 500 rondas), pareado contra `reports/lessons/prod_P1_mix_r500.json`. Herramientas nuevas y reutilizables: `scripts/augment_export.py` (añade columnas a un export por identidad, `ik14` o `(seed, molecule_id, smiles)`; `--mask-where is_generated`), `jobs/casmi_side_feature_cv.slurm`, `scripts/side_truth_stats.py`, `jobs/casmi_script.slurm`.

- **Documentación LOTUS / COCONUT como features** (`scripts/np_side_features.py`: organismos, referencias y tripletas de LOTUS; nivel de anotación y NP-likeness de COCONUT): **no robusto, sin candidato.**
  - Sin tapar las filas generadas da c3 +0.17: **fuga del arnés** (la tabla por identidad reconoce verdades que el arnés quitó del pool). Cualquier tabla por identidad tiene que ir con `--mask-where is_generated`.
  - Tapada, unión por identidad (2250981): c2′ +0.019 [+0.007, +0.032], resto ≈ 0. Unión por `ik14`, la clave del pool en inferencia (2251005): c2′ +0.010 [−0.002, +0.021], c1 −0.005 / −0.004. El efecto cambia a la mitad entre dos corridas casi equivalentes: ruido de esta validación ≈ ±0.01 en c2′.
  - No es sesgo de documentación: solo el 36 % de las verdades c2′ está en LOTUS, frente al 44 % de los candidatos COCONUT que compiten (`reports/lessons/side_truth_stats_np.json`).
  - Queda el mecanismo, inerte: `casmi/sidefeat.py` (tabla `side.parquet` + `side.json` en el directorio del modelo, unida por `ik14` en `candidate_frame`; `train_ltr_from_exports.py --side`). Suite completa 645 en verde (2251006).
- **DreaMS** (pesos de Zenodo 10997887, descargados el 11-23 y sin usar hasta hoy): entorno `$CASMI_ROOT/dreams-venv` (`jobs/casmi_dreams_env.slurm`; torch ROCm de `pydeps` por PYTHONPATH; paquete `msml` registrado en `SOURCES.md`). ~1,000 espectros/s en una MI210, 29/s en 8 CPU.
  - Embeddings de toda la librería (2,516,802 filas) y de las consultas de v3.1 y v2h s0–4: `runs/dreams_emb_v1` (5 GB; `scripts/dreams_embed.py`, job 2250955).
  - **Análogos por coseno DreaMS como features** (`scripts/dreams_analog_feats.py`, 6 features; job 2251004): **nulo** (c1 +0.002 / +0.005, c2 popular −0.005, c2′ −0.000, c2″ +0.007 [−0.001, +0.015], c3 +0.003 / +0.001; todos los IC cruzan cero). Cerrado.
  - **Fingerprints con el backbone afinado** (`scripts/train_dreams_fp.py`, jobs 2250983 lr 3e-5 y 2250984 lr 1e-4, 6 épocas, ~6 h): **cerrado, nulo.** val_cos 0.625 (lr 3e-5) y 0.645 (lr 1e-4). Medición: `jobs/casmi_dreams_fp_cv.slurm` (features `dfp_*`), reportes `reports/lessons/dfpcv_*.json`.
    - Un checkpoint temprano (paso 5,000, val_cos 0.56) dio c2″ +0.023 [+0.013, +0.034] (2251038); con los modelos finales desaparece: lr 3e-5 (2251055) todo ≈ 0; lr 1e-4 (2251056) c2′ −0.011 [−0.022, −0.002]; promedio de los dos (2251261) todo cruza cero. Las tres corridas difieren menos que el ruido de semilla del reentreno (~0.015 por clase).
    - Como reemplazo del encoder propio (2251262, sin `enc_*`): c2b +0.012, c2′ −0.013, c2″ −0.011, c3 v3.1 −0.013 [−0.020, −0.007].
    - Cada encoder ordenando solo (`scripts/single_feature_mrr.py`, `single_feature_mrr_2251056.json`): en v2h DreaMS ≈ propio (c1 0.24 vs 0.28, c2b 0.41 vs 0.32); en v3.1 el propio dobla a DreaMS (c2′ 0.117 vs 0.066, c3 0.114 vs 0.054). Esa asimetría destapó lo de abajo.
    - Entrenamientos de variantes 2251051 (cap 16) y 2251052 (semilla 1) cancelados a las ~5 h.
  - **Encoder dentro de muestra en el export v3.1 de producción** (abierto, 2026-11-30): `runs/2248346/topn` se generó con `runs/2247525/enc_pred` (valor por defecto de `jobs/casmi_export_topn.slurm`), cuyo encoder se entrenó solo con las exclusiones de v2 y por tanto vio las verdades c2′/c2″/c3 de v3.1 (`reports/fase3_ltr_gen.md`: «el encoder es in-sample en c2′»). Las predicciones fuera de muestra existen desde el 11-23 (`data/artifacts/enc_pred_2248046/v31`) y no se usaron. Consecuencia posible: el arnés v3.1 está inflado y el ranker final, entrenado con esas filas, confía de más en `enc_*` frente a moléculas nunca vistas. Medido (`jobs/casmi_export_v31_encpred.slurm`, `jobs/casmi_enc_honest_cv.slurm`, `jobs/casmi_enc_swap_cv.slurm`; `ltr_union_cv.py --train-topn` entrena con un export y puntúa otro de las mismas moléculas; 3 semillas en bolsa):
    - **El arnés v3.1 estaba inflado.** Producción medida con su encoder fuera de muestra (gemelo del d256L4 entrenado con `encoder_excl_v31.json`, job 2251288, val_cos 0.631; export 2251290; `enc_swap_P_2251291.json`): c2′ 0.519 (antes 0.531), c2″ **0.542** (antes 0.616), c3 **0.090** (antes 0.130), c1 0.927. Las Δ pareadas entre modelos siguen valiendo; los valores absolutos de c2″ y c3 no.
    - **Reentrenar el ranker con features honestas y el mismo encoder no gana** (`enc_swap_D1_2251291.json`): todo cruza cero (c2″ +0.005, c3 +0.004 [−0.001, +0.008]). El ranker no «confía de más»; simplemente el encoder vale menos de lo que el arnés decía.
    - **Candidato: ensamble de 4 encoders (`encoder_augreg_v31_s1..s4`, val_cos 0.692) en v2h y v3.1** (exports 2251286 y 2251282; `enc_swap_D_2251291.json`, pareado contra producción honesta): c1 v2h **+0.012 [+0.003, +0.021]**, c1 v3.1 +0.005 [−0.009, +0.018], c2 popular +0.005 [−0.006, +0.015], c2b **+0.043 [+0.031, +0.055]**, c2′ −0.005 [−0.017, +0.007], c2″ **+0.050 [+0.032, +0.067]**, c3 −0.001 / +0.006. En v3.2 ≈ +0.005. El 11-23 se había dado por «no concluyente» porque se comparó contra la base con fuga.
    - **Construido y verificado en local, sin subir** (`reports/lessons/ens4_encoder_candidate_2026-11-30.md`): ranker `data/artifacts/ltr_gen_sel_v5_ens4_r500_pfxnone` (2251325), assets `kaggle/assets/v2026-11-30-gpu-fase3g-ice-ens4` (2251335, worktree limpio, 785 tests), kernel `kaggle/inference_gpu_ens4`; `infer.encoder_dirs` y `ENCODER_DIRS` en el staging. Local 724 s vs 591 s (+22 %). `verify_candidate` (2251340): lo técnico en ✅; faltan fila en `lb_log`, cupo diario y log del kernel. **Aviso:** en el test visible baja (MRR 0.081 → 0.047, Δ −0.034 [−0.040, −0.028], líderes casi iguales), mismo signo que retuvo a la fusión de gemelos. Pendiente de traspaso a la sesión de envíos; decide el usuario.

### Dos vías (decisión del usuario, 2026-11-29, noche)

- **Vía propia** (`code/`, esta sesión): la apuesta que se entrega al profesor. Sin pesos ni tablas de terceros.
- **Vía rápida** (`~/casmi26/rapida/`, sesión aparte): clon de la mejor libreta pública (0.511 medido) más nuestro pipeline fusionado como motor independiente; busca plata u oro. Regla en `CLAUDE.md` («Dos vías»); encargo en `docs/prompts/via_rapida_2026-11-29.md`. La sesión no se pudo abrir desde aquí (el usuario estaba en Remote Control): la abre él en la app de escritorio.
- **Envíos:** 5 diarios compartidos; prioridad de score para la vía rápida, diagnósticos para la propia; todo sube por la sesión de envíos.
- **Estimación dada al usuario para el híbrido:** 0.515–0.525 central, 0.53–0.54 optimista; 0.60 no es alcanzable (líder 0.569).

### Resultados del día en la vía propia (2026-11-29/30)

| qué | resultado | estado |
|---|---|---|
| **Diagnóstico «solo rank 1»** (59132439) | **0.275**: los rank 1 del 0.353 valen 0.275 y los puestos 2–25, 0.078 (22 %; el arnés decía 14 %) | los puestos 2–25 se protegen; la palanca es decidir mejor entre los primeros cinco |
| Slate de hipótesis en los puestos 2–25 (`reports/lessons/slate_slots_2026-11-29.md`) | invertirlos cuesta −0.033; forzar familias pierde; MMR suave +0.0009 | cerrada |
| Bases curadas E4 como prior o canal (`curated_channel_2026-11-29.md`) | +0.003/+0.004 en v3.2, nada en c2′; lo que usa COCONUT es fuga del arnés | cerrada; tabla en `data/artifacts/curated_e4_v1/` |
| Tier de NPs virtuales (`virtual_tier*_2026-11-29.md`) | v1 32 M y v2 44.5 M de estructuras; recall honesto de c3 0.53 → 0.57; con compuerta (sin COCONUT en el top 5 y margen del líder < 1.5 z) v3.2 +0.0013 [+0.0005, +0.0021], confirmada en s3–4 | en pausa: entra en los puestos 2–25, que valen puntos reales; no integrada en inferencia |
| Auditoría de identidad (`identity_audit_2026-11-29.md`) | sin fugas ni créditos perdidos; fusionar la evidencia de los gemelos tautoméricos: c2 popular +0.012 [+0.003, +0.023] | candidato construido (fila siguiente) |
| **Candidato fusión de gemelos** (`twins_merge_candidate_2026-11-29.md`): modelo `ltr_gen_sel_v4_mix_r500_pfxnone_twinsM2`, assets `kaggle/assets/v2026-11-30-gpu-fase3g-ice-twinsM2`, interruptor `twins.json` | paridad 0/345,281; +3–5 % de tiempo; 661 tests | **sin traspasar**: pendiente explicar por qué cambia el rank 1 en 79 de 400 visibles |
| **Diagnóstico «grupo débil»**: kernel `casmi26-gpu-infer-weak` (`kaggle/inference_gpu_weak`; `answer_if: no_lib_hit` + `ANSWER_MODE = 'pos_only'`) | verificado en local (job 2251085) | traspasado a la sesión de envíos; segundo diagnóstico del día autorizado por el usuario |
| Modelo de cabeza de lista (segunda etapa sobre el top 5/10 con todas las señales y umbral para cambiar al líder) | — | subagente en curso |
| Digest de las libretas públicas (`research/digest_notebooks_2026-11-29.md`) | techo público medido 0.511; única capa nueva con Δ medido: el tier virtual | hecho |

### Resultados de la noche del 2026-11-29/30 (vía propia)

| qué | resultado | estado |
|---|---|---|
| Candidato fusión de gemelos, comprobación de los 79 cambios de rank 1 (`twins_merge_candidate_2026-11-29.md`, «Cambios de rank 1») | 78 líderes distintos por identidad; MRR del visible −0.022 [−0.028, −0.017]; la causa es el reentreno, no la fusión (la fusión sola mueve 1 líder) | **retenido, no se envía** |
| Ruido de reentreno | cambiar solo la semilla del ranker mueve 54 de 400 líderes del visible y, fuera de fold, c2′ −0.014 / −0.010 y v3.2 −0.0025 / −0.0000 (`mass_leak_seednoise_s{1,2}_*.json`) | **regla nueva:** una Δ de reentreno menor de ~0.003 en v3.2 o ~0.015 en una clase no se distingue del ruido de semilla; hay que comparar contra varias semillas |
| Test visible (`visible_exact_match_2026-11-29.md`, `lib_only_audit_2026-11-30.md`) | la verdad es el mejor hit de librería con coseno 1.000 en 400/400 y el ranker la pone primera en el 1 %; no hay filas «solo de librería» (hipótesis refutada): el modelo degrada la coincidencia exacta como a los señuelos casi idénticos de c2b | para el score no se toca; para la entrega, puerta propuesta `{"cos": 0.999, "matched": 10}` (−0.0001 en v3.2), sin implementar: decide el usuario |
| Modelo de cabeza de lista (`head_rerank_2026-11-30.md`) | cabeza de 10, cambio de líder en el 15 % más confiado: v3.2 +0.0086 [+0.0049, +0.0122] en s3–4; conservadora solo con ICEBERG (~2 % de cambios): +0.0046 [+0.0025, +0.0068]. Toda la ganancia viene de ICEBERG/GLACIER | sin integrar; proyección al tablero 0 a +0.005 |
| Fuga de procedencia en `mass_err_ppm` (`mass_leak_2026-11-30.md`) | existe en los datos (AUC 0.72–0.88 para delatar la verdad dentro de su fórmula), pero el ranker de producción **no la usa**: permutarla da Δ 0.0000 en todas las clases; LightGBM la deja dentro de un mismo bin | cerrada; sanear la columna antes de construir features nuevas por fórmula |
| Diagnóstico «grupo débil» (59138790, enviado 04:23 UTC) | **0.080** (≤ 0.09: también perdemos en el grupo débil, ≈ 0.047 de la brecha; el resto, ≈ 0.10, está en el lado con hit) | no es final |
| Cabeza de lista v1, solo ICEBERG (`head_stage_candidate_2026-11-30.md`) | regla `reorder`, umbral 1.4591 (~2 % de cambios de líder): v3.2 +0.0037 [+0.0021, +0.0055] en s3–4; c2 popular +0.0128 [+0.0051, +0.0217]; 2 líderes correctos perdidos frente a 30 verdades subidas; kernel `casmi26-gpu-infer-head` v1 verificado en Kaggle (job 2251228: 21 cambios de líder, paridad con lo local, `submission valid` ×3) | **enviado 59182301 → 0.366** (+0.013 frente al 0.353); pasa a producción |
| Red test-test como post-proceso (receta N-1c + D-L1 del linaje público: coseno modificado ≥ 0.6 y ≥ 6 picos, voto w⁴·Tanimoto al top 5 de los vecinos, `z(−log r) + 0.35·z`, líder bloqueado; `casmi/net_stage.py`, informe previsto `net_stage_2026-11-30.md`) | lanzado el 2026-11-30 tras revisar qué piezas del linaje seguían sin probar en el tablero: E180X descartado (`gnps_e180x_diag_2026-11-28.md`), overlay MULTIPLEX neutro (0.354), APRIOR nulo; la red solo se había probado como feature del LTR. El arnés solo sirve de control de daño; la ganancia (+0.004–0.006 en el linaje) solo se lee en el tablero | **hecho** (`net_stage_2026-11-30.md`, jobs 2251297 arnés, 2251299 visible, 2251306 suite: 775 pasan). Arnés, brazo `dl1` (λ 0.35, con anclas de train, líder bloqueado): v3.2 +0.0002 [−0.0003, +0.0007]; c1 +0.0008/+0.0011; c2 popular −0.0004 [−0.0025, +0.0018]; c2′ −0.0019 [−0.0036, −0.0001]; 0 líderes cambiados. **Sin anclas daña** (v3.2 −0.0005, IC < 0): lo neutro viene de las anclas, no de la red. Visible sin anclas +0.0016 (con anclas +0.064 es artefacto: el visible son copias de train). 43 s para 400 moléculas en yuca. Kernel `kaggle/inference_gpu_net/` + dataset nuevo `casmi26-net-stage`; **traspasado a la sesión de envíos como diagnóstico de baja prioridad**, después del score del kernel de cabeza. Lectura pre-registrada frente a ese score: ≥ +0.008 ganancia, ±0.003 neutra, ≤ −0.004 negativa. Sin correr de punta a punta todavía |
| Anatomía del grupo débil en el arnés (`weak_group_anatomy_2026-11-30.md`, jobs 2251327/2251333; sin hit de librería y solo positivos) | el arnés le da 0.115 [0.107, 0.122] y el tablero midió 0.080; el total sí cuadra (0.361 frente a 0.353): el arnés reparte mal entre estratos (el grupo débil real tiene menos c2 popular y más c3, o más preguntas sin energía de colisión / con [M+Na]+). En ese estrato la verdad está en r1 40 %, r2–5 17 %, r6–25 9 %, puntuada > 25 8 %, ausente 27 %. Con un solo modo la verdad falta de las filas puntuadas en el 12–16 % de c2 frente al 3–5 % con dos modos. Lo peor: [M+H]+ sin energía de colisión (37 % de la mezcla, MRR 0.436, 31 % ausente) y patrones con [M+Na]+ (MRR 0.27–0.45). Techos (oráculos, puntos v3.2): recall +0.064 (c2 +0.025, c3 +0.040), elegir líder +0.044, profundidad +0.018 | siguiente apuesta: recall de c2 en preguntas de un solo modo (fila siguiente) |
| Recall en preguntas de un solo modo (`single_mode_recall_2026-11-30.md`, jobs 2251350 diagnóstico, 2251354 masas, 2251381 medición) | la verdad ausente en c2 popular / c2′ (12.9 % / 15.8 % con un modo) queda **fuera de la ventana de masa** por precursores malos de espectros públicos: **artefacto del arnés** (en train timsTOF 0 % se desvía > 10 ppm; en el visible la dispersión q99 es 3.7 ppm). Solo c2″ pierde por el corte de 800 filas (12.0 %). Arreglo probado sin reentrenar (1,600 filas si la molécula tiene un solo modo, `CASMI_SELECT_SINGLE_TOTAL`): recall de c2″ +0.039, pero v3.2 −0.0010 [−0.0019, −0.0003], s3–4 −0.0013 [−0.0026, −0.0001], c2 popular −0.004 y c1 v2h −0.003 con IC < 0; 25 líderes correctos perdidos frente a 12 ganados. Dato: el 76 % de las moléculas del visible son de un solo modo | **parada; interruptor apagado por defecto.** El recall de c2 no es la palanca del grupo débil; queda la elección del líder en el top 25 |
| Cabeza de lista v2, ICEBERG + GLACIER (`head_stage_v2_candidate_2026-11-30.md`, job 2251215) | al 2 % de cambios, v2 − v1 +0.0005 [−0.0010, +0.0020]; al 10 % contra la v1 entregada +0.0036 [+0.0010, +0.0062], pero v2h:c1 −0.0020 (4 líderes correctos perdidos), c2 popular +0.0012 [−0.0099, +0.0113] y −0.022 (IC < 0) en moléculas sin [M+H]+; 31 líderes correctos perdidos en total frente a 2 de la v1 | **parada, no se construye**; el código queda inactivo (commit 0485f2b). GLACIER solo aporta moviendo ~10 % de los líderes, el régimen que el tablero ya castigó (0.349 frente a 0.353) |
| Candidato ens4 en Kaggle (sesión de envíos, kernel job 2251361) | `casmi26-gpu-infer-ens4` v1 + dataset `casmi26-gpu-assets-ens4`: log limpio, sin `WARNING fallback`, ranker 2,158 s (el 0.353: 2,365 s), `submission valid` ×2 | en cola head → net → ens4; **no se envía sin el OK del usuario**. No hace falta la variante de 2 miembros |
| Rankers especialistas como motor 2 (`jobs/casmi_specialist_cv.slurm`, job 2251390; `rrf_two_engines.py --scores2`; `spec_fuse_2251390.json`, `spec_{nopop,nolib,spectral,v31only,v2honly}_2251390.json`) | motor 1 = ranker completo sobre los exports honestos de ens4 (v3.2 0.355). Solos: sin popularidad 0.332, sin librería/análogos 0.322, solo espectral 0.203, entrenado solo con v3.1 0.337, solo con v2h 0.346. Fusión por identidad (RRF w 0.3/0.6/1, líder libre o bloqueado, «líder del motor 2 al puesto 2»): **ninguna de las 40 configuraciones gana**; la mejor +0.0003 [−0.0002, +0.0007] y con peso ≥ 0.6 pierden c2 popular o c2′ con IC < 0. «Líder al puesto 2»: sin popularidad −0.0011 [−0.0018, −0.0003] | **cerrada.** El puesto 2 del propio ranker vale más que el líder de cualquier especialista: sus errores son los mismos. Un segundo motor solo serviría con señal nueva, no con un subconjunto de las mismas features |
| ¿La etapa de cabeza se suma a ens4? (`jobs/casmi_head_ens4.slurm`, job 2251392, `head_ens4_oof_2251392.json`) | mismos pasos que el candidato de cabeza, sobre el orden fuera de fold del ranker ens4 (`runs/2251291/oof_D.parquet`). ens4 solo 0.3550; + fusión ICEBERG +0.0022 [+0.0015, +0.0029]; + cabeza `reorder` al 2 % (umbral 1.2947): **+0.0035 [+0.0020, +0.0052] en s3–4** sobre la lista fusionada (s0–2 +0.0022; todas +0.0028 [+0.0017, +0.0039]), igual que sobre producción (+0.0037). Medición algo pesimista: los scores ICEBERG son los calculados para el orden de producción y cubren el 59.3 % de las filas de cabeza (en producción 61.8 %) | **las dos mejoras se suman** en el arnés (ens4 ≈ +0.005, cabeza ≈ +0.003). Modelo de cabeza para el orden ens4: `data/artifacts/head_v1_iceonly_ens4` (job de entrenamiento lanzado). El dataset combinado no se arma hasta tener el score del kernel de cabeza y el de ens4 |
| ¿Cabeza más agresiva tras el 0.366? (`head_stage_rates_2026-12-01.md`; jobs 2251434, 2251438–40) | misma cabeza v1, solo cambia la tasa de cambio de líder (2–30 %). Contra el 0.353 en s3–4: 2 % +0.0037, 5 % +0.0049, 8 % +0.0048, 10 % +0.0041, 15 % +0.0027, 30 % −0.0017. Pareado contra la enviada (2 %): 5 % **+0.0012 [−0.0003, +0.0027]** en s3–4 (todas +0.0014 [+0.0005, +0.0025]); 8 % +0.0011 [−0.0009, +0.0030] con c1 v2h −0.0041 | **se queda el 2 %.** El 5 % no cumple la regla (IC incluye 0 en confirmación) y vale +0.001, bajo el ruido del tablero; del 8 % en adelante pierde la clase 1. El +0.013 del tablero no se explica subiendo la tasa |
| Red test-test en el tablero (59187210; `net_stage_2026-11-30.md` §7b) | 0.367 frente a 0.366 de la cabeza: neutral. Arnés: v3.2 +0.0002 [−0.0003, +0.0007], c2′ con IC < 0 | **cerrada, no entra a producción.** El kernel de producción de la vía propia es el de cabeza |
| Tier virtual v2 + ICEBERG como juez (subagente de la sesión c3b899a5, lanzado el 12-01 UTC) | medir en el arnés si ICEBERG sobre las mejores filas honestas del tier (`runs/2251072/tier_rows`) convierte el recall de c3 en MRR, contra la lista del 0.366 | **en curso**, solo medición; informe previsto `virtual_tier_iceberg_2026-12-01.md`. Otras sesiones: no duplicar |
| Candidato ens4 + cabeza (`ens4_head_candidate_2026-11-30.md`; assets job 2251428, inferencia local 2251432, Δ pareada 2251437, verify 2251445) | kernel ens4 v1 (commit `f59ef32`, ya corrido en Kaggle) + `head/` = `head_v1_iceonly_ens4` (umbral 1.2947). Contra el gemelo honesto de producción + ICEBERG + cabeza (el 0.366): s3–4 v3.2 **+0.0064 [+0.0014, +0.0112]**, todas +0.0052 [+0.0022, +0.0082]; c1 v2h +0.011, c2 popular +0.018 [+0.001, +0.035], c2′ −0.006 [−0.026, +0.014]. Local: ranker idéntico byte a byte al kernel ens4, `submission valid` ×3, 20 cambios de líder, 0 WARNING. **Visible en contra:** 0.0775 frente a 0.1126 del 0.366 (−0.035 [−0.044, −0.026]) | traspasado a envíos; assets `v2026-11-30-gpu-fase3g-ice-ens4-head` (dataset nuevo `casmi26-gpu-assets-ens4-head`), kernel `kaggle/inference_gpu_ens4_head`; **no se envía sin el OK del usuario** |
| Resultado: tier virtual v2 + ICEBERG como juez (`virtual_tier_iceberg_2026-12-01.md`; prep 2251454, ICEBERG 2251458/2251460 en CPU, medición 2251493 N = 30 y 2251495 N = 50) | lista del 0.366 reconstruida 8,450/8,450. ICEBERG puntúa solo 1/3 de las verdades c3 alcanzables (0.14 → 0.047; las c3 son sobre todo de modo negativo); techo puntuado en el puesto 2 +0.0026. Lo que añade ICEBERG, pareado: s0–2 −0.0000 [−0.0005, +0.0005], s3–4 +0.0002 [−0.0004, +0.0008]. Modelo de cabeza lista ∪ tier **sin ICEBERG**: todas +0.0017 [+0.0010, +0.0024], c1 y c2 popular 0, bajo el umbral de ruido de reentreno | **cerrada: no candidato**; nada construido para el kernel |
| Dimensionar un juez de modo negativo (`negative_mode_judge_sizing_2026-12-01.md`; `scripts/neg_judge_sizing.py`, job 2251501) | cabeza del 0.366: con ICEBERG +0.0063 [+0.0039, +0.0088] (76 % de la ganancia); sin ICEBERG +0.0013 [+0.0005, +0.0021], pero **solo negativos −0.0000 [−0.0019, +0.0019]**. Blanco (sin ICEBERG y con negativos): 22.3 % del peso en el arnés, **6.75 % en el visible** (27/400; `with_ice` 371 como el kernel). Juez negativo tan bueno como ICEBERG: arnés +0.0014 [+0.0007, +0.0021] (+0.0024 con fusión); tablero con la composición del visible +0.0004 a +0.0025 con ×1–3.5. Datos negativos en disco: train 639k espectros / 112k identidades; MassBank, MoNA y GNPS añaden 746 identidades; ms-pred admite [M−H]⁻ (~40 h de CPU de afinado) | **no vale la pena**: bajo el ruido; no se entrena nada |
| Ensamble de 8 encoders (sesión c3b899a5, 12-01 UTC) | única palanca con transferencia demostrada al tablero junto con la cabeza (ens4 +0.009). Jobs 2251504–2251507: miembros `enc-augreg-v31-s5..s8`, misma receta que s1–s4 (d512L6, 50 épocas, augment, `encoder_excl_v31.json`), ~4.5 h cada uno en 1 MI210 | **CERRADO, no es candidato** (`reports/lessons/ens8_encoder_2026-12-01.md`): ens8 − ens4 fuera de fold, v3.2 ≈ −0.001; ninguna clase gana con IC > 0 y v2h:c1 −0.010 [−0.020, −0.002]. Más semillas de la misma receta no aportan; producción sigue con ens4 + cabeza. Detalle: miembros entrenados (val_cos 0.661, 0.662, 0.662, 0.661 en `~/casmi26/runs/225150{4..7}/encoder/best`); **midiendo:** predicciones con los 8 (job 2251524), exports v2h 2251525 y v3.1 2251526, ranker fuera de fold pareado contra ens4 (job 2251527, salida `reports/lessons/enc_swap_ens8_vs_ens4_2026-12-01.json`). Plan original: re-export v2h y v3.1 con los 8, ranker fuera de fold, pareado contra ens4 (+ cabeza). Solo es candidato con IC > 0 en s3–4 y tiempo de kernel dentro del presupuesto. Otras sesiones: no duplicar |
| Dimensionar el modelo base, sin entrenar (`base_model_sizing_2026-12-01.md`; `scripts/base_model_sizing.py`, jobs 2251612 tests, 2251613 medición sobre `runs/2251291/oof_D.parquet`) | ens4 v3.2 0.355: verdad primera 52.7 %, en 2–25 22.5 % (aporta solo 0.039), > 25 6.3 %, ausente del export 18.5 % (c3 70 %). Techos v3.2: **ranker perfecto con los candidatos actuales +0.134** (c2 popular/c2′/c2″ +0.10); candidatos perfectos con el ranker actual +0.047 (c3 +0.025), +0.111 si salen primeros. En el tramo 2–25 la verdad tiene `enc_cos` > la del líder solo el 37 %; encoder solo 0.118 frente a 0.355 | el techo está en un juez de isómeros con señal nueva para c2; candidatos de c3 solo junto a ese juez; recall de c2 y más encoders de la misma receta, no |
| Juez de isómeros J512 como feature de la cabeza sobre ens4 (`judge_in_head_2026-12-01.md`; jobs 2251617 procedencia, 2251635/2251636 juez, 2251641 medición) | J512 fuera de muestra (0 % de verdades del arnés en sus listas). `ice_judge` − cabeza actual a `reorder` 2 %: s0–2 +0.0017 [+0.0002, +0.0031], **s3–4 −0.0002 [−0.0017, +0.0012]**, todas +0.0009; sin ICEBERG +0.0021 (s3–4 +0.0009, IC cruza 0), con ICEBERG −0.0015; c1 y c2 popular ≈ 0, c3 v3.1 −0.003 (IC < 0) | **cerrada, no candidato**; código inactivo tras `--judge` |
| Curva de aprendizaje de la cabeza sobre ens4 (`head_learning_curve_2026-12-01.md`; job 2251647, `--train-frac`) | f = 1.0 reproduce la cabeza actual exacta. Δ frente a la lista sin cabeza (todas): f 0.25 +0.0014, 0.5 +0.0020, 0.75 +0.0027, 1.0 +0.0028. Pareado: **f 0.5 − 1.0 −0.0007 [−0.0013, −0.0002]**, f 0.75 − 1.0 −0.0001 [−0.0005, +0.0004] | **cerrada** (pérdida < 0.001, curva plana arriba): más datos para la cabeza no es palanca |
| Juez J512 afinado con negativos duros (`judge_hard_negatives_2026-12-01.md`; listas 2251665/2251739, afinado CPU 2251752, cortes 2251794 y 2251807) | 39,757 listas (12 Tanimoto + 8 minadas por J512 + 4 al azar; 0 % de verdades del arnés). 1 época (las MI210 se colgaron en HIP; hpc-01/02 quedaron *drained*): val 0.7752 = J512 0.7750, CE plano. **Corte A** pares verdad-líder c2p+c2 s0–2: JHN 0.513 [0.466, 0.564] (J512 0.508, ICEBERG 0.683) < 0.55. **Corte B** `ice_judge` − `ice_only` s0–2 +0.0019 [+0.0006, +0.0033] < +0.002 | **cerrada** (fallan A y B; s3–4 no se leyó) |
| MIST 4M-aug (Zenodo 23303289) en los mismos pares del corte A (`mist_pairs_2026-12-02.md`; descarga 2251813, medición 2252303, CPU) | paridad con el featurizador de MIST 845/845; controles `perm`/`swap` cambian la huella y bajan el acierto a ~0.33 (no 0.50: el líder es más «típico»). MISTA coseno: cubiertos por ICEBERG **0.583** [0.492, 0.675] (< 0.60; ICEBERG 0.683), no cubiertos **0.438** [0.376, 0.504] (< 0.55); noaug 0.335; 41 pares solo negativos sin cobertura; 1.55 ms por espectro en CPU | **cerrada** (falla el corte; s3–4 no se leyó) |
| FIORA OS v1.0.0 (MSnLib v7, MIT; commit e19ef82) en los mismos pares del corte A (`fiora_pairs_2026-12-02.md`; descarga 2251814, predicción 2251825, medición 2252304, diagnóstico 2252306, CPU) | cubre 143/388 pares (solo [M+H]+/[M-H]- con CE). Entropía: cubiertos por ICEBERG **0.652** [0.554, 0.732] (n 112; ICEBERG 0.683), no cubiertos **0.677** [0.516, 0.839] (n 31, 29 negativos) → **pasa el corte pre-registrado**. Control por intercambio 0.484. Suma z ICEBERG + FIORA 0.661 < ICEBERG solo 0.688; phi 0.07. Diagnóstico posterior: con la verdad fuera de `pluskal_ms2` (≈ MSnLib, sus datos de entrenamiento) baja a 0.632 / **0.533** (n 15). 0.12 s por estructura en CPU (~1,100 s en Kaggle, > 700 s) | pasa en lo formal, pero su aporte cae en el modo negativo, ya dimensionado bajo el ruido; **propuesta: cerrar**; no se integra nada, decide el usuario |
| FIORA OS como feature de la cabeza sobre ens4, corte B (`fiora_head_2026-12-02.md`; tests 2252309 rojo / 2252310 verde, puntuación 2252313, medición ciega s0–2 2252315, CPU) | 5,808/8,450 moléculas con FIORA (69 %). `ice_fio` (ice_only + score, d, rango, cobertura) − `ice_only`, `reorder` 2 %, s0–2: v3.2 **+0.0003 [−0.0008, +0.0013]**; c1 +0.0006 / +0.0001, c2 popular −0.0004 [−0.0047, +0.0038]. Sin ICEBERG +0.0015, con ICEBERG −0.0015 (como J512); verdad en `pluskal_ms2` −0.0016, fuera +0.0008: la ganancia no viene de la fuga. CPU: 1.48 s por molécula cubierta → ~145 s (400 del visible) / ~1,300 s (~3,600) en 4 CPU | **no pasa la regla** (≥ +0.002 con IC > 0); s3–4 sellado sin mirar (`runs/2252315/head_rr.parquet`); **cerrada**, no se integra nada |
| **Diagnóstico «con hit de librería»** sobre ens4 + cabeza: kernel `casmi26-gpu-infer-libhit` (`kaggle/inference_gpu_ens4_head_libhit`; `answer_if: lib_hit`, complemento exacto del débil; `libhit_diagnostic_2026-12-02.md`; tests 2252317 rojo / 2252322 verde, local 2252321, check 2252433) | Local: `submission valid` ×3, 0 fallback, las tres salidas idénticas byte a byte a la producción 2251432 (en el visible las 400 tienen hit: 400 respondidas, 0 de relleno); 1,908 s frente a 1,899 s. Lectura pre-registrada: S ≈ lo que aportan los hits; 0.375 − S − 0.08 ≈ sin hit con negativo; se compara con el 0.373 público fuera del grupo débil | verificado en local; **pendiente de envío** (1 diagnóstico, sesión de envíos; borrador en `lb_log.md`) |
| Lado con hit de librería sobre el orden fuera de fold de ens4 (`lib_features_2026-12-02.md`; tests 2252319 rojo / 2252324 verde; exp. 1 job 2252327, exp. 2 job 2252328, CPU) | **Exp. 1, puerta «sin solo-PubChem si mejor `lib_cos` ≥ τ»** (`in_coconut` 0, `is_generated` 0, `lib_cos` 0 al final), s0–2: τ 0.90 v3.2 **−0.0021 [−0.0032, −0.0009]**, τ 0.95 −0.0013 [−0.0023, −0.0005]; c1 y c2 popular ≈ +0.001, pero c2″ −0.050 / −0.031 y c2b −0.17 / −0.11 (la verdad con espectros ocultos queda solo-PubChem). **Exp. 2, 7 features de librería** (entropía máx/media/2.ª, coseno 256 picos, coseno modificado, mismo aducto, nº de espectros; parquet lateral `runs/2252328/lib_side.parquet`, `ltr_union_cv --side`), P1 500 rondas bolsa 3, s0–2: v3.2 **+0.0050 [+0.0018, +0.0080]** (semilla 0) y +0.0050 [+0.0020, +0.0080] (semilla 1); c2 popular +0.028 / +0.024, pero **v2h:c1 −0.0155 [−0.0305, −0.0030]** y los cuatro c1 negativos; estrato con hit (≥ 0.80) +0.0016 / +0.0005 (IC cruza 0), fuera +0.0034 / +0.0045: la ganancia no está en el lado con hit (probable «evidencia negativa»; sin medir) | **las dos no pasan la regla** (exp. 1 Δ < 0; exp. 2 daña c1); s3–4 sin leer; **cerradas**, nada integrado |
| Exp. 2 por compuerta: orden ens4 si mejor `lib_cos` ≥ 0.80, ranker con features nuevas si < 0.80; sin reentrenar (`lib_features_2026-12-02.md` §seguimiento; `lib_hit_exp.py gatepair`, test rojo 2252517, job 2252519, `lib_feats_gated_s02_2252519.json`) | s0–2: v3.2 **+0.0034 [+0.0008, +0.0058]** (par semilla 0) y +0.0045 [+0.0022, +0.0066] (semilla 1); c2 popular +0.022 / +0.020; pero en el par 0 **v2h:c1 −0.0084 [−0.0187, −0.0008]** y **v31:c1 −0.0079 [−0.0178, −0.0008]**. El daño a c1 no estaba del lado con hit: por molécula es 3–8× mayor sin hit (c1 sin hit −0.061 / −0.049 en 101 / 118 moléculas; con hit −0.008 / −0.003) | **no pasa la regla fijada**; s3–4 sin leer; **cerrada** |
| Exp. 2, última variante: evidencia negativa separada (`lib_features_2026-12-02.md` §última variante; `lib_features2_2026-12-03.json`; test rojo 2252594, s0–2 job 2252711, s3–4 job 2252840) | **Permutación** (s0–2, informativa): el conteo de espectros es la evidencia negativa (c2 popular −0.0083 [−0.0151, −0.0015] al permutarlo; v3.2 −0.0024); la entropía y el coseno modificado sostienen c1 (v31:c1 −0.014 / −0.010 al permutarlos). **Variante fijada: 6 features sin `lib_nspec`** (las faltantes ya eran 0, no NaN). Sin compuerta, s0–2: v3.2 **+0.0048 [+0.0018, +0.0077]** / **+0.0031 [+0.0004, +0.0056]**; **s3–4: +0.0051 [+0.0016, +0.0085] / +0.0048 [+0.0017, +0.0079]**; c2 popular +0.016 / +0.022 (IC > 0); c1 sin IC < 0 pero las ocho lecturas negativas (−0.003 a −0.007); con hit / sin hit en s3–4: +0.0024 / +0.0027 y +0.0010 / +0.0039. Con compuerta 0.80: no pasa (par 0 v31:c1 IC < 0; par 1 +0.0027), s3–4 sellado | **candidata** (sin compuerta). No integrada. Kernel: ≈ 0.03 s de CPU por molécula + releer picos crudos de `train.parquet` (~40 s); sin assets nuevos si se relee el `train.parquet` de la competencia; reentrenar el ranker final con todo y recalibrar la cabeza; ni transferencia al tablero ni tiempo en Kaggle verificados |

### Estado de la vía propia al 2026-12-02 (sesión c3b899a5): sin apuestas abiertas

- **Producción:** ens4 + ICEBERG + cabeza, tablero **0.375** (59192183). Cuenta: 0.511 (vía rápida). Líder: 0.569.
- **Cerradas desde el 0.375, todas con lección en `reports/lessons/`:** tasa de la cabeza (5 % no confirma), red test-test (neutra en tablero), tier virtual + ICEBERG, juez de modo negativo (dimensionado), ensamble de 8 encoders, juez J512 como feature de cabeza, curva de aprendizaje de la cabeza (no le faltan datos), juez afinado con negativos duros (falla los dos cortes).
- **Techo medido** (`base_model_sizing_2026-12-01.md`): con un ranker perfecto sobre los candidatos actuales el arnés v3.2 llegaría a 0.489; el encoder y el juez aciertan ~51 % de los pares verdad-contra-líder, ICEBERG 68 % donde cubre. No hay señal nueva disponible sin un recurso externo o un modelo distinto.
- **Búsqueda de enfoques no probados** (subagente de solo lectura, 12-01): ninguno con valor esperado por encima del ruido de reentreno (~0.003); los dos que propuso ya están medidos y cerrados (filas de arriba).
- **Pendiente del usuario:** rumbo (congelar en 0.375 y dedicar el tiempo a la entrega, o abrir un modelo nuevo de varios días), cuota de archivos al 98.7 %, y avisar a ACARUS de `amdgpu-hpc-01` y `-02` (en `drained`, «Kill task failed», tras los jobs 2251742 y 2251745 colgados al iniciar la GPU).
- **Aviso para otras sesiones:** no lanzar jobs de GPU hasta que los administradores revisen los nodos; cualquier job con torch en MI210 debe llevar un timeout de arranque (`c949dc3`).
