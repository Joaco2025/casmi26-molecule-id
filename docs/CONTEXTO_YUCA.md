# Contexto para continuar en yuca

Escrito el 2026-11-20 al cerrar la sesión del laptop; actualizado el 2026-11-21 al cerrar la Fase 2 (sección 9) y el 2026-11-23 con el estado de la Fase 3 (sección 10) y el 2026-11-24 con la auditoría (sección 12, **la más reciente: empieza por ahí**). Es la memoria de trabajo del proyecto: léelo completo antes de actuar.

## 1. Quién, dónde, qué

- **Usuario:** en yuca trabaja como **`jcastro`**. La skill `yuca-hpc-ops` se escribió para `owen`: donde diga "Owen", entiende "el usuario de esta sesión (jcastro)". El hook del guardarraíl toma el usuario del login real.
- **Proyecto:** `~/casmi26/` = `/lustre/home/jcastro/casmi26/` (`CASMI_ROOT`). El repo está en `code/`, el entorno offline en `bundle/` y los datos en `data/` (`code/data` es un enlace a `../data`).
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

**En una línea:** el mejor público es **0.321** (Fase 3e, selG sin prefijo de librería, 58834990, 2026-11-24): +0.001 sobre selG (0.320, 58792113), cuando se esperaba +0.015 a +0.03. El diagnóstico COCONUT primero (58804671) dio 0.310: −0.010, entre las dos hipótesis. Antes: 0.301 (Fase 3b, G-frag-top100 con pop, 58780886). Antes: **0.293** (Fase 2b, M2). La submission de la Fase 3a (G-nopop) bajó a **0.275** cuando el arnés esperaba +0.022. La mejora de fragmentación (+0.041 local) está integrada en inferencia con paridad 0/845; su variante con pop es la que dio 0.301.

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
- **Salto grande pendiente de tu OK:** atlas ICEBERG de PubChem (espectros predichos para 91 M de estructuras con un modelo entrenado en NIST'23; permitido por el host en el hilo 745134 como librería, pertenencia y teacher). Recurso externo nuevo: no se ha tocado.

#### Zip listo para la sesión de envíos

| zip | modelo | qué es | estado | qué se espera |
|---|---|---|---|---|
| `runs/2248384/casmi26_submission_v2026-11-24-fase3e-noprefix.zip` (assets `kaggle/assets/v2026-11-24-fase3e-noprefix`) | `data/artifacts/ltr_gen_sel_v1_pop_top100_pfxnone` | **Candidato.** Único cambio frente a la de 0.320 (58792113): `prior.json` `{"prefix": "none"}`; la lista final ya no antepone los hits de librería, el ranker ordena todo | verificado: 458 tests en verde (2248386); `infer.py --local` con `prior: {'prefix': 'none'}`, `submission valid`, 0 WARNING, 587 s para las 400 visibles en 4 CPU (2248385); arnés por la función real s0–2 (2248371) y reservadas s3–4 (2248377). **Sin enviar** | ≈ **0.34** (pesos v3.2, todo fuera de fold: +0.018; ruido sd ≈ 0.02, rango 0.32–0.36). Cumple la regla de envío: IC > 0 en c1, c2′, c2″ y c3; c2 popular sube. Alternativa conservadora ya construida: `..._pfxagree` |

Exportaciones con todas las features para experimentos offline de minutos (`scripts/ltr_offline_cv.py`, `scripts/ltr_transfer.py`, `scripts/lib_negative_evidence.py`, `scripts/np2_channels.py`): `runs/2248346/topn` (producción, v3.1 s0–4), `runs/2248347/topn` (base justa con ensemble augreg, v3.1 s0–4), `runs/2248348/topn` y `runs/2248344/topn` (panel np2).
