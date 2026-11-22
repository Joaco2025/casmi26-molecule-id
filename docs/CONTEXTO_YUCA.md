# Contexto para continuar en yuca

Escrito el 2026-11-20 al cerrar la sesión del laptop; actualizado el 2026-11-21 al cerrar la Fase 2 (sección 9). Es la memoria de trabajo del proyecto: léelo completo antes de actuar.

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
| 3 Juez de isómeros con forward model + red test-test | **siguiente** |
| 4 Clase 3: FRIGID + análogos con más padres | pendiente |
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

### Siguientes pasos

1. **Fase 3** (juez de isómeros + red test-test): escribir el plan con `superpowers:writing-plans`.
2. **Submission de la Fase 2: HECHA** (58734378, 0.293, ver `reports/lb_log.md`). Flujo desde yuca: `jobs/kaggle_cli.slurm datasets version ...` → `jobs/kaggle_kernel_run.slurm <kernel dir>` (push + espera + log) → `sbatch --export=ALL,KAGGLE_SUBMIT_OK=1 jobs/kaggle_cli.slurm competitions submit ... -v <N>` → `jobs/kaggle_wait_submission.slurm <ref>`. Texto anterior: se sube y se envía desde yuca con `jobs/kaggle_cli.slurm` (o desde el laptop) cuando el usuario haya puesto su token. Requiere su **confirmación explícita** (consume 1 de 5 diarias). Cuando haya LB, anotarlo en `reports/lb_log.md` y comparar con la proyección ~0.263.
3. Preguntas abiertas al usuario (ledger, Task 12): (a) umbral honesto 0.85 apenas esconde nada, considerar 0.6-0.7; (b) ~40 % de la ganancia de c2 viene del atajo `in_coconut` del arnés (c2b no); (c) el encoder llegó a su mejor época en 18/20: entrenar más es un experimento barato; (d) falta la sanidad in-sample del camino de Kaggle (no hay scorer de submissions).
4. Pendiente de aprobación: añadir los hechos de GPU (driver 6.12.12, ROCm 6.4.3/7.2.2, `gpu:MI210:2` por nodo, torch 2.8.0+rocm6.4 desde pydeps, encoder 20 épocas = 39 min) a `.claude/skills/yuca-hpc-ops/references/entorno-yuca.md`.
