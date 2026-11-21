# Fase 2 — Arnés honesto, ranker aprendido (LambdaRank) y encoder espectro→fingerprint · Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Subir la Clase 2 local de 0.458 a ≥ 0.558 (IC > 0, c1 sin caer > 0.005), también en un arnés donde los vecinos espectrales no comparten serie química con la verdad. Para eso, reordenar el top-K del ranker de regla con LightGBM LambdaRank y añadir como feature la similitud con un fingerprint Morgan predicho por un transformer sobre picos.

**Architecture:** Cuatro bloques en orden:

1. **Arnés honesto (Task 1):** variante `holdout_v2h_s*` que, para las Clases 2, 2b y 3, oculta de la librería las estructuras con Tanimoto ≥ 0.85 a la verdad. El bootstrap pasa a ser por clúster (identidad de la verdad).
2. **Ranker aprendido (Tasks 2–6):**
   - `casmi/ranker.py` gana `candidate_frame`, que devuelve todos los candidatos con sus features y el score de regla; `rank_molecule` queda como orden de ese frame.
   - `casmi/ltr.py` entrena, predice y reordena con LightGBM.
   - Un script construye el dataset de entrenamiento (top-K por molécula, ambas variantes).
   - Otro entrena con GroupKFold por identidad de la verdad y evalúa out-of-fold contra la regla.
3. **Encoder (Tasks 7–10):**
   - `casmi/encoder_data.py`: tokenización sin torch.
   - `casmi/encoder.py`: modelo en torch.
   - Entrenamiento en 1 MI210, predicción por molécula y features `enc_*` para el ranker.
4. **Kaggle (Task 11):** `infer.py` corre el encoder en un subproceso, después el LTR por worker, y cae en cascada a LTR sin encoder y luego a la regla.

**Tech Stack:** Python 3.12 (`.venv` offline desde `bundle/`), numpy, pandas, pyarrow, numba, rdkit==2026.3.3, pytest. **Dependencias nuevas:** `lightgbm==4.6.0` y `scipy` (Task 0) y `torch` con build ROCm 6.4 para cp312 (Task 7). Las tres llegan como wheels desde el laptop.

**Spec:** `docs/superpowers/specs/2026-11-19-ruta3-hibrida-design.md` (fila "2 Encoder + ranker" de la tabla de fases). Estado y números de partida en `reports/fase1_ledger.md` (secciones "Fase 1.5" y "Fase 1.5 con POOL=full") y `reports/lb_log.md`. **Desviación acordada con el usuario (prompt del 2026-11-21):** el encoder tiene una sola cabeza (fingerprint Morgan, BCE). InfoNCE contra un encoder de estructura queda fuera de esta fase.

## Global Constraints

**Vigentes de fases anteriores**

- Todas las de `docs/superpowers/plans/2026-11-19-fase1-fundaciones.md` y `2026-11-20-fase1-5-arnes-analogos.md`:
  - RDKit `2026.3.3`;
  - identidad de la métrica (`casmi.metric.identity`);
  - Morgan radio 2, 2048 bits (`casmi.fingerprints`);
  - corrección enveda-180;
  - NIST prohibido;
  - reproducibilidad por script, con fuentes en `data/external/SOURCES.md`.
- **Nunca** `in_train` (ni "el candidato viene de train") como feature, peso o columna del dataset del LTR. Lo guardan `test_ranking_ignores_in_train_flag` y los tests nuevos de las Tasks 2 y 4.

**Operación en yuca**

- Nada de Python ni pytest en el login.
- Cada paso "Run" es `TESTS='<selector>' sbatch jobs/casmi_tests.slurm` y se lee `logs/casmi-tests_<jobid>.out`.
- Antes de cada envío: `python3 .claude/hooks/check_slurm.py jobs/<job>.slurm` y `sbatch --test-only`. `squeue`/`sacct` como mucho cada 60 s.
- Las salidas van a `runs/$SLURM_JOB_ID/`. Los artefactos elegidos se copian a `data/artifacts/<nombre>/` (directorio nuevo; nunca se sobrescribe uno existente).

**Arnés y referencia**

- Variante honesta: umbral `HONEST_TANIMOTO = 0.85`, sobre los fingerprints de `data/artifacts/analogs_val/fps.npy` + `fps_ik.parquet`. Se aplica a las clases 2, 4 (2b) y 3; la Clase 1 no cambia.
- Referencia (ranker de regla, `RankWeights.parse('pop=1,coconut=0,lib=2,analog=100')`, tau 0.8, `--analogs analogs_val`): media de 5 holdouts v2 del job 2247012, c1 0.914 / c2 0.458 / c2b 0.485 / c3 0 / `mrr_lb_est` 0.365. La referencia honesta se mide en la Task 1.
- Bootstrap: pareado, **por clúster** (clúster = `identity(truth_smiles)`, porque las 5 semillas comparten moléculas), 2,000 remuestreos, IC percentil 95 %, por clase.

**Ranker aprendido**

- LTR: generación de candidatos con el ranker de regla de arriba.
- `K_MAX = 1000` filas por molécula en el dataset; `K` de entrenamiento e inferencia elegido en la Task 3.
- Prefijo `first` (aciertos de librería con `lib_cos ≥ tau`) intacto delante del orden aprendido.
- Etiqueta = `identity(candidato) == identity(verdad)`.
- LightGBM:
  - `objective='lambdarank'`, `metric='ndcg'`, `eval_at=[1, 5, 25]`, `lambdarank_truncation_level=30`;
  - `num_leaves=31`, `min_data_in_leaf=50`, `learning_rate=0.05`;
  - `feature_fraction=0.8`, `bagging_fraction=0.8`, `bagging_freq=1`, `lambda_l2=1.0`;
  - `deterministic=True`, `seed=0`;
  - hasta 2,000 rondas con early stopping de 100 sobre un 10 % de grupos internos del fold de entrenamiento.
- Folds: 5, `group_kfold` por `identity(truth)` sobre todas las semillas y ambas variantes a la vez. Las moléculas sin positivo (c3, o verdad fuera del top-K) no entran al entrenamiento, pero sí a la evaluación (rr = 0).
- Variante de entrenamiento del LTR: **honesta** (`v2h`). La evaluación out-of-fold se reporta en ambas variantes.

**Encoder**

- Entrada: hasta 64 picos de `clean_peaks` (m/z, intensidad sqrt-normalizada, pérdida neutra `prec − mz`), más un token de precursor (m/z, aducto, modo).
- Arquitectura:
  - transformer pre-norm, `d_model=256`, 4 capas, 8 cabezas, `d_ff=1024`, dropout 0.1;
  - codificación Fourier de 32 frecuencias log-espaciadas, longitudes de onda de 0.01 a 1,000 Da;
  - salida: token de precursor → MLP → 2,048 logits;
  - pérdida BCE.
- Entrenamiento:
  - AdamW, lr 3e-4, wd 0.01, warmup de 2,000 pasos y coseno; batch 512; 20 épocas; bf16 autocast;
  - como mucho 16 espectros por `(ik, mode)` y época, re-muestreados en cada época;
  - validación interna: identidades con `int(sha1(ik), 16) % 20 == 0`.
- Exclusión de entrenamiento: identidades de todas las verdades de los 5 holdouts, más las estructuras de librería con Tanimoto ≥ 0.85 a cualquier verdad de las clases 2, 2b y 3.
- **El mismo encoder (`enc_val`) se usa en validación y en Kaggle:** no se re-entrena, para que la distribución de `enc_*` sea la misma con la que aprendió el LTR.

**Kaggle y criterio**

- Inferencia en Kaggle: ≤ 9 h, sin internet, 4 núcleos, ~30 GB de RAM. Hoy: 389 s el test visible, ~5.5 GB por worker. Presupuesto de esta fase: ≤ 2 h y ≤ 28 GB en la simulación de la Task 11.
- **Criterio de salida:**
  - c2 OOF ≥ referencia + 0.10 con IC por clúster `lo > 0`, y c1 OOF ≥ referencia − 0.005;
  - las dos cosas en la variante estándar (referencia 0.458 / 0.914) **y** en la honesta (referencia de la Task 1).

## Review Focus

1. **Moléculas sin positivo en el top-K** (c3, verdad fuera del pool o más allá de K): se excluyen del entrenamiento, pero cuentan con rr = 0 en el denominador del MRR out-of-fold. Si desaparecieran del denominador, el MRR se inflaría. Test en la Task 5 (`test_oof_mrr_counts_molecules_without_positive`).
2. **Misma verdad en varias semillas, clases o variantes:** siempre en el mismo fold. Si no, hay fuga entre entrenamiento y evaluación. Test en la Task 4 (`test_group_kfold_never_splits_a_group`, con filas std y honestas de la misma identidad).
3. **Falta o falla un asset en Kaggle** (lightgbm no importa, falta `ltr/`, torch falla, `features.json` no cuadra con el modelo): cascada LTR+enc → LTR sin enc → regla, con un aviso en el log. Nunca fila vacía. Tests en las Tasks 6 y 11.
4. **Consulta sin vecinos espectrales, sin acierto de librería o con todos los espectros vacíos:** las features quedan definidas (0 o NaN, que LightGBM acepta) y el LTR ordena sin excepción. Test en la Task 2 (`test_candidate_frame_without_neighbours_or_hits`).
5. **Deriva de columnas entre entrenamiento e inferencia:** el orden de las columnas lo fija `features.json` del modelo. Si falta una columna, se lanza `ValueError` y aplica la cascada, en lugar de predecir con columnas desplazadas. Test en la Task 4 (`test_predict_rejects_missing_feature`).

## Decisiones abiertas (las confirma el usuario al revisar el plan)

- **D1 — Dónde entrenar el encoder.** Hechos verificados (job 2247033):
  - partición `gpu` con nodos `amdgpu-hpc-[01-06]` (2× MI210 `gfx90a` de 64 GB cada uno) y MaxTime de 7 días;
  - driver amdgpu 6.12.12, glibc 2.34, ROCm 6.4.3 y 7.2.2 instalados;
  - no hay módulo de PyTorch.

  El plan asume **MI210**: los datos ya están en Lustre, no consume la cuota de ~30 h/semana de Kaggle (que se reserva para la inferencia) y las predicciones para los holdouts quedan en yuca sin pasar por el laptop. El coste es traer una vez los wheels de torch ROCm (~4–5 GB). La alternativa Kaggle GPU se describe en la Task 9.
- **D2 — Wheels desde el laptop:** `lightgbm`+`scipy` para la Task 0 y `torch` ROCm para la Task 7. Las Tasks 0 y 7 dejan listo el cambio en `deploy/yuca/`; el usuario corre `stage_bundle.sh` en el laptop y copia `bundle/wheelhouse/` a yuca.

---

## File Structure

```
deploy/yuca/requirements-fase2.txt   # NUEVO: lightgbm, scipy (Task 0); torch ROCm (Task 7)
deploy/yuca/stage_bundle.sh          # + descarga requirements-fase2.txt (índice ROCm de PyTorch para torch)
jobs/casmi_setup.slurm               # + instala requirements-fase2.txt si sus wheels están en el bundle
casmi/validation.py                  # + honest_variant, paired_bootstrap(clusters=...)
scripts/make_honest_holdouts.py      # NUEVO: holdout_v2_s* → holdout_v2h_s*
scripts/run_validation.py            # + bootstrap por clúster
casmi/ranker.py                      # + candidate_frame, assemble; rank_molecule = orden del frame (+ ltr=)
casmi/ltr.py                         # NUEVO: FEATURES, group_kfold, train/predict, LTRModel, encoder_features
scripts/build_ltr_dataset.py         # NUEVO: top-K_MAX por molécula, etiquetas, recall@K
scripts/train_ltr.py                 # NUEVO: GroupKFold, OOF por clase vs regla, ablaciones, modelo final
casmi/encoder_data.py                # NUEVO (sin torch): token_arrays, dataset desde la librería, exclusiones
casmi/encoder.py                     # NUEVO (torch): SpectrumEncoder, fit, predict_probs
scripts/encoder_exclusions.py        # NUEVO
scripts/train_encoder.py             # NUEVO
scripts/predict_encoder.py           # NUEVO: probabilidades medias por molécula → parquet
kaggle/inference/infer.py            # + --ranker {rule,ltr}, encoder en subproceso, cascada de fallback
scripts/stage_kaggle_assets.sh       # + ltr/, encoder/, wheels/lightgbm
jobs/casmi_fase2_honest.slurm, casmi_ltr_dataset.slurm, casmi_train_ltr.slurm,
jobs/casmi_train_encoder.slurm (gpu), casmi_infer_timing.slurm   # NUEVOS
tests/test_validation.py, test_ranker.py, test_infer.py          # ampliados
tests/test_ltr.py, test_encoder_data.py, test_encoder.py, test_build_ltr_dataset.py   # NUEVOS
reports/fase2_ledger.md              # NUEVO (Task 1), se amplía en cada task
```

---

### Task 0: lightgbm y scipy en el entorno offline

**Files:**
- Create: `deploy/yuca/requirements-fase2.txt`
- Modify: `deploy/yuca/stage_bundle.sh`, `jobs/casmi_setup.slurm`
- Test: `tests/test_ltr.py` (sólo el smoke test de import)

**Interfaces:**
- Produces: `.venv` con `import lightgbm` (4.6.0) y `scipy`. `casmi_setup.slurm` instala `requirements-fase2.txt` desde `bundle/wheelhouse` con `--no-index` y, si falta un wheel, avisa y sigue (la Fase 1 no se rompe).

- [ ] **Step 1:** Escribir el test `test_lightgbm_available`: `lgb = pytest.importorskip('lightgbm')` no basta, porque ocultaría la falta. Usar `import lightgbm as lgb; assert lgb.__version__ == '4.6.0'`.
- [ ] **Step 2:** Run `TESTS='tests/test_ltr.py::test_lightgbm_available'`. Expected: FAIL `ModuleNotFoundError: lightgbm`.
- [ ] **Step 3:** Escribir `requirements-fase2.txt`:
  - `lightgbm==4.6.0` (wheel `py3-none-manylinux`, sirve también en el py3.13 de Kaggle);
  - `scipy==<la más nueva con wheel cp312 manylinux compatible con numpy==2.5.5>`, versión exacta fijada al descargar.

  En `stage_bundle.sh`, segunda llamada `pip download -r deploy/yuca/requirements-fase2.txt` con las mismas plataformas. En `casmi_setup.slurm`, `uv pip install --no-index --find-links bundle/wheelhouse -r requirements-fase2.txt` con aviso si falla.
- [ ] **Step 4 (usuario, laptop):** `deploy/yuca/stage_bundle.sh` y copiar `bundle/wheelhouse/` (y `wheelhouse.sha256`) a `~/casmi26/bundle/`. Luego `sbatch jobs/casmi_setup.slurm`.
- [ ] **Step 5:** Run la suite completa. Expected: todos los tests anteriores + `test_lightgbm_available` PASS.
- [ ] **Step 6: Commit** `deploy: lightgbm and scipy wheels for phase 2 (offline bundle)`.

---

### Task 1: Arnés honesto para las Clases 2/2b/3 y bootstrap por clúster

**Files:**
- Modify: `casmi/validation.py`, `scripts/run_validation.py`
- Create: `scripts/make_honest_holdouts.py`, `jobs/casmi_fase2_honest.slurm`, `reports/fase2_ledger.md`
- Test: `tests/test_validation.py`, `tests/test_run_validation.py`

**Interfaces:**
- Produces:
  - `honest_variant(h: Holdout, fp_iks: np.ndarray, fps: np.ndarray, threshold: float = 0.85, lib_meta: pd.DataFrame = None) -> Holdout`: copia nueva. Para cada molécula de clase 2, 3 o 4, añade a `exclude_lib_ik[mid]` las identidades con `tanimoto_one_to_many(fp_verdad, fps) >= threshold`, y a `exclude_rows[mid]` todas sus filas de librería (`lib_meta` con columnas `row`, `ik`). La clase 1 y `exclude_ik14`/`exclude_ident` no cambian. Es idempotente.
  - `paired_bootstrap(rr_a, rr_b, n=2000, seed=0, clusters: dict = None) -> dict`: con `clusters` (clave → id), remuestrea clústeres y promedia sobre las moléculas de los clústeres elegidos. Sin `clusters`, el comportamiento es idéntico al actual.
  - `paired_bootstrap_by_class(..., clusters=None)`: pasa `clusters`.
  - `run_validation.py`: clúster de la clave `"<i>:<mid>"` = `identity(truth_smiles)`. Reporta `bootstrap_vs_first_by_class` (por clúster) y `bootstrap_vs_first_by_class_iid` (el actual).
  - `scripts/make_honest_holdouts.py --src data/artifacts/holdout_v2_s{0..4} --threshold 0.85` escribe `data/artifacts/holdout_v2h_s{i}` y un resumen JSON (mediana de estructuras y filas excluidas por clase).

- [ ] **Step 1:** Tests en `tests/test_validation.py`:
  - `test_honest_variant_hides_near_neighbours`: un holdout de clase 2 con verdad cafeína y fps de {cafeína, isocafeína (Tanimoto alto), glucosa}, umbral 0.5. La isocafeína entra en `exclude_lib_ik` con sus filas; la glucosa no.
  - `test_honest_variant_leaves_class1_and_pool_exclusions`: `exclude_lib_ik`, `exclude_ik14` y `exclude_ident` de la clase 1 iguales a la entrada.
  - `test_honest_variant_is_idempotent`.
  - `test_cluster_bootstrap_wider_than_iid`: 50 clústeres, cada uno con 5 copias idénticas de la misma diferencia. El IC por clúster es más ancho que el iid y `diff` es igual en ambos.
  - `test_cluster_bootstrap_none_matches_previous`: `clusters=None` da el mismo dict que hoy, con la misma semilla.
- [ ] **Step 2:** Run `TESTS='tests/test_validation.py'`. Expected: FAIL (`honest_variant` no existe; `clusters` es un argumento inesperado).
- [ ] **Step 3:** Implementar `honest_variant`, el `clusters` del bootstrap y los clústeres en `run_validation.py`, más `make_honest_holdouts.py`. Reutilizar la lógica de vecinos de la clase 3 de `build_holdout`.
- [ ] **Step 4:** Run `TESTS='tests/test_validation.py tests/test_run_validation.py'`. Expected: PASS. Suite completa: PASS.
- [ ] **Step 5:** Escribir `jobs/casmi_fase2_honest.slurm`, partiendo de la cabecera de `casmi_phase15_grid_full.slurm` (32 CPU, 96G, 4 h):
  1. `make_honest_holdouts.py`;
  2. `run_validation.py --holdouts holdout_v2h_s{0..4} --tag fase2_honest_job$ID --weights pop=1,coconut=0,lib=2,analog=0 pop=1,coconut=0,lib=2,analog=30 pop=1,coconut=0,lib=2,analog=100`;
  3. la misma validación sobre `holdout_v2_s{0..4}` sólo con analog 0/100, para tener el bootstrap por clúster de la referencia estándar.

  Linter, `--test-only` y envío.
- [ ] **Step 6:** Expected: en la variante estándar, analog=100 reproduce c1 0.914 / c2 0.458 / c2b 0.485 (±0.001; es determinista). En la honesta, c2 y c2b de analog=100 bajan. Anotar en `reports/fase2_ledger.md`: tabla de ambas variantes, IC por clúster frente a iid y las **referencias honestas** (c1, c2, c2b, `mrr_lb_est` de analog=100). Si en la honesta analog=30 supera a analog=100 en c2, se anota, pero la referencia sigue siendo analog=100 (el ranker de Kaggle).
- [ ] **Step 7: Commit** `validation: honest holdout variant (lib neighbours >= 0.85 hidden) and cluster bootstrap` y, aparte, `ledger: phase-2 honest harness reference (job N)`.

---

### Task 2: `candidate_frame` — todos los candidatos con features y score de regla

**Files:**
- Modify: `casmi/ranker.py`
- Test: `tests/test_ranker.py`

**Interfaces:**
- Consumes: `library_hits`, `analog_neighbours`, `_pool`, `molecule_mass`, `morgan_packed`, `tanimoto_matrix`, `analog_score` (existentes).
- Produces:
  - `candidate_frame(group, lib, idx, tau=0.80, exclude_rows=None, exclude_ik14=None, weights=RankWeights(), analogs=None, exclude_lib_ik=None) -> tuple[list[str], pd.DataFrame]`:
    - devuelve `(first, frame)`. `first` son los SMILES con `lib_cos ≥ tau`, en orden de coseno, igual que hoy.
    - `frame` tiene una fila por candidato del pool, más los aciertos de librería que no están en el pool (`in_pool=0`), ordenado por `rule_score` descendente (sort estable, como hoy).
    - columnas: `smiles`, `ik14`, `formula`, `fp_row` (índice en `frame.attrs['fps']`, un `(n, 32) uint64` con el Morgan empaquetado de las filas) y las features de `BASE_FEATURES`.
  - `BASE_FEATURES` (nombres exactos, en este orden):
    `lib_cos, lib_matched, in_pool, analog_score, nb_n, nb_mcos_max, nb_mcos_mean, nb_tani_max, nb_tani_top1, pop, log_nsid, log_npmid, in_coconut, mass_err_ppm, n_pool, n_same_formula, frac_same_formula, is_pos, n_spectra, adduct_code, rule_score, rule_rank`.
    - `nb_*`: estadísticos de los vecinos de `analog_neighbours` (n; mcos máximo y medio; Tanimoto máximo del candidato con cualquier vecino; Tanimoto con el vecino de mayor mcos). Sin vecinos: `nb_n=0` y el resto 0.
    - `mass_err_ppm`: `(mono_mass − masa de la molécula) / masa · 1e6`; NaN si `in_pool=0`.
    - `adduct_code`: índice en `list(ADDUCT_DELTA)` del aducto más frecuente de la molécula; `len(ADDUCT_DELTA)` si es desconocido.
    - `rule_rank`: 0..n−1.
  - `assemble(first: list, ordered: list, exclude_ident=None) -> list`: deduplicación por identidad sobre `(first + ordered)[:SHORTLIST]` y hasta `MAX_OUT`. Es el bucle final actual de `rank_molecule`, extraído.
  - `rank_molecule(...)`: misma firma y misma salida que hoy, implementada como `assemble(first, frame['smiles'].tolist(), exclude_ident)`.

- [ ] **Step 1:** Tests:
  - `test_rank_molecule_unchanged_by_refactor`: con `tiny_library`, `tiny_index` y `analog_setup`, guardar antes del refactor la salida de `rank_molecule` para `caffeine_group`, `weird_mass_group` y `empty_peaks_group` con analog 0 y 3, como literales en el test. Después, deben ser iguales.
  - `test_candidate_frame_columns_and_order`: columnas ⊇ `BASE_FEATURES`; `rule_score` no creciente; `rule_rank == arange`.
  - `test_candidate_frame_has_no_in_train`: `'in_train' not in frame.columns`. Además, invertir `in_train` en el pool deja `frame[BASE_FEATURES]` idéntico.
  - `test_candidate_frame_without_neighbours_or_hits`: `empty_peaks_group` → `nb_n == 0`, `lib_cos == 0` y sin excepción.
  - `test_only_lib_rows_marked`: un acierto de librería ausente del pool aparece con `in_pool == 0` y `mass_err_ppm` NaN.
- [ ] **Step 2:** Run `TESTS='tests/test_ranker.py'`. Expected: los tests nuevos FAIL (`candidate_frame` no existe). `test_rank_molecule_unchanged_by_refactor` PASS antes del refactor, porque fija la línea base.
- [ ] **Step 3:** Implementar. El cálculo de `analog_score` ya produce el Morgan de todas las filas: guardar ese `fps` en `frame.attrs['fps']` (las Tasks 3 y 10 lo reutilizan). Si analog está apagado o falla, los fps se calculan igualmente con `morgan_packed`, para que `nb_*` y `enc_*` tengan entrada. Mantener el `try/except (ValueError, MemoryError)` actual.
- [ ] **Step 4:** Run `TESTS='tests/test_ranker.py'` y la suite completa. Expected: PASS.
- [ ] **Step 5: Commit** `ranker: candidate_frame with per-candidate features; rank_molecule is its order (no output change)`.

---

### Task 3: Dataset del LTR y recall@K

**Files:**
- Create: `scripts/build_ltr_dataset.py`, `jobs/casmi_ltr_dataset.slurm`
- Test: `tests/test_build_ltr_dataset.py`

**Interfaces:**
- Consumes: `candidate_frame`, `Holdout.load`, `identity`.
- Produces:
  - `molecule_rows(group, holdout, mid, lib, idx, weights, analogs, tau, k_max) -> tuple[pd.DataFrame, dict]`:
    - filas: las `k_max` primeras del frame, con `label` (identidad == verdad; se calcula la identidad sólo para las filas con la misma fórmula que la verdad o con `in_pool=0`, y las demás quedan con `label=0`), `in_first` (SMILES ∈ `first`), `smiles` y `fp_row`;
    - resumen: `truth_rank` (posición 0-based de la verdad en el frame completo; −1 si falta), `truth_in_first`, `n_frame`, `first` (lista).
  - CLI `--holdouts ... --variant-tag {std,honest} --k-max 1000 --workers N --out DIR` escribe:
    - `DIR/rows_<variant>.parquet`: `variant, seed, molecule_id, cls, truth_ident` + `BASE_FEATURES` + `label, in_first, smiles`;
    - `DIR/fps_<variant>.npy`: Morgan empaquetado alineado con las filas;
    - `DIR/molecules_<variant>.parquet`: resumen por molécula, con `first` serializado con `;`;
    - `DIR/recall.json`: recall@K para K ∈ {25, 100, 200, 300, 500, 1000, todo}, por clase y variante.
  - **Regla de K:** `K` = el menor de {100, 200, 300, 500} con recall@K ≥ recall@1000 − 0.01 en c2 y en c2b (variante estándar). Si ninguno cumple, 500. Se registra en el ledger y en `recall.json['K']`.

- [ ] **Step 1:** Tests:
  - `test_molecule_rows_labels_truth_by_identity`: verdad escrita como tautómero o SMILES no canónico → `label == 1` en su fila.
  - `test_truth_rank_minus_one_when_absent`: clase 3 → −1.
  - `test_rows_never_contain_in_train`.
  - `test_recall_at_k_from_truth_ranks`: con rangos {0, 150, 600, −1}, recall@100 = 0.25, @200 = 0.5, @1000 = 0.75.
- [ ] **Step 2:** Run. Expected: FAIL (el módulo no existe).
- [ ] **Step 3:** Implementar. Reutilizar `make_submission`/fork como en `run_validation.py`, con un worker por molécula que devuelve filas y resumen.
- [ ] **Step 4:** Run `TESTS='tests/test_build_ltr_dataset.py'` y la suite. Expected: PASS.
- [ ] **Step 5:** `jobs/casmi_ltr_dataset.slurm` (32 CPU, 128G, 6 h): ambas variantes sobre los 5 holdouts (`v2` y `v2h`) con `--analogs analogs_val`, salida en `runs/$ID/ltr_data/`, copiada luego a `data/artifacts/ltr_data_<ID>/`. Linter, test-only y envío.
- [ ] **Step 6:** Expected:
  - consistencia: el MRR de regla recalculado desde `molecules_*` + filas (orden por `rule_rank`, `assemble`) coincide con la Task 1 (c2 0.458 std; honesta según el ledger) con diferencia ≤ 0.002;
  - c2 recall@1000 ≥ 0.80.

  Anotar en el ledger la tabla de recall@K, la K elegida, el tamaño en GB y la duración.
- [ ] **Step 7: Commit** `ltr: training rows (top-1000 per molecule, identity labels) and recall@K`.

---

### Task 4: `casmi/ltr.py` — folds, entrenamiento, predicción y modelo persistente

**Files:**
- Create: `casmi/ltr.py`
- Test: `tests/test_ltr.py`

**Interfaces:**
- Consumes: `BASE_FEATURES` (Task 2).
- Produces:
  - `ENC_FEATURES = ['enc_cos', 'enc_tani', 'enc_cos_rel', 'enc_tani_rel']`.
  - `REL_FEATURES = ['pop_rel', 'analog_rel', 'lib_cos_rel', 'nb_tani_max_rel']`.
  - `add_relative(df, by) -> df`: `x_rel = x − max(x)` dentro de cada grupo `by` (columnas `variant, seed, molecule_id`), calculado sobre las K filas.
  - `group_kfold(groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> np.ndarray`: fold por fila, en 0..n_splits−1. Asigna grupos únicos barajados con `seed` a folds balanceados por número de filas (greedy al fold más ligero). Es determinista.
  - `LTR_PARAMS: dict` (valores de Global Constraints).
  - `train_lambdarank(df, features, params=LTR_PARAMS, seed=0, num_threads=0) -> lgb.Booster`: descarta los grupos sin `label == 1`, ordena por grupo y hace early stopping con un 10 % de grupos internos (`group_kfold(..., n_splits=10)`, fold 0).
  - `predict_scores(booster, df, features) -> np.ndarray`.
  - `rerank(first, frame, scores, exclude_ident=None) -> list`: `assemble(first, smiles ordenados por score descendente con desempate por rule_rank, exclude_ident)`.
  - `LTRModel`, con atributos `booster`, `features` y `k`:
    - `save(dir)` escribe `model.txt` (`booster.save_model`) y `features.json` (`{"features": [...], "k": K, "lightgbm": version, "train_variant": "honest", "commit": ...}`);
    - `LTRModel.load(dir)` es perezoso: el booster se carga en el primer `predict` de cada proceso (PID guardado), por seguridad con fork y OpenMP;
    - `predict(frame) -> np.ndarray` usa `num_threads=1`, toma las columnas en el orden de `features.json` y lanza `ValueError` si falta alguna.

- [ ] **Step 1:** Tests:
  - `test_group_kfold_never_splits_a_group`: 300 filas, 40 grupos (la misma identidad repetida como std y honest, en varias semillas). Cada grupo cae en un solo fold, todos los folds no están vacíos y el resultado es determinista para la misma semilla.
  - `test_feature_lists_exclude_in_train`: ninguna lista contiene `in_train` ni `src`.
  - `test_lambdarank_learns_separable_signal`: datos sintéticos, 200 grupos de 50 filas, la verdad con una feature `x` mayor más ruido. El MRR out-of-fold del modelo supera al MRR por orden aleatorio en ≥ 0.3.
  - `test_rerank_keeps_first_prefix`.
  - `test_ltr_model_roundtrip`: `save` y `load` dan predicciones idénticas.
  - `test_predict_rejects_missing_feature`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run `TESTS='tests/test_ltr.py'` y la suite. Expected: PASS.
- [ ] **Step 5: Commit** `ltr: group k-fold by truth identity, LambdaRank training, persistent model with column guard`.

---

### Task 5: Evaluación out-of-fold contra la regla, ablaciones y modelo final (sin encoder)

**Files:**
- Create: `scripts/train_ltr.py`, `jobs/casmi_train_ltr.slurm`
- Test: `tests/test_ltr.py` (funciones puras del script, importadas desde `scripts/train_ltr.py` como en `test_run_validation.py`)

**Interfaces:**
- Consumes: el dataset de la Task 3, `casmi.ltr`, `paired_bootstrap_by_class(clusters=...)`, `assemble`.
- Produces:
  - `oof_rr(rows, molecules, scores, k) -> dict`: clave `"<variant>:<seed>:<mid>"` → rr@25. Sale de `rerank` sobre las primeras K filas de cada molécula. Las moléculas sin filas o sin positivo (c3, verdad más allá de K) dan rr = 0 **y siguen en el dict**.
  - `rule_rr(rows, molecules) -> dict`: rr de la regla (orden por `rule_rank`) con las mismas claves.
  - CLI `--data DIR --k K --train-variant honest --features base[,-in_coconut]... --tag T`:
    - entrena con los folds de `group_kfold(truth_ident)` sobre las filas de la variante de entrenamiento;
    - predice el fold out-of-fold en **ambas** variantes (para cada molécula, el modelo que no vio su identidad);
    - escribe `reports/ltr_oof_<tag>.json`: MRR por clase y variante, `mrr_lb_est`, el bootstrap por clúster contra `rule_rr`, la importancia por ganancia y la mejor iteración por fold;
    - escribe `reports/ltr_oof_<tag>_rr.json`;
    - con `--final OUT`, entrena con todos los grupos y la mediana de las mejores iteraciones y guarda `LTRModel` en `OUT`.
  - Configuraciones del job, todas con `K` de la Task 3:
    - **M1** = `BASE_FEATURES + REL_FEATURES`, entrenado en la variante honesta;
    - **M1-coco**: sin `in_coconut` (el arnés hace que la verdad de c2 esté siempre en COCONUT y la de c2b nunca);
    - **M1-rule**: sin `rule_score`/`rule_rank`;
    - **M1-std**: entrenado en la variante estándar.

- [ ] **Step 1:** Tests:
  - `test_oof_mrr_counts_molecules_without_positive`: 3 moléculas, una de clase 3 sin filas positivas. El MRR es la suma de rr dividida entre 3, no entre 2.
  - `test_rule_rr_matches_assemble_on_rule_order`.
  - `test_oof_never_scores_with_a_model_that_saw_the_identity`: un stub de entrenamiento registra las identidades vistas; se comprueba que ninguna fila se predice con un modelo que vio su `truth_ident`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run `TESTS='tests/test_ltr.py'` y la suite. Expected: PASS.
- [ ] **Step 5:** `jobs/casmi_train_ltr.slurm` (32 CPU, 64G, 4 h): las 4 configuraciones, más `--final runs/$ID/ltr_noenc` para M1. Linter, test-only y envío.
- [ ] **Step 6:** Anotar en el ledger, por variante: tabla c1/c2/c2b/c3/`mrr_lb_est`, IC por clúster contra la regla, las 10 features de más ganancia y una lectura de las ablaciones. **Banderas de sesgo** que se escriben en el ledger si se dan:
  - M1 gana en c2 pero M1-coco no → la ganancia es el sesgo de COCONUT del arnés;
  - M1-std gana mucho en std y poco en honest → el modelo explota la serie química.
- [ ] **Step 7:** Copiar el modelo elegido (M1 o M1-coco, el que gane en `mrr_lb_est` honesto con c1 dentro de tolerancia) a `data/artifacts/ltr_noenc/`.
- [ ] **Step 8: Commit** `ltr: out-of-fold evaluation vs rule ranker with cluster bootstrap, ablations, final model` y, aparte, `ledger: phase-2 LTR without encoder (job N)`.

---

### Task 6: LTR en `rank_molecule`, `run_validation` e `infer.py` detrás de un flag

**Files:**
- Modify: `casmi/ranker.py`, `scripts/run_validation.py`, `kaggle/inference/infer.py`, `scripts/stage_kaggle_assets.sh`
- Test: `tests/test_ranker.py`, `tests/test_infer.py`

**Interfaces:**
- Consumes: `candidate_frame`, `LTRModel`, `add_relative`, `rerank`.
- Produces:
  - `rank_molecule(..., ltr: LTRModel = None, enc_probs: np.ndarray = None)`:
    - con `ltr`, ordena con `rerank` las primeras `ltr.k` filas del frame y concatena el resto en orden de regla;
    - si `ltr.predict` lanza cualquier `Exception`, registra un warning y devuelve el orden de regla;
    - `enc_probs` se usa en la Task 10.
  - `run_validation.py --ltr DIR`: sanity check end-to-end (dentro de muestra) y timing; **no** sirve para decidir.
  - `infer.py`:
    - `DEFAULT_RANKER = 'rule'` y `--ranker {rule,ltr}`;
    - en Kaggle, `ltr/` se busca en los assets; si `import lightgbm` falla, `pip install --no-deps --no-index` desde `wheels/` de los assets;
    - el log imprime `ranker=… lightgbm=<versión>|off`;
    - si falta `ltr/` o lightgbm, aviso y regla.
  - `stage_kaggle_assets.sh` copia `data/artifacts/ltr_noenc/` → `ltr/` y `bundle/wheelhouse/lightgbm-4.6.0-*.whl` → `wheels/`, si existen.

- [ ] **Step 1:** Tests:
  - `test_ltr_reorders_tail_but_not_first`: un stub de `LTRModel` puntúa más alto a la isocafeína. Sale antes que la teobromina; el acierto de librería sigue primero.
  - `test_ltr_failure_falls_back_to_rule`: el stub lanza `RuntimeError` y la salida es la de regla.
  - `test_default_ranker_is_rule` en `test_infer.py`.
  - `test_ltr_requested_without_asset_warns_and_uses_rule`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run `TESTS='tests/test_ranker.py tests/test_infer.py'` y la suite. Expected: PASS.
- [ ] **Step 5: Commit** `ranker, infer: learned reranker behind --ranker ltr with fallback to the rule ranker`.

---

### Task 7: torch ROCm en el entorno y tokenización de espectros (sin torch)

**Files:**
- Modify: `deploy/yuca/requirements-fase2.txt`, `deploy/yuca/stage_bundle.sh`
- Create: `casmi/encoder_data.py`, `scripts/encoder_exclusions.py`
- Test: `tests/test_encoder_data.py`

**Interfaces:**
- Produces:
  - `requirements-fase2.txt` + `torch==<la versión más nueva con wheel cp312 manylinux en https://download.pytorch.org/whl/rocm6.4>` con sus dependencias (`pytorch-triton-rocm`, etc.). `stage_bundle.sh` descarga torch con `--index-url https://download.pytorch.org/whl/rocm6.4` (el resto, de PyPI).
  - `ADDUCT_VOCAB = list(ADDUCT_DELTA)`; `MODE_VOCAB = ['positive', 'negative']`; un desconocido es `len(vocab)`.
  - `token_arrays(mz_list, it_list, prec, adducts, modes, n_peaks=64) -> dict`: claves `mz (b,64) f32`, `it (b,64) f32`, `mask (b,64) bool` (True = pico real), `prec (b,) f32`, `adduct (b,) i64`, `mode (b,) i64`. Picos ordenados por m/z y truncados a los 64 más intensos.
  - `library_tokens(lib, rows) -> dict`: mismas claves, desde `lib.mz/it/npk`, con `library_precursors(lib)` como precursor.
  - `query_tokens(queries: pd.DataFrame) -> tuple[dict, np.ndarray]`: aplica `clean_peaks` a cada espectro del formato de test y devuelve también `molecule_id` por fila. Omite los espectros vacíos.
  - `split_of(ik: str) -> str`: `'val'` si `int(sha1(ik).hexdigest(), 16) % 20 == 0`; si no, `'train'`.
  - `encoder_rows(lib, exclude_ik: set) -> pd.DataFrame`: columnas `row, ik, mode, split`; filas con precursor finito, `npk > 0` e `ik ∉ exclude_ik`.
  - `scripts/encoder_exclusions.py --holdouts holdout_v2_s{0..4} --fps data/artifacts/analogs_val --threshold 0.85 --out data/artifacts/encoder_excl.json`: `{"ik": [...], "threshold": 0.85, "holdouts": [...], "n_truth": n, "n_neigh": m}`.

- [ ] **Step 1:** Tests:
  - `test_token_arrays_pad_and_mask`: espectro de 3 picos → `mask.sum() == 3`, el relleno con m/z 0 e intensidad 0.
  - `test_token_arrays_truncates_to_most_intense`: 100 picos → se quedan los 64 más intensos, ordenados por m/z.
  - `test_unknown_adduct_maps_to_oov`.
  - `test_query_tokens_skips_empty_spectra`.
  - `test_encoder_rows_drops_excluded_and_unknown_adduct`: con `tiny_library`.
  - `test_split_is_deterministic_and_about_5_percent`: sobre 10,000 iks sintéticos, la fracción de `val` está en [0.04, 0.06].
  - `test_exclusions_cover_truths_and_neighbours`: con un holdout sintético.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run `TESTS='tests/test_encoder_data.py'` y la suite. Expected: PASS.
- [ ] **Step 5 (usuario, laptop):** `stage_bundle.sh` y copiar el wheelhouse; luego `sbatch jobs/casmi_setup.slurm`.
- [ ] **Step 6:** Verificar torch en un nodo GPU con `jobs/casmi_gpu_probe.slurm`, ampliado con `.venv/bin/python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`. Expected: `True` y `AMD Instinct MI210`. Si `is_available()` es False, **parar** y reportar al usuario: probar el índice `rocm7.x` o pasar a la ruta Kaggle (Task 9). No reintentar en bucle.
- [ ] **Step 7: Commit** `encoder: torch-free spectrum tokenisation, training exclusions; torch ROCm in the offline bundle`.

---

### Task 8: `SpectrumEncoder` (torch)

**Files:**
- Create: `casmi/encoder.py`
- Test: `tests/test_encoder.py` (empieza con `torch = pytest.importorskip('torch')`)

**Interfaces:**
- Consumes: el dict de `token_arrays` (Task 7).
- Produces:
  - `EncoderConfig` (dataclass): `n_bits=2048, d_model=256, n_layers=4, n_heads=8, d_ff=1024, dropout=0.1, n_freq=32, lambda_min=0.01, lambda_max=1000.0, n_adducts=len(ADDUCT_VOCAB)+1, n_modes=3`. Métodos `to_json()` y `from_json()`.
  - `fourier(x, cfg) -> Tensor (..., 2*n_freq)`: `sin`/`cos` de `2π·x/λ_k`, con λ log-espaciadas entre `lambda_min` y `lambda_max`.
  - `SpectrumEncoder(cfg)` (`nn.Module`):
    - `forward(mz, it, mask, prec, adduct, mode) -> logits (b, n_bits)`;
    - token de pico = `Linear([fourier(mz), fourier(prec − mz), it])`;
    - token de precursor = `Linear(fourier(prec)) + Emb(adduct) + Emb(mode)`, en la posición 0;
    - `nn.TransformerEncoder` pre-norm, `batch_first`, con `src_key_padding_mask = ~[True, mask]`;
    - cabeza sobre la posición 0: `LayerNorm → Linear(d, 1024) → GELU → Linear(1024, n_bits)`.
  - `save_encoder(model, cfg, dir, meta: dict)` escribe `encoder.pt` (state_dict fp32) y `encoder.json` (cfg + meta: commit, épocas, métricas de validación, hash de `encoder_excl.json`).
  - `load_encoder(dir, device='cpu') -> (model.eval(), cfg)`.
  - `predict_probs(model, tokens: dict, batch=1024, device='cpu') -> np.ndarray (b, n_bits) float32`: sigmoide, bajo `torch.no_grad()`.

- [ ] **Step 1:** Tests:
  - `test_forward_shape`;
  - `test_padding_does_not_change_output`: el mismo espectro con 5 y con 64 posiciones de relleno da logits iguales (atol 1e-5, en eval);
  - `test_overfits_tiny_batch`: 8 espectros y 200 pasos de Adam → BCE < 0.1;
  - `test_save_load_roundtrip_identical`;
  - `test_fourier_shape_and_range`.
- [ ] **Step 2:** Run (la suite ya tiene torch tras la Task 7). Expected: FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run `TESTS='tests/test_encoder.py'` y la suite. Expected: PASS.
- [ ] **Step 5: Commit** `encoder: peak transformer predicting Morgan bits (single fingerprint head)`.

---

### Task 9: Entrenamiento del encoder en 1 MI210

**Files:**
- Create: `scripts/train_encoder.py`, `jobs/casmi_train_encoder.slurm`
- Test: `tests/test_encoder.py` (`test_train_one_epoch_smoke`)

**Interfaces:**
- Consumes: `encoder_rows`, `library_tokens`, `split_of`, `SpectrumEncoder`, `save_encoder`, `data/artifacts/analogs_val/fps.npy` + `fps_ik.parquet` (Morgan por identidad: el objetivo).
- Produces:
  - `fit(lib, rows, fp_by_ik, cfg, epochs, batch, lr, cap_per_key, seed, device, out, log_every) -> dict`: métricas por época (`train_bce`, `val_bce`, `val_cos`, `val_tani@0.5`). Guarda en `out/best/` el modelo de menor `val_bce`.
  - CLI `--library --excl --fps --out --epochs 20 --batch 512 --lr 3e-4 --cap-per-key 16 --seed 0 --device cuda --max-steps N`. `--max-steps` es para el smoke test.
  - El job:
    - partición `gpu`, `--gres=gpu:1`, 8 CPU, 64G, `--time=12:00:00`;
    - escribe en `runs/$ID/encoder/`;
    - imprime el nodo y `torch.cuda.get_device_name`;
    - si sale `nan` en la pérdida, aborta.

- [ ] **Step 1:** Test `test_train_one_epoch_smoke`: `tiny_library`, cfg con `d_model=32`, 1 capa, `n_bits=2048`, `--max-steps 5` en CPU. Escribe `best/encoder.pt` y la métrica `val_bce` es finita.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implementar. Seeds de numpy y torch; `torch.backends.cudnn.benchmark=False`; bf16 autocast sólo si `device == 'cuda'`; muestreo por época con `cap_per_key` y `np.random.default_rng(seed + epoch)`.
- [ ] **Step 4:** Run `TESTS='tests/test_encoder.py'` y la suite. Expected: PASS.
- [ ] **Step 5:** Generar `data/artifacts/encoder_excl.json` con un job CPU corto: añadir la llamada a `scripts/encoder_exclusions.py` al principio de `casmi_train_encoder.slurm` como paso idempotente (si el JSON ya existe con el mismo `threshold`, no se reescribe).
- [ ] **Step 6:** Hacer un piloto `--epochs 1` en GPU (nivel 1, 1 GPU, ≤ 2 h). Expected: el tiempo por época y `val_cos` mejoran frente a predecir la frecuencia media de cada bit (línea base calculada en el mismo script e impresa). Con el tiempo medido, fijar `--epochs` para que el entrenamiento completo quepa en ≤ 12 h. Si no cabe con 20 épocas, reducirlas y anotarlo.
- [ ] **Step 7:** Entrenamiento completo y copia de `runs/$ID/encoder/best` → `data/artifacts/encoder/`. Anotar en el ledger: curvas, `val_cos`/`val_tani` y la línea base, horas de GPU, nodo y commit.
- [ ] **Step 8: Commit** `encoder: training script and 1-GPU job (MI210)` y, aparte, `ledger: encoder training (job N)`.

**Alternativa Kaggle GPU (sólo si D1 = Kaggle):**

- El mismo `scripts/train_encoder.py` corre en un kernel `kaggle/train_encoder/` (nuevo, con `kernel-metadata.json` de GPU e internet off) que lee del dataset de assets `library/`, `analogs_val/fps*` y `encoder_excl.json`.
- El usuario hace `kaggle kernels push` desde el laptop y trae `encoder/` a `data/artifacts/encoder/`.
- Consume ~3–6 h de la cuota semanal por entrenamiento.

---

### Task 10: Predicciones del encoder, features `enc_*` y LTR con encoder

**Files:**
- Create: `scripts/predict_encoder.py`
- Modify: `casmi/ltr.py`, `scripts/build_ltr_dataset.py`, `scripts/train_ltr.py`, `casmi/ranker.py`
- Test: `tests/test_ltr.py`, `tests/test_encoder.py`, `tests/test_build_ltr_dataset.py`

**Interfaces:**
- Consumes: `load_encoder`, `predict_probs`, `query_tokens`, `frame.attrs['fps']`, `fps_<variant>.npy`.
- Produces:
  - `scripts/predict_encoder.py --model DIR --queries Q.parquet [...] --out P.parquet --device cpu|cuda` escribe columnas `source` (ruta de las consultas), `molecule_id` y `probs` (lista float16 de 2,048: media de las sigmoides de los espectros de la molécula, de todos los modos). Las consultas de `v2` y `v2h` son idénticas, así que se predice una vez por semilla.
  - `encoder_features(cand_fps: np.ndarray (n,32) uint64, probs: np.ndarray (2048,)) -> dict`:
    - `enc_cos = p·b / (‖p‖‖b‖)`;
    - `enc_tani = p·b / (Σp + Σb − p·b)`, con `b` los bits desempaquetados (`np.unpackbits(..., bitorder='little')`);
    - 0 si `b` está vacío.

    `add_relative` añade `enc_cos_rel` y `enc_tani_rel`.
  - `build_ltr_dataset.py --enc-pred P.parquet` añade `ENC_FEATURES` a las filas existentes **sin** recalcular el frame (usa `fps_<variant>.npy`).
  - `rank_molecule(..., enc_probs=...)` calcula `ENC_FEATURES` para las primeras `ltr.k` filas cuando el modelo las pide.
  - Configuraciones de `train_ltr.py`:
    - **M2** = M1 + `ENC_FEATURES`;
    - **M2-coco**: M2 sin `in_coconut`;
    - **M2-std**: M2 entrenado en la variante estándar;
    - `--final` de M2 → `ltr_enc`.

- [ ] **Step 1:** Tests:
  - `test_encoder_features_perfect_and_empty`: `p == b` → `enc_cos = 1` y `enc_tani = 1`; b vacío → 0.
  - `test_enc_features_added_without_recomputing_frame`: las filas antes y después coinciden en `BASE_FEATURES`.
  - `test_predict_encoder_means_over_spectra`: un modelo stub da la media por molécula.
  - `test_rank_molecule_enc_probs_used_only_when_model_requests`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run las tres suites y la completa. Expected: PASS.
- [ ] **Step 5:** Job: `predict_encoder.py` sobre las 5 semillas (CPU basta: ~11 k espectros) → `data/artifacts/enc_pred_<ID>/`; después `build_ltr_dataset.py --enc-pred` y `train_ltr.py` con M1 (como control, para comprobar que es determinista frente a la Task 5), M2, M2-coco y M2-std.
- [ ] **Step 6:** Anotar en el ledger la tabla de las Tasks 5 y 10 juntas, en ambas variantes, con los IC por clúster contra la regla y M2 contra M1. Copiar el modelo elegido a `data/artifacts/ltr_enc/`. **Comprobar el criterio de salida** (Global Constraints) para el mejor de M1/M2 y escribir el veredicto: cumple / no cumple y por cuánto.
- [ ] **Step 7: Commit** `ltr: encoder similarity features (enc_cos, enc_tani) and LTR with encoder` y, aparte, `ledger: phase-2 LTR with encoder, exit-criterion verdict (job N)`.

---

### Task 11: Inferencia de Kaggle con encoder + LTR, presupuesto y empaquetado

**Files:**
- Modify: `kaggle/inference/infer.py`, `scripts/stage_kaggle_assets.sh`, `kaggle/SUBMISSION.md`
- Create: `jobs/casmi_infer_timing.slurm`
- Test: `tests/test_infer.py`

**Interfaces:**
- Consumes: `scripts/predict_encoder.py`, `LTRModel`, `rank_molecule(ltr=, enc_probs=)`.
- Produces:
  - `infer.py`, con `--ranker ltr`:
    1. si existen `encoder/` y `ltr_enc/`, corre `predict_encoder.py` en un **subproceso** (`sys.executable`, `--device cpu`, timeout de 30 min) antes de `make_submission`. El proceso padre nunca importa torch, para evitar el fork con hilos de torch;
    2. si el subproceso funciona, usa `ltr_enc` con `enc_probs` por molécula;
    3. si falla o no hay encoder, usa `ltr` (sin encoder);
    4. si tampoco hay LTR o lightgbm, usa la regla.

    Cada salto de la cascada imprime `WARNING fallback: <motivo>`. `select_ranker(paths, lightgbm_ok, enc_ok) -> str` es una función pura, para poder testearla.
  - `stage_kaggle_assets.sh`: copia `encoder/` (`encoder.pt`, `encoder.json`) y `ltr_enc/` → `ltr_enc/`.
  - `jobs/casmi_infer_timing.slurm` (4 CPU, 30G, 3 h): `infer.py --local --ranker ltr --workers 4` sobre el test visible y sobre `holdout_v2_s0/queries.parquet`. Imprime segundos, `max_rss` del padre y de los hijos, y el escalón de la cascada usado.

- [ ] **Step 1:** Tests:
  - `test_select_ranker_cascade`: todas las combinaciones de {encoder ok/falla, lightgbm ok/falta, ltr_enc presente/ausente} → `ltr_enc` | `ltr` | `rule`.
  - `test_encoder_subprocess_failure_falls_back`: un subproceso stub que sale con código 1 → `ltr` y un aviso.
  - `test_parent_never_imports_torch`: tras `main()` con stubs, `'torch' not in sys.modules`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run `TESTS='tests/test_infer.py'` y la suite. Expected: PASS.
- [ ] **Step 5:** Job de timing. Expected:
  - test visible ≤ 2 h, `max_rss` total ≤ 28 GB, `submission valid` y escalón `ltr_enc`;
  - sanity: el holdout s0 con `ltr_enc` (dentro de muestra) tiene c2 ≥ el OOF de M2.

  Anotar en el ledger.
- [ ] **Step 6:** Si la Task 10 cumplió el criterio, cambiar `DEFAULT_RANKER = 'ltr'` (con su test `test_default_ranker_is_ltr` en lugar de `..._is_rule`) y documentar en el comentario de `infer.py` los números y los jobs. Si no cumplió, `DEFAULT_RANKER` sigue en `'rule'` y se anota el motivo.
- [ ] **Step 7:** Hacer el staging (`scripts/stage_kaggle_assets.sh v<fecha>-fase2`) y `ASSETS=… sbatch jobs/casmi_pack_submission.slurm`. **No** subir ni enviar: el usuario sube el zip desde el laptop, y cada submission requiere su confirmación explícita.
- [ ] **Step 8: Commit** `infer: encoder subprocess + LTR cascade for Kaggle; timing on 4 CPUs (job N)`.

---

### Task 12: Cierre de la fase

**Files:**
- Modify: `reports/fase2_ledger.md`, `docs/CONTEXTO_YUCA.md`, `.claude/skills/yuca-hpc-ops/references/entorno-yuca.md` sólo si el usuario lo aprueba (hechos de la GPU: driver 6.12.12, ROCm 6.4.3/7.2.2, `gpu:MI210:2` por nodo)

- [ ] **Step 1:** Ledger: veredicto final del criterio de salida en ambas variantes y proyección al LB con el factor de traducción observado (~30 % de la ganancia local en 2b; `reports/lb_log.md`). Añadir la lista de deudas menores.
- [ ] **Step 2:** `docs/CONTEXTO_YUCA.md`:
  - la tabla de fases (Fase 2 → hecha o parcial);
  - la tabla de jobs nuevos;
  - los artefactos (`holdout_v2h_s*`, `ltr_data_*`, `encoder/`, `ltr_noenc/`, `ltr_enc/`);
  - los siguientes pasos (Fase 3).
- [ ] **Step 3:** Suite completa: PASS. **Commit** `docs: close phase 2 (ledger verdict, context for next session)`.
