# Fase 3 — El LTR elige entre candidatos del pool y generados (2026-11-22)

**Resultado.** Se añadieron al dataset LTR los candidatos generados por `casmi/generate.py`: ~170 por molécula, como filas `in_pool=0` y con 7 features de generación. Con eso, el LambdaRank OOF (modelo **G**) obtiene en la variante honest:

- **c3 0.066**, frente a 0 sin generados;
- **lb_v3 +0.036 [IC95 +0.029, +0.044] frente a M2**;
- **+0.031 [+0.024, +0.037] frente a M2 + cola de 10**.

El costo está en c2b (−0.017), c1 (−0.005) y c2 (−0.007, con el IC tocando 0).

Modelo guardado en `data/artifacts/ltr_gen_v1/`. Se cumplió el criterio: el IC inferior de lb_v3 es mayor que 0.

## Qué se hizo

**1. Dataset** (`scripts/build_ltr_dataset_gen.py`, jobs 2247402 honest y 2247403 std, 11 min cada uno con 48 núcleos). Para cada molécula de holdout_v2[h]_s0..4 (8,450 en total):

- **Padres:**
  - las 10 primeras filas del dataset `ltr_data_enc_2247113` (orden de regla);
  - las 5 mejores por enc_tani;
  - los 10 mejores análogos espectrales (con `exclude_lib_ik`).
  - Las filas de la verdad excluidas por el arnés (`exclude_ident`) nunca son padres.
- **Generación:** 3 fórmulas objetivo, profundidad 2, presupuesto de 5 s. Se quitan los candidatos que ya están entre las 500 filas del pool y se queda el top-200 por enc_tani + analog_score.
- **Features de las filas generadas:**
  - las mismas que el pool cuando se pueden calcular: enc_cos/enc_tani, analog_score, nb_tani_max/top1, mass_err_ppm, n_same_formula y las de nivel molécula;
  - NaN en las que solo existen en el pool: pop, log_nsid, log_npmid, in_coconut, rule_score;
  - lib_cos = in_pool = 0;
  - rule_rank = 500 + gen_rank;
  - nuevas: `is_generated`, `gen_depth`, `gen_parent_tani`, `gen_parent_rank`, `gen_parent_kind`, `gen_score`, `gen_rank`.
- **Etiqueta:** por identidad de la métrica.
- **Tamaño:** 716 k filas por variante, 35 MB por variante.
- **Verdad entre los generados (top-200):**

| clase | verdad generada |
|---|---|
| c3 | 29.1 % |
| c1 | 6.3 % |
| c2 | 5.8 % |
| c2b | 1.1 % |

Una molécula falló en ambas variantes (h2_0038 de s1, TypeError) y quedó sin filas generadas.

**2. OOF** (`scripts/train_ltr_gen.py`, job 2247405, 55 min con 32 núcleos):

- Folds por identidad de la verdad a nivel molécula (5 folds), idénticos para todas las configuraciones.
- Se entrena con honest y se predice OOF en std y honest. `LTR_PARAMS` de la fase 2, K = 500.
- `exclude_ident` quita las filas de la verdad c3 que vienen del pool; una verdad c3 **generada** es un positivo legítimo.
- IC: bootstrap pareado por clúster (identidad de la verdad), `casmi/lbstats.py`.
- c2 va sin reponderar.

## Resultados (OOF, MRR@25)

### honest

| config | c1 | c2 | c2b | c3 | lb_est | lb_v3 | lb_v3 vs M2 [IC95] | lb_v3 vs M2+cola10 [IC95] |
|---|---|---|---|---|---|---|---|---|
| M2 (solo pool) | 0.9182 | 0.5885 | 0.5824 | 0 | 0.4090 | 0.2874 | — | −0.0055 [−0.0063, −0.0047] |
| M2 + cola10 | 0.9181 | 0.5874 | 0.5817 | 0.0098 | 0.4125 | 0.2929 | +0.0055 [+0.0047, +0.0063] | — |
| **G (pool + generados)** | 0.9130 | 0.5811 | 0.5655 | **0.0658** | **0.4262** | **0.3236** | **+0.0361 [+0.0288, +0.0435]** | **+0.0306 [+0.0238, +0.0373]** |
| M2-nopop | 0.9019 | 0.5156 | 0.5480 | 0 | 0.3909 | 0.2655 | −0.0220 [−0.0271, −0.0172] | −0.0275 |
| M2-nopop + cola10 | 0.9018 | 0.5138 | 0.5461 | 0.0099 | 0.3939 | 0.2708 | −0.0166 | −0.0221 |
| G-nopop | 0.9087 | 0.5034 | 0.5300 | 0.0685 | 0.4106 | 0.3036 | +0.0161 [+0.0073, +0.0251] | +0.0106 [+0.0023, +0.0192] |

**G frente a M2, por clase** (honest, IC por clúster):

| clase | diferencia | IC95 |
|---|---|---|
| c1 | −0.0052 | [−0.0118, −0.0002] |
| c2 | −0.0074 | [−0.0162, +0.0011] |
| c2b | −0.0169 | [−0.0249, −0.0096] |
| c3 | +0.0658 | [+0.0545, +0.0779] |

lb_est también sube: +0.017.

### std

Mismo cuadro. G: c1 0.9130, c2 0.5678, c2b 0.5610, c3 0.0653, lb_est 0.4240, lb_v3 0.3197.

| comparación | lb_v3 | IC95 |
|---|---|---|
| G vs M2 | +0.0370 | [+0.0297, +0.0441] |
| G vs M2 + cola10 | +0.0314 | [+0.0247, +0.0380] |
| G-nopop vs M2 | +0.0155 | [+0.0065, +0.0245] |

### Lecturas

- **El LTR sabe cuándo subir un generado.** c3 pasa de 0.0098 (cola de 10) a 0.066, siete veces más. Es el 64 % de la cota "detector perfecto, top-1 en la posición 1" (0.104) del informe de alcanzabilidad.
- **Costo en c2b** (−0.017): son los isómeros de una sola librería timsTOF; el modelo a veces antepone un generado a la verdad del pool. c1 y c2 casi no se mueven. Con los pesos v3 la ganancia neta es clara; con lb_est también.
- **Ablación sin popularidad** (sin pop, log_nsid, log_npmid, pop_rel, rule_score ni rule_rank):
  - en el arnés cuesta −0.022 de lb_v3 a M2 y −0.020 a G, sobre todo en c2 (−0.08), porque las verdades c2 del arnés son populares (sesgo diagnosticado);
  - en c3 rinde igual o un poco mejor (0.0685 frente a 0.0658);
  - si el c2 real es impopular, como sugiere el diagnóstico, G-nopop puede rendir más en el test oculto.
  - Recomendación: evaluar ambas con el c2 reponderado (`c2_reweighted`) antes de elegir. Aquí no lo hice porque los pesos por molécula los lleva otro agente.
- **M2 aquí es OOF**, no in-sample: c2 0.589 frente a 0.686 in-sample en `fase3_c3_reachability.md`. Por eso las comparaciones de este informe son las honestas.

## Tiempo en Kaggle (presupuesto de 9 h en 4 CPU, ~1,200 moléculas)

**Generación + features** por molécula, en un núcleo (incluye una consulta de análogos que en inferencia puede reutilizar la de `candidate_frame`):

| clase | media | p95 |
|---|---|---|
| c1 | 5.1 s | 9.4 s |
| c2 | 3.5 s | 8.8 s |
| c3 | 3.6 s | 9.2 s |
| c2b | 2.4 s | 2.9 s |

El presupuesto de 5 s acota la generación; el resto es puntuación e identidad.

**Para 1,200 moléculas:** ≈ 1,200 × 4.5 s / 4 ≈ **23 min** más, sobre los ~27 min del ranking base. Las ~170 filas extra por molécula en el LTR (K = 500 + 170) cuestan milisegundos. Total estimado < 1 h; cabe de sobra.

## Para integrarlo en `infer.py` (no es mío)

1. Tras `candidate_frame`:
   - parents = las 10 primeras filas en orden de regla + las 5 mejores por enc_tani (sobre las primeras 500) + 10 análogos (los de `analog_neighbours`, ya calculados dentro de `candidate_frame`; conviene devolverlos);
   - targets = las 3 primeras fórmulas del pool entre esos padres;
   - llamar a `casmi.generate.candidate_rows(..., exclude_smiles=<las 500 filas>, time_budget=5, top_n=200)`.
2. Construir las filas generadas exactamente como `build_ltr_dataset_gen.process`:
   - NaN en las features del pool;
   - rule_rank = K + gen_rank;
   - las filas del pool con `is_generated=0` y gen_* = NaN.
3. Calcular `add_relative` sobre la cabeza combinada y puntuar con `data/artifacts/ltr_gen_v1`:
   - `features.json` + `gen.json` con la configuración;
   - 232 rondas, entrenado con todas las moléculas honest.
4. Conviene un test de paridad dataset ↔ inferencia como el de la fase 2 (job 2247214).

## Recomendación

- **Adoptar G (`ltr_gen_v1`)** como siguiente candidato a submission: es la mayor ganancia de lb_v3 medida hasta ahora (+0.036, IC > 0). Primero hay que hacer la integración y la paridad en `infer.py`.
- **Antes de la final, decidir entre G y G-nopop** con el c2 reponderado y, si es posible, con un holdout c2' sin espectros. En c3 son equivalentes.
- **Siguientes palancas:**
  - más cobertura (25 padres: de 35 % a 40 % de "cualquiera");
  - el generador de novo del otro agente como fuente adicional de filas `is_generated` (con su propio `gen_parent_kind`), entrenado con el mismo esquema;
  - features de fragmentos o forward para separar isómeros generados.
- **Reserva:** las verdades c3 del arnés tienen hermanos en COCONUT (sección 3 de `fase3_c3_reachability.md`). El test real puede ser más novedoso. Con la variante estricta, el recall de generación baja de 3 a 7 puntos.

**Faltas de proceso.** Ejecuté por error dos veces `python3 -c` trivial en el login node, sin carga, además de la edición de texto ya reportada. No se repetirá.

## Fase 3b — decisión con v3 y v3.1, integración en `infer.py` (2026-11-22)

### Arreglo previo

`h2_0038` fallaba porque `CalcMolFormula` devolvía fórmulas con carga o isótopo que `formula_counts` no sabe leer. Ahora se omiten esos padres y productos (test `test_charged_or_isotopic_structures_are_skipped_not_fatal`, commit a9026f4). Los datasets reconstruidos (2247867/8) tienen las 4,225 moléculas.

### Variantes comparadas

Las tres se entrenaron con todas las moléculas honest de v2h; las rondas son la mediana del OOF:

| variante | qué cambia | modelo |
|---|---|---|
| G | — | `ltr_gen_v1` |
| G-nopop | sin pop, log_nsid, log_npmid, pop_rel, rule_score ni rule_rank | `ltr_gen_v1_g_nopop`, 257 rondas |
| G-sw08 | `lambdarank_truncation_level=60`, la mejor configuración del barrido LTR en c2 reponderado | `ltr_gen_v1_g_sw08`, 210 rondas |

En el OOF de v2 (job 2247481, `reports/ltr_gen_v2_nopop_sw08.json`), lb_v3 honest frente a M2:

| variante | lb_v3 | IC95 |
|---|---|---|
| G-sw08 | +0.039 | [+0.031, +0.046] |
| G | +0.036 | — |
| G-nopop | +0.016 | [+0.007, +0.025] |

En v2, G-nopop pierde 0.085 en c2, cuyas verdades son populares.

### Arnés v3.1

- **Evaluación:** `scripts/eval_gen_v3.py`, job 2247525, `reports/ltr_gen_v3_v31_three.json`.
- **Holdouts:** holdout_v31_s0..4, 4,225 moléculas. Las clases c1, c2′ y c3 son las de v3, así que lb_v3 se calcula sobre las mismas moléculas.
- **Fuera de muestra:** el solapamiento de las verdades c2′/c2″/c3 con las verdades de entrenamiento (v2h) es 0. c1 es in-sample (las mismas 245) y el encoder es in-sample en c2′; ambas cosas valen igual para todos los modelos.

| config | c1 | c2′ | c2″ | c3 | lb_v3 (sd) | lb_v31 (sd) | lb_v31 vs M2 [IC95] |
|---|---|---|---|---|---|---|---|
| M2 | 0.9497 | 0.3636 | 0.3610 | 0 | 0.2311 (0.004) | 0.3193 (0.007) | — |
| M2 + cola10 | 0.9497 | 0.3619 | 0.3597 | 0.0118 | 0.2376 | 0.3224 | +0.0030 [+0.0025, +0.0036] |
| G | 0.9488 | 0.3434 | 0.3418 | 0.0829 | 0.2744 (0.010) | 0.3358 (0.006) | +0.0165 [+0.0106, +0.0226] |
| **G-nopop** | 0.9365 | **0.3699** | 0.3372 | 0.0799 | **0.2781** (0.008) | **0.3416** (0.003) | **+0.0223 [+0.0141, +0.0299]** |
| G-sw08 | 0.9487 | 0.3403 | 0.3382 | 0.0799 | 0.2718 (0.010) | 0.3331 (0.007) | +0.0138 [+0.0076, +0.0197] |

**lb_v3 frente a M2:**

| variante | lb_v3 | IC95 |
|---|---|---|
| G-nopop | +0.047 | [+0.038, +0.056] |
| G | +0.043 | [+0.035, +0.052] |
| G-sw08 | +0.041 | [+0.032, +0.049] |

**Comparaciones por pares** (`reports/ltr_gen_v3_v31_three_pairwise.json`):

| comparación | lb_v31 | IC95 | lb_v3 | IC95 |
|---|---|---|---|---|
| G-nopop − G | +0.006 | [−0.001, +0.013] | +0.004 | [−0.002, +0.009] |
| G-nopop − G-sw08 | +0.0085 | [+0.002, +0.015] | +0.006 | [+0.001, +0.012] |

**G-nopop frente a G, por clase:**

| clase | diferencia | IC95 |
|---|---|---|
| c2′ | +0.026 | [+0.009, +0.044] |
| c1 | −0.012 | [−0.020, −0.006] |
| c2″ | −0.005 | n.s. |
| c3 | −0.003 | n.s. |

**Decisión: G-nopop** (`data/artifacts/ltr_gen_v1_g_nopop`).

- Es el mejor en lb_v31 y en lb_v3. Supera a G-sw08 con IC > 0 y a G por +0.006, con el IC rozando 0.
- Gana justo donde el diagnóstico dice que está el test real: el c2 impopular (c2′).
- La ventaja de G-sw08 y de G en v2 venía del c2 popular, que v3 corrige.
- c3 en v3.1: de 0 a 0.080. La verdad c3 aparece entre los generados en el 31 %.
- Proyección al LB, con la regla del arnés v3 (LB ≈ 0.250 + Δ frente a la regla; M2 ya suma +0.033): M2 ≈ 0.283 → **G-nopop ≈ 0.33**.

### Integración en `infer.py` (commit 7d68d05)

- **Cascada:** `ltr_gen → ltr_enc → ltr → rule`.
  - `select_ranker` y `setup_ranker` añaden `ltr_gen`, que necesita el encoder y el asset `ltr_gen/` (`--ltr-gen` en local).
  - El modelo `ltr_gen` lleva `.backup` (el modelo `ltr_enc`) y `.gen` (su `gen.json`, con `time_budget` y `top_n`).
  - Si `ltr_gen` no se puede cargar, se baja a `ltr_enc` con `WARNING fallback: ltr_gen ...`.
- **Por molécula:** `casmi.gen_rank.rank_molecule_gen` (`candidate_frame` → análogos → filas pool + generadas → LTR). Ante cualquier excepción del camino generado usa el orden `ltr_enc` (o la regla), sin perder la molécula.
- **Aislamiento de procesos:**
  - el padre no importa lightgbm ni torch (test `test_gen_rank_import_does_not_load_lightgbm_or_torch`);
  - `LazyLTR` carga el booster una vez por worker;
  - `OMP_NUM_THREADS=1`;
  - `--gen-budget` (por defecto el `gen.json`, 5 s) acota la generación.
- **Para el paquete de Kaggle:** copiar `data/artifacts/ltr_gen_v1_g_nopop` como `ltr_gen/` del dataset (el empaquetado no es mío).
- **Tests:** suite completa 336 en verde (2247524) + 43 de infer/gen (2247529).

### Paridad (`scripts/check_gen_parity.py`)

Compara molécula a molécula el camino dataset (filas de `ltr_data_enc_2247113` + `generated_rows` + exclusiones del arnés) con el camino de inferencia (`rank_molecule_gen`), sin presupuesto de tiempo, sobre holdout_v2h_s0 (845 moléculas):

| modelo | job | moléculas que difieren |
|---|---|---|
| G | 2247497 | 0/845 |
| G-nopop | 2247854 | 0/845 |

### Tiempo en 4 CPU / 30 GB (`jobs/casmi_c3_gen_timing.slurm`, `infer.py --local --ranker ltr`, ranker=ltr_gen)

Con G-nopop (job 2247855):

| conjunto | moléculas | tiempo | proyección a 1,200 moléculas |
|---|---|---|---|
| test visible | 400 | 672 s | 2,016 s |
| holdout_v3_s0 (1–10 espectros) | 645 | 1,445 s | **2,688 s ≈ 45 min** |

- RSS: 2.7 GB en el padre y 5.4 GB en los hijos.
- Ninguna molécula cayó al backup.
- Con G (2247498) la proyección es casi igual: 2,643 s.
- Holgura frente al límite de 7 h: ~6 h para el de novo u otras señales.

## Fase 3c — segunda fuente generada: decoder de novo (gen-S, checkpoint intermedio)

### 1. Solapamiento con las ediciones (v2h c3, n = 1,000)

`scripts/c3_denovo_overlap.py`, job 2247526, `reports/c3_denovo_overlap_gS.json`. De novo = job 2247479, fórmula estimada, beam 32, 100 estructuras.

| métrica | valor |
|---|---|
| verdad entre las ediciones (top-200) | 29.1 % |
| verdad entre los de novo | 12.4 % |
| ambas | 8.0 % |
| solo ediciones | 21.1 % |
| **solo de novo** | **4.4 %** |
| unión | 33.5 % |

En v3.1, con las fórmulas objetivo del camino generado (`scripts/c3_targets.py`, job 2247884), el de novo encuentra la verdad c3 en el 20.3 % y la unión llega a **38.8 %** (las ediciones solas, 31.4 %).

### 2. GD = G + filas de novo

- **Filas:** `gen_source=1`, `dn_lp`, mismas features enc/analog que las ediciones; NaN en las de padre y profundidad.
- **Datasets:** jobs 2247867/8. La verdad c3 está entre las filas generadas en el 33.3 % en v2.
- **OOF v2** (job 2247935, `reports/ltr_gen_v2_denovo.json`), honest:

| modelo | c3 | lb_v3 frente a M2 |
|---|---|---|
| G-nopop | 0.065 | +0.014 |
| GD-nopop | 0.087 | +0.025 [+0.015, +0.035] |

- **v3.1** (job 2247963, `reports/ltr_gen_v3_v31_denovo.json`). G-nopop2 es G-nopop reentrenado con el dataset corregido (h2_0038); GD-nopop puntúa pool + ediciones + de novo:

| config | c1 | c2′ | c2″ | c3 | lb_v3 | lb_v31 | lb_v31 vs M2 [IC95] |
|---|---|---|---|---|---|---|---|
| M2 | 0.9497 | 0.3636 | 0.3610 | 0 | 0.2311 | 0.3193 | — |
| G-nopop (integrado, `ltr_gen_v1_g_nopop`) | 0.9365 | 0.3699 | 0.3372 | 0.0799 | 0.2781 | 0.3416 | +0.0223 [+0.0141, +0.0299] |
| G-nopop2 (`ltr_gen_v2_g_nopop`) | 0.9356 | 0.3763 | 0.3372 | 0.0837 | 0.2820 | 0.3450 | +0.0257 [+0.0176, +0.0336] |
| **GD-nopop** (`ltr_gen_v2_gd_nopop`) | 0.9364 | 0.3752 | 0.3261 | **0.1107** | **0.2977** | **0.3516** | **+0.0322 [+0.0238, +0.0407]** |

**Comparaciones por pares** (`reports/ltr_gen_v3_v31_denovo_pairwise.json`):

| comparación | lb_v31 | IC95 | lb_v3 | IC95 |
|---|---|---|---|---|
| GD-nopop − G-nopop2 | +0.0065 | [+0.0017, +0.0114] | +0.016 | [+0.010, +0.022] |
| G-nopop2 − G-nopop | +0.0034 | [−0.001, +0.008] | — | — |

En GD-nopop − G-nopop2, por clase: c3 +0.027 [+0.018, +0.037] y c2″ −0.011 [−0.019, −0.004].

### 3. Tiempo y tope

`scripts/c3_denovo_gate.py`, job 2247971, `reports/c3_denovo_gate_v31.json`.

El de novo cuesta 29.6 s por molécula en un hilo. Para las 1,200 moléculas son **2.5 h en 4 CPU**, que se suman a los ~45 min de G.

**Compuerta:** usar GD solo donde se activa y G-nopop2 en el resto.

| compuerta | % de moléculas | % de c3 | lb_v31 vs G-nopop2 [IC95] | c3 | horas de novo |
|---|---|---|---|---|---|
| todas | 100 % | 100 % | +0.0065 [+0.0020, +0.0115] | 0.111 | 2.46 |
| **lib_cos_max < 0.5** | **45 %** | **69 %** | **+0.0057 [+0.0017, +0.0099]** | 0.103 | **1.11** |
| lib_cos_max < 0.7 | 59 % | 81 % | +0.0052 | 0.104 | 1.46 |
| nb_mcos_max < 0.8 | 33 % | 47 % | +0.0014 (n.s.) | 0.087 | 0.82 |

**Por posición lp:** de la verdad c3 que encuentra el de novo, el 89 % está entre sus primeras 25 estructuras (18.1 % de 20.3 %).

**Propuesta:**
- Activar el de novo solo cuando `lib_cos_max < 0.5`, es decir, sin coincidencia espectral de librería. Conserva el 88 % de la ganancia y cuesta ~1.1 h.
- Con eso, el total de Kaggle queda en ~2 h, frente al límite de 7 h.
- Bajar `n_return` a 25 casi no pierde aciertos. El tiempo lo manda el beam: medir beam 16 cuando salga el checkpoint final de gen-L, que debería rendir más.
- Hacen falta dos modelos en el dataset de Kaggle: `ltr_gen` (G-nopop2) para las moléculas sin compuerta y `ltr_gen_dn` (GD-nopop) para las que la pasan.
- La integración del de novo en `infer.py` (torch en un subproceso, como el encoder) **no está hecha**; sería el siguiente paso.

**Recomendación inmediata para la submission:** `ltr_gen_v2_g_nopop` (G-nopop2) sustituye a `ltr_gen_v1_g_nopop`. Es la misma configuración, entrenada con el dataset corregido, y da +0.003 en lb_v31 (n.s.). Antes de enviarlo hay que repetir la paridad con ese modelo; `infer.py` no cambia. El de novo queda para cuando esté gen-L.

## Fase 3d — fragmentos y de novo en `infer.py`; gen-S frente a gen-L (2026-11-23)

### Etapa de fragmentos (commit a714998)

**Mecanismo.** `casmi.gen_rank.score_order` no depende del modelo:
- Si el dir del modelo trae `frag.json`, aplica topn_ranker (`<dir>/topn_ranker`) → `FragScorer` (uno por proceso) sobre el top-N → `add_frag_relative` → modelo.
- Si el paso de fragmentos falla, usa el orden del topn_ranker.
- Sin `frag.json`, usa el modelo tal cual.

Funciona igual para G con pop + frag que para G-nopop + frag.

**Entorno.** `infer.py` fija un `NUMBA_CACHE_DIR` escribible antes de cualquier import: `/kaggle/working/numba_cache`, o un directorio temporal si no se puede. numba ya estaba en Kaggle: lo usa `casmi/analogs.py` desde la fase 2.

**Paridad** con `ltr_gen_frag_v1_top100` sobre v2h_s0 (job 2248041):
- ranking: 0/845 moléculas difieren;
- features de fragmentos frente a las de entrenamiento (`runs/2247968/frag`): diferencia máxima 9.5e-7 (float32).

**Timing** en 4 CPU (job 2248042), frente a 2,688 s sin frag:

| conjunto | moléculas | tiempo | proyección a 1,200 moléculas |
|---|---|---|---|
| test visible | 400 | 583 s | — |
| v3_s0 | 645 | 1,470 s | 2,734 s |

### De novo (GD) en tres etapas (commits 233cef4, 7081e11)

| etapa | dónde corre | qué hace |
|---|---|---|
| A | workers | orden del modelo `ltr_gen` (con frag si lo trae). Si la molécula pasa la compuerta (`lib_cos_max < gate`), guarda un payload: pool + filas de edición, head y fórmulas objetivo |
| B | subproceso `scripts/denovo_infer.py` (torch nunca entra al padre) | decodifica las fórmulas de las moléculas con compuerta, con presupuesto total `budget_s` |
| C | workers | `append_denovo` + `score_order` con el modelo GD; si ese dir trae `frag.json`, también compone con frag |

**Respaldos:**
- una molécula sin candidatos, o con fallo en C, conserva el orden de A;
- si B falla o se agota el tiempo, todas conservan el orden de A.

**Configuración:**
- `denovo.json` en el dir del modelo GD: `gate_lib_cos`, `beam`, `n_return`, `budget_s`, `top_n`;
- desde la línea de comandos: `--denovo-budget` y `--denovo-gate`.

**Paridad** del camino GD (etapas A + C frente al dataset de entrenamiento, filas de novo de gen-S, job 2248072): 0/845.

### gen-S frente a gen-L

**Recall de la verdad** entre los candidatos de novo de v3.1 (n_return 25, mismas fórmulas objetivo; `reports/c3_denovo_recall_v31*.json`):

| decoder | c3 | c2′ | c2″ | c1 | s/mol (1 hilo) |
|---|---|---|---|---|---|
| gen-S, beam 32 | 0.137 | 0.055 | 0.034 | 0.261 | 7.2 |
| **gen-L, beam 16** | **0.168** | 0.063 | 0.056 | 0.338 | 10.9 |
| gen-L, beam 32 | 0.138 | 0.057 | 0.054 | 0.256 | 12.8 |

**GD reentrenado con cada decoder**, con las filas de denovo_infer en v2h, comparado en v3.1 con la compuerta `lib_cos_max < 0.5` (`reports/c3_denovo_gate_v31_g{S,L}.json`):

| GD | lb_v31 vs su G-nopop [IC95] | c3 | de novo h (1,200 mol, 4 CPU, yuca) |
|---|---|---|---|
| **gen-S** (`ltr_gen_v3_gd_nopop`) | **+0.0056 [+0.0013, +0.0100]** | 0.099 | 0.27 |
| gen-L (`ltr_gen_v4_gd_nopop`) | +0.0016 [−0.0036, +0.0070] | 0.101 | 0.41 |

Sin compuerta: gen-S +0.0077 [+0.003, +0.013]; gen-L −0.0004, porque pierde 0.017 en c2′.

**Decisión: gen-S, beam 32, n_return 25.** gen-L encuentra más verdades, pero su GD no gana en lb_v31 y cuesta un 50 % más de tiempo.

### Timing de GD en 4 CPU

**Compuerta en real.** Sin las exclusiones del arnés, la compuerta casi no se activa en consultas cuya estructura tiene espectros en la librería:
- test visible: 0/400 (es una copia de enveda-180);
- holdout_v3_s0: 44/645.

En el oculto, c2/c3 no tienen espectros públicos, así que la fracción con compuerta debería parecerse a la del arnés: 45–60 %.

**Cota superior: de novo en todas las moléculas** (`--denovo-gate 1.01`):

| decoder | job | conjunto | total | etapa B | proyección a 1,200 moléculas |
|---|---|---|---|---|---|
| gen-S | 2248097 | v3_s0 | 2,238 s | 670 s | **4,163 s** |
| gen-S | 2248097 | test visible | 865 s | — | 2,595 s |
| gen-L | 2248094 | v3_s0 | 2,707 s | 1,150 s | 5,036 s |

Con gen-S, la proyección de 4,163 s se compara con 2,734 s sin de novo, y la etapa C suma 137 s. Con una compuerta al 50 %: ~3,450 s.

**Factor Kaggle/yuca.** El kernel v6 midió ~6.5× (`reports/fase3_fragscore.md`). Aplicado aquí:
- G + frag: ≈ 5 h en Kaggle;
- el de novo con compuerta añade ≈ 1.3 h, que `budget_s` acota.

Recomiendo `budget_s` = 3,600 en Kaggle; si se agota, las moléculas restantes conservan el orden de A.

### Assets (nombres de dir para el stage script)

| dir en el dataset | contenido | origen |
|---|---|---|
| `ltr_gen/` | modelo de la etapa A (con frag) | `data/artifacts/ltr_gen_frag_v1_top100` |
| `ltr_gen_dn/` | modelo GD + `denovo.json` | `ltr_gen_frag_v2_gd_top100` del otro agente, cuando esté, más el `denovo.json` de `ltr_gen_v3_gd_nopop` |
| `generator/` | decoder gen-S | `data/artifacts/generator_gS` (= `runs/2247479/model`, 91 MB) |

**No combinar `ltr_gen/` con frag con un `ltr_gen_dn/` sin frag.** En las moléculas con compuerta, el GD sin frag sustituiría el orden con frag y perdería la ganancia de fragmentos (+0.04). Hasta que exista GD-frag hay que empaquetar solo `ltr_gen/`: sin `ltr_gen_dn/` ni `generator/`, la etapa de novo se apaga sola con un aviso.
