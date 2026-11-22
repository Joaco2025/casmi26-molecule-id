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
