# Tier virtual + ICEBERG como juez (2026-12-01)

**Veredicto: no candidato.** ICEBERG sobre las mejores filas del tier no convierte el recall de c3 en MRR.

- Lo que añade ICEBERG a la mejor regla, pareado contra la misma regla con el ICEBERG del tier tapado:
  s0–2 **−0.0000 [−0.0005, +0.0005]**, s3–4 +0.0002 [−0.0004, +0.0008].
- Causa principal: **cobertura**. Solo 1 de cada 3 verdades c3 alcanzables tiene puntuación ICEBERG
  (0.14 → 0.045 en v3.1; 0.145 → 0.047 en v2h). Las c3 son sobre todo de modo negativo, y el checkpoint de
  MassSpecGym no los puntúa.
- Techo con ICEBERG: verdad puntuada del tier puesta en el puesto 2 → v3.2 +0.0026 [+0.0019, +0.0033].
  Ese es el máximo posible de esta vía, antes de ruido.
- Lado positivo (no es ICEBERG): un modelo pequeño de cabeza sobre lista ∪ tier, **solo con features del ranker**,
  da v3.2 +0.0017 [+0.0010, +0.0024] (s3–4 +0.0021 [+0.0009, +0.0035]), sin tocar c1 ni c2 popular.
  Es apenas más que la puerta de noviembre (+0.0013) y está por debajo del umbral de ruido de reentreno (~0.003).
  No se construyó nada más.

Solo medición. No se tocó inferencia, assets ni kernels. Nada de Kaggle.

## 1. Qué se hizo

| paso | job | detalle |
|---|---|---|
| unión export + tier, puntuada fuera de fold | 2251454 (prep) | modelos de pliegue `runs/vtier_fold_models_p1`; paridad con `runs/2250563/oof.parquet`: **max \|Δ\| 0.0** |
| ICEBERG, filas del tier v3.1 | 2251458 | top 50 por score del ranker (su); 204,862 filas, 323,395 predicciones, 71 min en 64 CPU |
| ICEBERG, filas del tier v2h | 2251460 | 206,423 filas, 331,400 predicciones, 71 min en 64 CPU |
| medición, N = 30 (principal) | 2251493 | `virtual_tier_iceberg_2251493.json` |
| medición, N = 50 (control) | 2251495 | `virtual_tier_iceberg_2251495.json`; mismas elecciones, mismas cifras ±0.0001 |
| tests | 2251450 (rojo), 2251452 y 2251496 (suite completa) | 812 passed, 1 xfailed |

- Código: `scripts/vtier_iceberg.py` (`prep`, `eval`), `tests/test_vtier_iceberg.py`, `jobs/casmi_vtier_iceberg.slurm`.
- ICEBERG con el job y el script existentes (`jobs/casmi_iceberg_score.slurm`, `scripts/iceberg_score.py`), mismos
  checkpoints MassSpecGym que la lista del 0.366.
- **La lista del 0.366 se reconstruyó** con el código de `head_stage_oof.py` (fusión + cabeza v1 `ice_only`, `reorder`,
  umbral 1.4591). Coincide con `rr:ice_only|reorder_r0.020` de `runs/head_stage_oof/rr_v2.parquet` en **8,450 / 8,450**.

### Por qué N = 30 (y se puntuó hasta 50)

Recall de la verdad c3 entre las N mejores filas honestas del tier, por score del ranker (`prep.json`):

| N | 1 | 5 | 10 | 20 | **30** | 50 | 100 |
|---|---|---|---|---|---|---|---|
| v3.1 c3 | 0.066 | 0.093 | 0.108 | 0.125 | **0.140** | 0.159 | 0.174 |
| v2h c3 | 0.070 | 0.105 | 0.117 | 0.139 | **0.145** | 0.155 | 0.175 |
| filas (las dos variantes) | 8,383 | 41,795 | 83,407 | 166,176 | 248,434 | 411,285 | 807,596 |

- N = 30 retiene el 88–94 % del recall de N = 50 con el 60 % de las filas.
- Puntuar 50 costaba ~2.4 h de CPU de reloj en total, así que se puntuó 50 y se midió con 30 y 50. No cambia nada.

## 2. Cobertura y poder de ICEBERG

| clase | moléculas con alguna fila del tier puntuada | verdad entre las N = 30 | … y puntuada por ICEBERG |
|---|---|---|---|
| v3.1 c3 | 0.35 | 0.140 | **0.047** |
| v2h c3 | 0.34 | 0.145 | **0.045** |
| v2h c2 popular | 0.40 | — | — |
| c2′ (v3.1 c2p) | 0.24 | — | — |
| c1, c2b, c2″ | 0.83–0.94 | — | — |

- Filas del tier con puntuación: 62 %.
- **Poder dentro del tier**, en las moléculas c3 con la verdad entre las 30 (n = 140 / 145): la verdad queda primera
  - por el ranker: 47 % / 48 %;
  - por ICEBERG: 41 % / 48 %;
  - por ranker + ICEBERG: 50 % / 50 %.
- La ICEBERG de la verdad supera a la del líder de la lista solo en el 24 % / 25 % de esas moléculas.

ICEBERG casi no mejora el orden dentro del tier, y apenas llega a las verdades.

## 3. Reglas (Δ contra la lista del 0.366; elegidas solo en s0–2, confirmadas en s3–4)

Criterio de elección: máximo Δ v3.2 en s0–2 sin ninguna clase guarda (c1 v3.1, c1 v2h, c2 popular) con Δ puntual < 0.

| familia | regla elegida en s0–2 | s0–2 | **s3–4** | todas |
|---|---|---|---|---|
| (a) insertar en el puesto 2/3 si z(ICEBERG) ≥ t | ninguna cumple sin puerta (todas bajan c2 popular o c1) | — | — | — |
| (a′) igual, solo dentro de la puerta | puesto 2, λ 0.5, t 1.5 | +0.0004 | **−0.0000 [−0.0001, −0.0000]** | +0.0002 |
| (b) liderato dentro de la puerta | λ 1, margen 0 | +0.0015 | +0.0009 [−0.0000, +0.0021] | +0.0013 [+0.0005, +0.0020] |
| (b′) liderato, si no, puesto 2 con z ≥ 2 | λ 0.5, margen 0 | +0.0014 | +0.0012 [+0.0001, +0.0025] | +0.0013 [+0.0006, +0.0020] |
| (c) modelo de cabeza, todas las features | tasa 0.5 %, margen 4, 1 fila del tier | +0.0014 | **+0.0029 [+0.0014, +0.0046]** | +0.0020 [+0.0012, +0.0028] |
| (c) igual, solo dentro de la puerta | tasa 5 %, margen 0.5, 2 filas | +0.0016 | +0.0011 [+0.0001, +0.0022] | +0.0014 [+0.0006, +0.0021] |
| (c) control: sin features de molécula y **sin ICEBERG en el tier** | tasa 0.5 %, margen 4, 1 fila | +0.0013 | +0.0021 [+0.0009, +0.0035] | +0.0017 [+0.0010, +0.0024] |
| oráculo: verdad del tier (N = 30) en el puesto 1 | — | | +0.0165 [+0.0129, +0.0203] | +0.0154 |
| oráculo: en el puesto 2 | — | | +0.0083 [+0.0064, +0.0101] | +0.0077 |
| oráculo: en el puesto 2, solo si ICEBERG la puntuó | — | | +0.0026 [+0.0015, +0.0038] | +0.0026 |

- La puerta es la confirmada en noviembre: sin COCONUT en el top 5 y z12 < 1.5. Se activa en el 0.4 % de c1,
  el 3 % de c2 popular, el ~20 % de c3 y el ~60 % de c2b / c2″.
- **Sin ICEBERG, (b) ya daba lo mismo:** la misma regla con el ICEBERG del tier vacío (corrida de humo 2251462) da
  s0–2 +0.0011, s3–4 +0.0009, todas +0.0010.
- **(c) con λ libre** (sin elección): con la tasa de cambio del 2 % llega a s3–4 +0.0054, pero con c2 popular
  −0.0031 [−0.0064, −0.0009] y c1 −0.0007. Por eso no se elige.

### Lo que aporta ICEBERG (mismo modelo y regla, ICEBERG del tier tapado; Δ pareada)

| regla | s0–2 | s3–4 |
|---|---|---|
| (c) todas las features | −0.0000 [−0.0005, +0.0005] | +0.0002 [−0.0004, +0.0008] |
| (c) sin features de molécula | −0.0001 [−0.0006, +0.0004] | +0.0007 [+0.0001, +0.0014] |
| (c) en la puerta | +0.0004 [+0.0000, +0.0009] | −0.0000 [−0.0001, +0.0000] |
| (c) en la puerta, sin features de molécula | +0.0004 [+0.0000, +0.0010] | −0.0000 [−0.0001, +0.0000] |

Las dos mitades no coinciden en ningún caso: ICEBERG no añade nada medible.

## 4. Guardas (regla (c) elegida, todas las features)

| clase | s3–4 Δ [IC95] | todas Δ [IC95] | cambios de líder | líderes correctos perdidos | verdades subidas al 1 | verdades nuevas en el top 25 | verdades que bajan |
|---|---|---|---|---|---|---|---|
| v3.1 c1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| v2h c1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| c2 popular | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| c2b | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| c2′ | 0 | −0.0002 [−0.0004, −0.0000] | 3 | 0 | 0 | 0 | 4 |
| c2″ | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| v3.1 c3 | +0.0264 [+0.0129, +0.0418] | +0.0185 [+0.0112, +0.0260] | 20 | 0 | 15 | 34 | 0 |
| v2h c3 | +0.0105 [+0.0036, +0.0198] | +0.0146 [+0.0082, +0.0216] | 17 | 0 | 11 | 34 | 0 |

- Contadores: todas las semillas.
- En total, 0 líderes correctos perdidos frente a 26 verdades subidas al puesto 1. Ninguna verdad sale del top 25.
- **Aviso (heredado del informe de noviembre):** en el arnés todas las verdades c2/c3 son de COCONUT. Que c1 y
  c2 popular no se muevan es en parte por construcción. c2″ (0) es la única señal honesta de ese caso.
- La s3–4 de (c), +0.0029, es el doble de la s0–2, +0.0014. Lo esperable es la cifra de todas las semillas,
  +0.0020. Eso queda por debajo de la regla de ruido de reentreno de §13 (~0.003 en v3.2).

## 5. Coste si se llevara al kernel

No se recomienda llevarlo. Como referencia:

- **Tier en Kaggle:** dataset nuevo de ~0.7 GB, más la generación de filas por molécula (§«Qué necesitaría la inferencia»
  de `virtual_tier_retrain_2026-11-29.md`). Son ~0.3–1 s por molécula más un segundo `predict`.
- **ICEBERG sobre 30 filas más por molécula:** en yuca, 0.80–0.82 s de CPU por predicción, lo mismo que la lista.
  Sería ~60 % más de la etapa ICEBERG actual (top 50 de la lista). En el visible eso son ~+700 s de reloj en yuca (30 CPU; la lista tardó 1,136 s);
  en la GPU de Kaggle, proporcional.
- **Modelo de cabeza nuevo:** despreciable (segundos).
- Lo que sí valdría la pena llevar, si se hiciera algo, es la regla (c) **sin ICEBERG**: se ahorra todo el coste de
  ICEBERG del tier y rinde igual.

## 6. Desvíos y límites

- **ICEBERG en CPU, no en GPU.** Es la ruta probada en yuca, con la misma paridad que las puntuaciones de la lista.
  Las GPUs de yuca son MI210 (ROCm) y el venv de ms-pred no se ha probado ahí. Coste: 2 jobs × 64 CPU × 71 min
  ≈ 147 h de CPU, sin recorte de clases.
- **La rejilla de (c) se amplió tras la primera corrida** (2251468/2251470, movidos a `_to_delete/`). Se añadieron
  márgenes 3 y 4, la variante con puerta y los controles. La elección se sigue haciendo solo en s0–2. Aun así, se
  añadieron opciones después de ver s3–4 de la primera rejilla. Eso pesa contra el +0.0029 de s3–4, no contra el
  veredicto sobre ICEBERG.
- **Humo** (2251462, ICEBERG del tier vacío): salida en `runs/vti_smoke_2026-12-01/`, fuera de git.
- Los checkpoints de ICEBERG (MassSpecGym) pueden haber visto verdades del arnés. Es la misma salvedad que tienen la
  fusión y la cabeza del 0.366.
- Archivos grandes fuera de git: `runs/2251454/vti/` (80 MB), `runs/2251458/iceberg`, `runs/2251460/iceberg`,
  `runs/2251493/rr.parquet` y `runs/2251495/rr.parquet` (rr por molécula de cada regla).
