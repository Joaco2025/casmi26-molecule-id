# MIST 4M-aug en los pares verdad-contra-líder (vía propia, 2026-12-02)

Pregunta: ¿la huella que predice MIST 4M-aug (Zenodo 23303289, candidato n.º 1 de
`research/recursos_externos_candidatos_2026-12-02.md`) distingue la verdad de su líder mejor que nuestras señales?
Solo medición, en CPU. Nada entra a producción, kernel ni assets.

## Diseño y corte (fijados antes de medir)

- **Pares:** los mismos 388 del corte A de `judge_hard_negatives_2026-12-01.md`
  (`runs/judge_pairs_s02_2251664b/pairs.parquet`; ens4 fuera de fold `runs/2251291/oof_D.parquet`, verdad en 2–25,
  v31:c2p 217 + v2h:c2 171, semillas 0–2). Referencias en esos pares: J512 0.508, ICEBERG 0.683 (en los 120 que cubre).
- **Puntuación:** para cada espectro de la molécula (exports `runs/2251282/topn` v3.1 y `runs/2251286/topn` v2h), MIST
  predice una huella Morgan r2 de 4096 bits a partir de la consulta y de la fórmula del candidato. Puntuación del
  candidato = media sobre los espectros del **coseno** entre la huella predicha (probabilidades) y la huella real del
  candidato (principal; MIST se entrena con pérdida coseno). Tanimoto continuo: informativo. La verdad y el líder se
  puntúan cada uno con su propia fórmula (359 de 388 pares comparten fórmula).
- **Corte:** pasa si MISTA ≥ 0.60 en los pares cubiertos por ICEBERG **y** ≥ 0.55 en los no cubiertos (las dos clases
  juntas). Informativo: `noaug` (MISTN), por modo y aducto. s3–4 no se mira.
- **Control de integración (obligatorio):** `perm` baraja las intensidades entre los picos de cada espectro; `swap` le
  da a cada molécula los espectros de otra (misma fórmula del candidato en la fila CLS). Deben cambiar la huella y bajar
  el acierto.

## Lo que se construyó

- Descarga (job 2251813, TLS verificado, md5 contra Zenodo): `data/external/mist_23303289/` con `mist_msg_aug.ckpt`,
  `mist_msg_noaug.ckpt`, `msg_compact.tar.gz` y el código `MIST-48e339b.tar.gz` (sin extraer en Lustre; sha256 en
  `SHA256SUMS` y en `data/external/SOURCES.md`).
- `scripts/mist_pairs.py` (tests `tests/test_mist_pairs.py`: rojo 2251822, verde 2251826, 11 tests): puerto del
  featurizador de consultas de MIST (`merge_ms_spectrum` + `assign_subformulae` + `PeakFormula.featurize`: picos
  ≤ precursor + 1, raíz de la intensidad normalizada, top 60 > 0.001, subfórmulas de la fórmula neutra a 20 ppm, los 10
  asignados más intensos + fila CLS). Los tests reproducen los dos ejemplos del propio repo de MIST
  (`tests/test_canonical_datasets.py`). Los aductos de modo negativo no existen en el vocabulario de MIST: esos
  espectros se saltan; [M+NH4]+ → `[M+H3N+H]+`, [M-2H2O+H]+ → `[M-H4O2+H]+`.
- Job de medición 2252303 (`jobs/casmi_mist_pairs.slurm`, 16 CPU): código y cachés extraídos en el disco local del
  nodo; h5py no está en `.venv` y MIST solo lo usa para su lector HDF5, así que un módulo `h5py` de una línea en disco
  local permite importar `mist.data.featurizers` para la paridad. Salida: `runs/2252303/mist/{pairs_mist.parquet,report.json}`;
  copia del informe en `reports/lessons/mist_pairs_s02_2252303.json`.

## Comprobaciones de integración

| comprobación | resultado |
|---|---|
| Paridad del featurizador contra las funciones de MIST, en cada espectro de consulta | 845/845 idénticos |
| Cordura de los pesos en el test de MSG (512 filas de `msg_compact`, coseno huella predicha vs. real) | aug **0.729** (paso 430,965); noaug 0.374 (paso 30,000) |
| Fragmentos asignados por espectro (de 10 posibles) | 7.38 de media |
| `perm`: coseno entre huella original y barajada | media 0.860, mediana 0.932: la huella cambia |
| `swap`: coseno entre huella original y la de otra molécula | media 0.649, mediana 0.652: cambia mucho |
| Acierto con los controles (todos los pares puntuados) | original 0.488 → `perm` 0.399 → `swap` 0.329 |

La integración no es insensible a la entrada (no repite el bug de otro equipo). **Desviación:** los controles bajan el
acierto **por debajo** de 0.50 (≈ 0.33), no a ~0.50. Lectura (no verificada): una huella que no depende del espectro
correcto mide solo la «tipicidad» del candidato, y el líder, elegido por un ranker con priors de popularidad, es más
típico que la verdad. Es decir, en estos pares el azar informado no es 0.50 sino ~0.33; `noaug` (0.335) está en ese
mismo nivel.

## Corte A — NO PASA

Proporción de pares con la verdad estrictamente por encima del líder; IC95 bootstrap por par (`n` puntuados entre
paréntesis cuando difiere).

| clase | cobertura ICEBERG | n | **MISTA (coseno)** | MISTA Tanimoto | MISTN (noaug) | `perm` | `swap` | ICEBERG |
|---|---|---|---|---|---|---|---|---|
| **las dos (corte)** | sí | 120 | **0.583 [0.492, 0.675]** | 0.592 | 0.367 | 0.525 | 0.308 (104) | 0.683 |
| **las dos (corte)** | no | 268 (226) | **0.438 [0.376, 0.504]** | 0.434 | 0.319 | 0.332 | 0.339 (242) | — |
| las dos | todas | 388 (346) | 0.488 [0.436, 0.538] | 0.488 | 0.335 | 0.399 | 0.329 | 0.683 (120) |
| v31:c2p | sí / no | 57 / 160 (140) | 0.544 / 0.479 | 0.561 / 0.464 | 0.439 / 0.293 | | | 0.667 |
| v2h:c2 | sí / no | 63 / 108 (86) | 0.619 / 0.372 | 0.619 / 0.384 | 0.302 / 0.360 | | | 0.698 |

0.583 < 0.60 en los cubiertos y 0.438 < 0.55 en los no cubiertos: falla las dos mitades. Por debajo de ICEBERG
donde los dos cubren (0.583 frente a 0.683).

### Por modo y aducto (informativo, todas las coberturas)

| estrato | n (puntuados) | MISTA | MISTN | ICEBERG |
|---|---|---|---|---|
| solo positivo | 238 | 0.454 | 0.303 | 0.704 (71) |
| positivo + negativo | 109 (108) | 0.565 | 0.407 | 0.653 (49) |
| solo negativo | 41 (0) | sin cobertura | — | — |
| solo [M+H]+ | 131 | 0.435 | 0.282 | 0.667 (24) |
| [M+H]+ y [M+Na]+ | 54 | 0.593 | 0.370 | 0.774 (31) |
| [M+H]+ y [M-H]- | 43 | 0.558 | 0.326 | 0.640 (25) |
| solo [M+NH4]+ | 20 | 0.150 | 0.200 | — |
| verdad presente en MSG (train/val/test) | 208 (207) | 0.556 | 0.338 | 0.742 (89) |
| verdad ausente de MSG | 180 (139) | 0.388 | 0.331 | 0.516 (31) |

- Donde MIST tiene más contexto (varios espectros, [M+Na]+) se acerca a 0.59–0.60; en [M+H]+ suelto, el caso más
  común, 0.435; en [M+NH4]+ se equivoca casi siempre (creo que queda fuera de su entrenamiento, porque MSG solo trae [M+H]+ y
  [M+Na]+, pero eso es de memoria y no lo verifiqué).
- **Sesgo a favor:** 208 de 388 verdades están en MassSpecGym (el entrenamiento de MIST); ahí MISTA llega a 0.556 y,
  sin ellas, 0.388. El número del corte está, si acaso, inflado; no cambia el veredicto.

## Coste de inferencia (medido, CPU, 16 hilos, nodo amdcpu-hpc-22)

- Featurizar: 2,515 entradas en 4.0 s (~1.6 ms por espectro y fórmula).
- MIST: 1.55 ms por espectro (aug y noaug iguales; 72 M de parámetros). Carga del checkpoint: segundos.
- El job entero, 26 s. En Kaggle sería barato; no es el problema.

## Decisión

**Cerrada.** Falla el corte en las dos mitades (0.583 < 0.60; 0.438 < 0.55). No se abren variantes (otra puntuación,
otra fórmula, quitar [M+NH4]+, fusión con ICEBERG) ni se integra nada. s3–4 no se miró.

Lo único que queda como dato para el futuro: frente al azar informado de estos pares (~0.33, controles y `noaug`),
MISTA sube unos +0.15, así que lleva **algo** de señal de espectro; pero no la suficiente para el corte fijado, y
ICEBERG la supera donde los dos cubren. Con esto, de la lista corta de recursos externos queda FIORA (lo mide otra
sesión).

## Jobs

| job | qué |
|---|---|
| 2251813 | descarga de los ckpts, `msg_compact` y el código (md5 + sha256); volcado del código fuente a `runs/2251813/mist_src_dump.txt` |
| 2251815 | esquemas de `spectra.parquet` / `pairs.parquet` |
| 2251822 / 2251826 | tests en rojo / en verde |
| 2252303 | paridad, cordura MSG, controles y corte A (26 s; esperó ~6 h en cola) |
