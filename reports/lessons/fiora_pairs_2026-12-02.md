# FIORA OS v1.0.0 en los pares verdad-contra-líder (corte A, vía propia, 2026-12-02)

Pregunta: ¿el espectro que simula FIORA a partir de la estructura distingue la verdad del líder en los pares del
corte A? Experimento barato, solo CPU, con el corte fijado antes de mirar. Solo medición: nada de kernel, assets ni
producción. Candidato n.º 2 de `research/recursos_externos_candidatos_2026-12-02.md`.

## Recurso y legalidad (verificado hoy antes de descargar)

- **Datos de entrenamiento:** `fiora_OS_v1.0.0_params.json` dice «open-source FIORA model … trained on the MSnLib
  v7»; solo HCD; precursores [M+H]+, [M-H]-, [M]+, [M]-
  (https://raw.githubusercontent.com/BAMeScience/fiora/main/fiora/resources/models/fiora_OS_v1.0.0_params.json).
  MSnLib v7 = Zenodo 16984129 (https://zenodo.org/records/16984129): **CC BY 4.0**, medido por el IOCB de Praga
  (laboratorio Pluskal) en un Orbitrap ID-X con librerías comerciales de compuestos. La página no menciona NIST. El
  paper usa NIST17 solo como conjunto de prueba, y eso es otro modelo.
- **Licencia:** MIT (LICENSE del repo; https://github.com/BAMeScience/fiora). El código de entrenamiento es público
  en el mismo repo (`fiora-train`).
- **Host:** «Models trained only on public libraries … e.g. … FIORA-OS: allowed?» → «correct, allowed» (hilo
  751373, 2026-10-22).
- **Descarga** (job 2251814): https://codeload.github.com/BAMeScience/fiora/tar.gz/e19ef82c9a6cb9dbac92bce23e914008f1aeb44e
  → `data/external/fiora_20261202/fiora-e19ef82.tar.gz`, 164,863,058 bytes, sha256
  `d5259518eddce463f13d5909fd2bb36dce14c225952729a1455b54892283f72e`. Pesos dentro del paquete:
  `fiora_OS_v1.0.0.pt` sha256 `27380712…07443a0`. Registrado en `data/external/SOURCES.md`.
- **Entorno:** el tarball se extrae en el `/scratch` local del nodo; las dependencias puras (torch_geometric 2.6.1,
  lightning-fabric 2.6.1, torchmetrics 1.8.1, spectrum_utils 0.4.2, …) se instalan con `pip --no-deps --target`
  también en `/scratch`, con TLS verificado. Se usa torch 2.8 (CPU) de `pydeps` y numpy/pandas/rdkit del `.venv`. En
  Lustre solo quedan el tarball y unos pocos archivos de `runs/` (cuota de archivos al 98.7 %).
- **Prueba de humo** (2251817): el ejemplo del README da 10 espectros en 0.8 s, con m/z negativos correctos (por
  ejemplo, 175.039 para la 4-metilumbeliferona [M-H]-).

## Diseño y corte (fijados antes de ver ningún resultado)

- **Pares:** los 388 del corte A (`runs/judge_pairs_s02_2251664b/pairs.parquet`; v31:c2p 217, v2h:c2 171; s0–2).
  Referencias en los mismos pares: J512 0.508 e ICEBERG 0.683 (n = 120).
- **Puntuación** (`scripts/fiora_pairs.py`, como `iceberg_score.py`):
  - Se usan solo los espectros de consulta cuyo aducto modela FIORA OS ([M+H]+, [M-H]-, [M]+, [M]-) y que tienen
    energía de colisión (eV, redondeada; instrumento HCD).
  - FIORA predice cada lado en cada energía con su propio pipeline de CLI (`build_metabolites` + `simulate_all`,
    min_prob 0.001).
  - Se suman las energías de un espectro, cada predicción normalizada a su máximo. Se hace el binning a 0.1 Da y se
    quitan los picos ≥ precursor − 1.
  - Se calcula la similitud de entropía (métrica principal) y el coseno sqrt, y se promedian sobre los espectros de la
    molécula.
  - Los pares sin espectro modelable quedan fuera.
- **Corte:** pasa si la entropía da **≥ 0.60 en los pares que también cubre ICEBERG Y ≥ 0.55 en los que ICEBERG no
  cubre**.
- **Informativo:** coseno, por modo, cobertura, concordancia con ICEBERG, suma de z ICEBERG + FIORA y control de
  integración por intercambio de espectros. s3–4 no se mira.

## Resultados (job 2251825 predicción, 2252304 medición; `fiora_pairs_s02.json`)

**Cobertura:**
- FIORA puntúa los dos lados en **143 / 388 pares (36.9 %)**: 112 de los 120 que cubre ICEBERG y 31 de los 268 que no
  cubre. El resto no tiene ningún espectro [M+H]+/[M-H]- con energía de colisión.
- 0 errores de FIORA; los 388 pares tienen espectros en los exports.

**Control de integración** (espectros observados intercambiados entre pares, desarreglo con semilla 0; n = 143):
- La verdad gana el 0.484 de los pares no empatados (entropía; 13 % de empates). Con coseno, 0.446 (55 % de
  empates).
- La puntuación depende del espectro de la propia molécula: sin él, el acierto vuelve a ~0.50.

| estrato | n pares | **FIORA entropía** | FIORA coseno | ICEBERG (ref.) |
|---|---|---|---|---|
| **cubiertos por ICEBERG (corte ≥ 0.60)** | 112 | **0.652 [0.554, 0.732]** | 0.518 | 0.683 (n 120) |
| **no cubiertos por ICEBERG (corte ≥ 0.55)** | 31 | **0.677 [0.516, 0.839]** | 0.645 | — |
| todos los puntuados | 143 | 0.657 [0.580, 0.741] | 0.545 | — |
| v2h:c2 (cubiertos / no) | 62 / 17 | 0.677 / 0.647 | 0.581 / 0.588 | 0.698 |
| v31:c2p (cubiertos / no) | 50 / 14 | 0.620 / 0.714 | 0.440 / 0.714 | 0.667 |
| solo positivo | 74 | 0.581 [0.473, 0.689] | 0.405 | 0.693 (n 75) |
| solo negativo | 30 | 0.733 [0.567, 0.867] | 0.700 | — (n 1) |
| ambos modos | 39 | 0.744 [0.590, 0.872] | 0.692 | 0.676 (n 37) |

**Concordancia con ICEBERG** (112 pares con las dos señales):

| ICEBERG \ FIORA | FIORA acierta | FIORA falla |
|---|---|---|
| ICEBERG acierta | 52 | 25 |
| ICEBERG falla | 21 | 14 |

- phi = 0.07: los aciertos son casi independientes. La correlación de Spearman entre las diferencias verdad − líder
  es 0.31.
- Donde ICEBERG falla (n = 35), FIORA acierta el 60 %.
- **Suma de z ICEBERG + FIORA: 0.661 frente a 0.688 de ICEBERG solo en los mismos 112 pares.** Sumarlos no mejora a
  ICEBERG.

**Tiempo** (CPU, 1 hilo por proceso):
- Mediana de 0.099 s por estructura y media de 0.124 s, con 2.37 condiciones (modo × energía) por estructura.
  0.052 s por predicción; p95 0.31 s por estructura.
- Para ~3,600 moléculas × 10 candidatos (36k estructuras) serían ~4,500 s de CPU, unos **~1,100 s en las 4 CPU de
  Kaggle: no cabe en los ~700 s**.
- En T4 no se midió. Parte del coste es la fragmentación con RDKit, en CPU, que la GPU no acelera.

## Veredicto pre-registrado: **PASA** (0.652 ≥ 0.60 y 0.677 ≥ 0.55)

## Diagnóstico posterior (no es una variante): ¿FIORA vio la verdad al entrenar?

FIORA OS se entrenó con MSnLib, y en el train de la competencia `pluskal_ms2` es la librería Orbitrap del laboratorio
Pluskal, presumiblemente MSnLib o una versión anterior: no lo comprobé contra MSnLib v7.

Se estratificaron los pares según si la identidad de la verdad o la del líder tiene espectros `pluskal_ms2` en
`data/artifacts/library` (`fiora_pairs.py source`, job 2252306; `fiora_pairs_s02_source.json`). Es un diagnóstico
añadido después de ver el resultado, así que no cambia el veredicto, pero lo matiza mucho.

| estrato (puntuados por FIORA) | n | FIORA entropía | cubiertos ICE / no | ICEBERG (ref.) |
|---|---|---|---|---|
| ni verdad ni líder en `pluskal_ms2` | 69 | **0.580 [0.464, 0.696]** | 0.593 (59) / 0.500 (10) | 0.667 (63) |
| solo el líder | 14 | 0.786 | 0.889 (9) / 0.600 (5) | 0.818 (11) |
| solo la verdad | 44 | 0.682 | 0.621 (29) / **0.800 (15)** | 0.774 (31) |
| los dos | 16 | 0.812 | 0.800 (15) / 1.000 (1) | 0.467 (15) |

- **Con la verdad fuera de `pluskal_ms2`** (ninguno + solo el líder), el corte da 43/68 = **0.632** en los cubiertos
  por ICEBERG y **8/15 = 0.533 < 0.55 en los no cubiertos**.
- El 0.677 del estrato sin ICEBERG se apoya en 16 de 31 pares cuya verdad tiene espectros `pluskal_ms2`: con ellos
  da 0.800, sin ellos 0.533.
- ICEBERG muestra el mismo patrón (0.774 con la verdad en `pluskal_ms2`, 0.667 sin ella). MassSpecGym también incluye
  MSnLib, así que los dos modelos directos están algo inflados en este arnés.
- Límites del diagnóstico: los n son minúsculos, con IC de ±0.2–0.4; `pluskal_ms2` ≠ MSnLib v7 exacto; y la
  pertenencia a la librería se mide por identidad, no por espectro concreto.

## Lectura

- Formalmente pasa, pero la señal fuera de ICEBERG es poca y está en la zona que ya está dimensionada:
  - FIORA solo puntúa 31 de los 268 pares que ICEBERG no cubre, y 29 de esos 31 son de modo negativo.
  - En ese estrato, la mitad del acierto viene de verdades que FIORA probablemente vio al entrenar. Limpias quedan en
    0.53 (n = 15).
- En los pares que cubre ICEBERG, FIORA es más débil (0.65 frente a 0.68; en solo positivo, 0.58 frente a 0.69).
  Sus aciertos son casi independientes (phi 0.07), pero la suma de z no mejora a ICEBERG (0.661 frente a 0.688).
- Lo nuevo que aporta FIORA es el modo negativo (0.73, n = 30). El juez de modo negativo ya se dimensionó
  (`negative_mode_judge_sizing_2026-12-01.md`) en +0.0004 a +0.0025 de tablero con un juez tan bueno como ICEBERG:
  por debajo del ruido.
- El coste en CPU tampoco cabe en el kernel (~1,100 s frente a ~700 s), salvo que se recorten candidatos o se mida en
  T4.

## Siguiente paso propuesto (no se integra nada; decide el usuario)

- **No hay caso de producción con estos números.** El estrato que FIORA añade sobre ICEBERG es el modo negativo, ya
  dimensionado bajo el ruido. En positivo, FIORA es peor que ICEBERG y combinarlo no suma.
- Si aun así se quiere seguir, lo mínimo antes de cualquier corte B sería:
  - (1) un corte A sin fuga: excluir las verdades y los líderes cuya identidad esté en MSnLib v7. Hace falta la lista
    de identidades de MSnLib: bajar los `.mgf`/`.json` de Zenodo 16984129 (CC BY 4.0), varios GB; recurso nuevo que
    pide OK.
  - (2) un n mayor en el estrato negativo sin ICEBERG, más allá de s0–2: requiere pares nuevos, no s3–4.
  - Con lo medido aquí (0.53 en n = 15), la expectativa es baja.
- Recomendación: **cerrar la línea FIORA como juez de isómeros** y dejar el registro y el código por si se reabre el
  modo negativo.

## Jobs y archivos

| job | qué |
|---|---|
| 2251814 | descarga (tarball, sha256) + volcado del código fuente; la prueba de humo falló por un `cd` |
| 2251817 | prueba de humo del entorno + ejemplo del README; tests en **rojo** (módulo inexistente) |
| 2251821 | humo de `fiora_pairs.py predict` con 6 pares; 9 tests en verde |
| 2251825 | predicción de los 388 pares (2 s de pared, 32 procesos); la medición se cayó por un bug de impresión |
| 2252302 | medición: un test nuevo falló (la expectativa del test estaba mal; el código era correcto) |
| 2252304 | medición (10 tests en verde) → `reports/lessons/fiora_pairs_s02.json` |
| 2252306 | diagnóstico `pluskal_ms2` (11 tests en verde) → `reports/lessons/fiora_pairs_s02_source.json` |

Código: `scripts/fiora_pairs.py` (predict / measure / source), `scripts/fiora_smoke.py`, `tests/test_fiora_pairs.py`,
`jobs/casmi_fiora_fetch.slurm`, `jobs/casmi_fiora_pairs.slurm`. Puntuaciones: `runs/2251825/fiora/scores.parquet` y
`predict.json` (tiempos y control).
