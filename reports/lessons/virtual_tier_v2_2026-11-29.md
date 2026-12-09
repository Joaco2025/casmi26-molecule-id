# Tier virtual v2: más transformaciones, recall y ranking re-medidos (2026-11-29)

**Respuesta corta.**

- **Tamaño.** Con 29 ediciones nuevas, el tier pasa de 32.1 M a **44.5 M estructuras** (43.9 M nuevas).
- **Recall honesto.** Sube **+4.1 puntos en v31 c3**, **+5.2 en v2h c3** y **+4.5 en c2′**. En c2′ lejos de la librería sube +1.7 y en el panel np2 +1.2.
- **Origen de las ganancias.** Casi todas vienen de **metoxilo / desmetoxilo en un paso** (antes, dos ediciones). Detrás quedan la reducción de C=O y los grupos acilo fenólicos.
- **Ranking.** Con la puerta confirmada (sin COCONUT en el top 5 y z12 < 1.5), v2 da v3.2 **+0.0013 [+0.0005, +0.0021]**, frente a +0.0012 con v1. Cumple la regla, igual que v1, con c3 algo mayor. La diferencia entre v1 y v2 está dentro del ruido.

**Jobs.**

- 2251041: snapshot de `generate()` hecho con el código previo.
- 2251047 y 2251063: tests en rojo. 2251062, 2251065, 2251068 y 2251073: tests en verde. 2251071: rojo de las puertas fijas.
- 2251066: tier v2 (enumerate, finalize, recall y routes).
- 2251067: recall de v1 con el panel np2.
- 2251069: comparación.
- 2251072: filas v2.
- 2251084: ranking v2.
- 2251081 y 2251086: puertas fijas en v1 y v2.

## 1. Transformaciones: las del linaje público frente a las nuestras

Lista de 46 pasos de la celda CONGENER (leída solo por la química: sitio de reacción y Δ de fórmula). Reimplementadas en nuestro estilo en
`casmi/generate.py`, en un registro aparte `TIER_EDITS`.

| suya | Δ | v1 (EDITS) | v2 (nombre nuestro) |
|---|---|---|---|
| hexose_O / deoxyhexose_O / pentose_O | C6H10O5 / C6H10O4 / C5H8O4 | sí (glc / rha / pen) | = |
| pentose_Of (furanosa) | C5H8O4 | no | `penf` |
| glucuronyl_O / deglucuronyl | ±C6H8O6 | no | `glucuronyl` / `deglucuronyl` |
| malonyl_O / demalonyl | ±C3H2O3 | no | `malonyl` / `demalonyl` |
| acetyl_O / deacetyl | ±C2H2O | sí | = |
| coumaroyl / caffeoyl / feruloyl / sinapoyl / galloyl / benzoyl _O | +C9H6O2 / C9H6O3 / C10H8O3 / C11H10O4 / C7H4O4 / C7H4O | no | sí, más los 6 inversos (los suyos no tienen desinapoyl ni debenzoyl) |
| sulfate_O / desulfate | ±SO3 | no | `sulfate` / `desulfate` |
| prenyl_O, prenyl_c / deprenyl | ±C5H8 | no | `prenyl_o`, `prenyl_c` / inversos |
| methoxy_arom / demethoxy (un paso) | ±CH2O | solo en 2 pasos (OH + metilo) | `methoxy` / `demethoxy` |
| hexose_C (C-glucósido aromático) | C6H10O5 | no | `glc_c` (sin inverso) |
| methyl_O / methyl_N / methyl_c / demethyl | ±CH2 | sí (metilación en C, N, O con H) | = |
| hydroxyl_arom / hydroxyl_aliph / dehydroxyl | ±O | sí | = |
| hydrogenate_CC / dehydrogenate | ±H2 | sí (reduce / dehydrogenate) | = |
| hydrogenate_CO / oxidize_CHOH | ±H2 | no | `reduce_co` / `oxidize_choh` |
| dehexose / dedeoxyhexose / depentose | − azúcar | sí (deglycosylate; piranosas y furanosas) | = |
| decarboxyl | −CO2 | no | `decarboxyl` |
| (no lo tienen) CH2 ↔ C=O | ±(O − H2) | sí (oxo / deoxo) | = |

**Detalles.**

- **Sitios de unión.** Los acilos, el sulfato, los azúcares nuevos y el prenilo van sobre un O–H de alcohol o fenol, nunca sobre un COOH (así se evitan anhídridos y acil-glicósidos). Los C-sustituyentes van sobre un C–H aromático.
- **Comprobación de fórmula.** Cada producto de una edición nueva debe cambiar la fórmula exactamente en su Δ; si no, se descarta.

**Decisión sobre inferencia.** Las ediciones nuevas **NO** entran en `EDITS`, así que el `generate()` de dos pasos que usa inferencia queda **byte a byte igual**:

- `tests/test_generate.py::test_one_step_default_is_v1_and_generate_snapshot_unchanged` compara con un snapshot de 4 casos y 184 filas, `tests/data/generate_snapshot_2026-11-29.json`, escrito con el código previo (job 2251041).
- `one_step_products(edits=TIER_V2_EDITS)` es la única puerta de entrada al registro nuevo.
- El default (v1) tampoco cambia.

## 2. Tier v2 (`data/artifacts/virtual_tier_v2/`, v1 intacto)

| | v1 | v2 |
|---|---|---|
| padres | 455,458 | los mismos (`virtual_tier_v1/parents.parquet`) |
| productos por padre (media / mediana) | 72 / 52 | 100 / 75 (el 2.1 % llega al tope de 300) |
| rutas | 32.9 M | 45.6 M |
| únicos / ya en el pool / nuevos | 32.05 M / 0.58 M (1.8 %) / 31.47 M | **44.53 M / 0.66 M (1.5 %) / 43.87 M** |
| fórmulas | 312,787 | 501,864 |
| tiempo (64 núcleos) | 332 s | 508 s (31,106 CPU·s) |
| disco | 1.6 GB | **3.3 GB** (raw 1.06, tier 1.19, rutas por masa 1.20) |

Productos únicos de las ediciones nuevas:

- glc_c 1.39 M, prenyl_c 1.38 M y methoxy 1.33 M;
- ~0.75 M cada una: malonyl, penf, prenyl_o, sinapoyl, sulfate, caffeoyl, feruloyl, galloyl, coumaroyl, benzoyl y glucuronyl;
- oxidize_choh 0.45 M, reduce_co 0.13 M, demethoxy 0.11 M y decarboxyl 53 k;
- los inversos de acilo, sulfato y prenilo, < 4 k cada uno.

La ventana mediana de ±10 ppm sube de ~1,450 a ~1,980 estructuras.

## 3. Recall (job 2251066 frente a 2251067, mismas verdades; `virtual_tier_v2_2251066.json`)

(a) = cualquier padre; (b) estricto = padre con Tanimoto < 0.85 a la verdad y distinto de ella.

| grupo | n | (a) v1 → v2 | (b) v1 → v2 | Δ (b) | (b) y no en la lista de hoy, v1 → v2 | ventana mediana v2 |
|---|---|---|---|---|---|---|
| v31 c3 | 1000 | 0.637 → 0.672 | 0.529 → **0.570** | **+0.041** | 0.312 → 0.341 | 1,984 |
| v2h c3 | 1000 | 0.640 → 0.687 | 0.530 → **0.582** | **+0.052** | 0.317 → 0.365 | 1,984 |
| v2h c2 (popular; sanidad) | 1000 | 0.643 → 0.672 | 0.540 → 0.570 | +0.030 | 0.046 → 0.050 | 1,920 |
| v31 c2′ | 1000 | 0.477 → 0.518 | 0.395 → **0.440** | **+0.045** | 0.057 → 0.062 | 2,049 |
| v31 c2′ lejos de la librería (tani bin 0) | 404 | 0.356 → 0.376 | 0.337 → 0.354 | +0.017 | — | 1,966 |
| np2 (enveda-np-examples, v31np s0–2) | 735 | 0.878 → 0.890 | 0.857 → 0.869 | +0.012 | — | 2,048 |
| v31 c2″ (solo PubChem; control) | 1000 | 0.002 → 0.003 | 0.002 → 0.003 | +0.001 | — | 804 |

**Verdades que solo v2 alcanza:** ninguna se pierde, y todas llevan al menos una edición nueva. Conteo por edición nueva (una por molécula):

| grupo | ganadas | ediciones nuevas en sus rutas |
|---|---|---|
| v31 c3 | 41 | methoxy 15, demethoxy 13, decoumaroyl 4, deferuloyl 3, prenyl_o 2, decarboxyl 2, benzoyl 2, decaffeoyl 2, reduce_co 2, otras 1 c/u |
| v2h c3 | 52 | methoxy 22, demethoxy 15, reduce_co 4, benzoyl 3, debenzoyl 2, decarboxyl 2, glucuronyl 2, otras 1 c/u |
| v31 c2′ | 45 | methoxy 17, demethoxy 11, reduce_co 8, decarboxyl 3, sinapoyl 3, caffeoyl 2, deprenyl_c 2, otras 1 c/u |
| c2′ lejos | 7 | reduce_co 3, decarboxyl, decaffeoyl, demethoxy, deprenyl_c |
| np2 | 9 | debenzoyl 3, reduce_co 3, degalloyl 3, galloyl 3 |
| v2h c2 | 31 | demethoxy 14, methoxy 13, reduce_co 2, decarboxyl 2, … |

**Lectura.**

- El metoxilo en un paso explica ~2/3 de lo ganado. Es la edición más típica entre congéneres de flavonoides y fenilpropanoides: un OMe más o menos sin cambiar nada más.
- Los acilos fenólicos, el sulfato y el prenilo aportan poco cada uno, pero sin pérdidas.
- En la zona más parecida al test (c2′ lejos de la librería, np2) la ganancia es menor: +1–2 puntos.

## 4. Ranking con filas v2 (sube ≥ 3 puntos en c3 y en c2′, así que se re-midió)

**Montaje.**

- Ranker de producción fuera de fold, con los modelos de pliegue de `runs/vtier_fold_models_p1`. La paridad con el OOF es exacta (max |Δ| = 0.0).
- Filas v2 honestas en `runs/2251072/tier_rows`: 10.4 M filas, tope de 2,000 por molécula.

**Cadena de c3 con v2** (v1 entre paréntesis):

| | v31 | v2h |
|---|---|---|
| fila honesta del tier y fuera de la lista | 0.270 (0.244) | 0.302 (0.261) |
| dentro del tope | 0.251 (0.229) | 0.278 (0.240) |
| en el top 25 del tier | 0.138 (0.126) | 0.143 (0.121) |
| rango mediano | 21 | 20.5 |

**Δ frente al orden base, IC95 por cluster de identidad, todas las semillas:**

| política | tier | v3.2 | c1 (v31) | v2h c2 | c2p | c2q | v31 c3 | v2h c3 | regla |
|---|---|---|---|---|---|---|---|---|---|
| libre + puerta | v1 | +0.0012 [+0.0005, +0.0019] | 0 | 0 | −0.0000 | −0.0004 [−0.0008, −0.0001] | +0.0112 [+0.0049, +0.0177] | +0.0137 | sí |
| libre + puerta | **v2** | **+0.0013 [+0.0005, +0.0021]** | 0 | 0 | −0.0000 | −0.0004 [−0.0008, −0.0001] | +0.0121 [+0.0052, +0.0193] | +0.0156 | sí |
| margen 1.0 / 1.0 + puerta | v1 | +0.0010 [+0.0004, +0.0016] | 0 | 0 | 0 | −0.0000 | +0.0087 | +0.0073 | sí |
| margen 1.0 / 1.0 + puerta | v2 | +0.0010 [+0.0005, +0.0017] | 0 | 0 | 0 | −0.0000 | +0.0095 [+0.0044, +0.0155] | +0.0104 | sí |
| margen 1.0 / 0.5 + puerta | v2 | +0.0011 [+0.0005, +0.0018] | 0 | 0 | 0 | −0.0001 | +0.0102 | +0.0121 | sí |
| margen 1.0 / 1.0, sin puerta | v1 | +0.0015 [+0.0005, +0.0026] | −0.0015 [−0.0031, −0.0003] | −0.0045 [−0.0069, −0.0026] | −0.0034 | −0.0008 | +0.0271 | +0.0219 | no |
| margen 1.0 / 1.0, sin puerta | v2 | +0.0024 [+0.0012, +0.0035] | −0.0015 [−0.0031, −0.0003] | −0.0046 [−0.0069, −0.0026] | −0.0028 | −0.0010 | +0.0342 | +0.0302 | no |
| libre, sin puerta | v2 | −0.0037 [−0.0060, −0.0016] | −0.0078 | −0.0263 | −0.0262 | −0.0018 | +0.0462 | +0.0447 | no |
| oráculo | v1 → v2 | +0.0134 → +0.0149 | 0 | 0 | 0 | 0 | | | |

**Confirmación en las semillas 3–4** (puerta fija, sin elegir nada):

- libre + puerta: v2 +0.0013 [+0.0002, +0.0027], frente a v1 +0.0012 [+0.0002, +0.0024]. Cumple la regla en ambos.
- margen 1.0 / 1.0 + puerta: v2 +0.0011 [+0.0002, +0.0023]. También cumple.

**Lectura.**

- **Recall.** v2 sube el recall de c3 en ~4–5 puntos y el techo del oráculo en +0.0015.
- **Con la puerta, la mejora se traduce poco en v3.2.** Pasa de +0.0012 a +0.0013, porque solo cubre el 20 % de las moléculas. Sin puerta, el margen 1.0 / 1.0 mejora claramente (+0.0015 → +0.0024), pero el daño a c1/c2 es el mismo que con v1.
- **Recomendación.** Si se integra el tier, conviene que sea v2: mismo costo en c1/c2, algo más en c3, y 1.2 GB de tier frente a 0.8 GB para el asset de Kaggle.
- **Sesgo de COCONUT.** Sigue vigente la advertencia de fase 3: el arnés no puede medir el costo de la puerta en respuestas c2 que no son de COCONUT, y c2q es la única señal (−0.0004).

## Archivos

- **Código:**
  - `casmi/generate.py`: `TIER_EDITS`, `TIER_V2_EDITS` y `one_step_products(edits=)`;
  - `scripts/virtual_tier.py`: `--edits v2`, `--any-class` para el panel np2 y `routes`;
  - `scripts/virtual_tier_rows.py`: `--parents`;
  - `scripts/virtual_tier_compare.py`: nuevo;
  - `scripts/virtual_tier_gates.py`: `--fixed` y `--skip-search`;
  - `scripts/snapshot_generate.py`: nuevo.
- **Tests:**
  - `tests/test_generate.py`: 5 tests nuevos, incluido el snapshot;
  - `tests/test_virtual_tier.py`;
  - `tests/test_virtual_tier_compare.py`;
  - `tests/test_virtual_tier_gates.py`.
- **Jobs:** `jobs/casmi_virtual_tier.slurm` (EDITS, panel np2) y `jobs/casmi_virtual_tier_rank.slurm` (TIER / PARENTS en la etapa rows).
- **Reportes:**
  - `reports/lessons/virtual_tier_v2_2251066.json` (comparación);
  - `virtual_tier_2251066.json` (recall v2) y `virtual_tier_2251067.json` (recall v1 con np2);
  - `virtual_tier_v2rank_2251084.json` (ranking v2);
  - `virtual_tier_gates_fixed_v1_2251001.json` y `virtual_tier_gates_fixed_v2_2251084.json`.
- **Datos nuevos:** `data/artifacts/virtual_tier_v2/` (3.3 GB) y `runs/2251072/tier_rows` (~0.8 GB).
