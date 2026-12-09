# Tier virtual de productos naturales: factibilidad y recall (2026-11-29)

**Pregunta.** Si enumeramos una sola vez, fuera de línea, todos los derivados a un paso de cada producto natural
conocido (la idea del "virtual NP tier" de los notebooks públicos), ¿cuántas verdades de clase 3 del arnés quedan
dentro, y cuánto cuesta?

**Respuesta corta.** El tier tiene **32.1 M estructuras únicas** (31.5 M nuevas, fuera del pool) y ocupa **0.8 GB**.
Se construye en **6 min con 64 núcleos**. Contiene la verdad de c3 en el **64 %** de los casos con cualquier padre y en el
**53 %** con padres honestos (Tanimoto < 0.85 a la verdad). El **31 %** de las c3 está en el tier y **no** está en la lista
de 200 de hoy: el techo de recall de c3 pasaría del 32 % al 63 %. Queda sin medir lo difícil, que es ordenar
la verdad entre las ~1,500 estructuras del tier que caen en su ventana de masa.

## 1. Construcción

Código: `scripts/virtual_tier.py`, más `casmi.generate.one_step_products` (helper nuevo, con 4 tests). Tests del
script: `tests/test_virtual_tier.py` (7). Job: `jobs/casmi_virtual_tier.slurm`.

- **Padres:** los miembros COCONUT de `candidates.parquet` (449,960) ∪ las estructuras de LOTUS (151,885, de las cuales solo 5,498
  no están ya en COCONUT). Se deduplican por InChIKey14 estándar y se descartan los de > 1,500 Da. Total: **455,458 padres**
  (job 2250968).
- **Ediciones** (las de `casmi/generate.py`, sin reimplementar): metilo, OH, oxo, H2, O-hexosa, O-desoxihexosa,
  O-pentosa y O-acetilo, añadir y quitar, y la desglicosilación. Es **un solo paso**, con tope de 300 productos por padre en
  round robin entre tipos de edición. Solo el 0.03 % de los padres llega al tope.
- **Muestra del 2 %** (job 2250971): 71 productos por padre (mediana 52), 0.044 s por padre y 22 bytes por fila. Extrapolado: 32 M
  filas, 0.72 GB y 5.6 CPU·h. Como quedaba muy por debajo de 15 GB, se lanzó completo sin recortar columnas.
- **Corrida completa** (job 2250973, 64 núcleos, 7 min en total incluido el recall):

| etapa | resultado |
|---|---|
| enumerate | 32,855,333 rutas (producto × padre), 332 s de pared, 20,295 CPU·s |
| finalize (DuckDB) | **32,050,625 únicos** por ik14, **578,507 ya en el pool** (1.8 %), **31,472,118 nuevos**, 312,787 fórmulas |
| disco | `data/artifacts/virtual_tier_v1/`: raw 0.73 GB + `tier.parquet` 0.80 GB + `parents.parquet` = **1.5 GB**; muestra `virtual_tier_v1_sample2/` 29 MB |

Productos únicos por edición: metilación 9.36 M, hidroxilación 8.30 M, oxo 4.74 M, deshidrogenación 4.06 M,
desmetilación 1.04 M, pentosa 0.81 M, desoxihexosa 0.81 M, acetilo 0.80 M, hexosa 0.80 M, des-OH 0.75 M, reducción 0.38 M,
des-oxo 0.13 M, desacetilación 43 k y desglicosilación 22 k (`data/artifacts/virtual_tier_v1/finalize_info.json`).

`tier.parquet` está ordenado por `mono_mass` (row groups de 1 M filas) y tiene las columnas smiles, ik14, mono_mass, formula, edit, parent_ik14
(un padre representativo), n_routes, n_parents e in_pool. Las rutas completas (todos los padres de cada producto) están en `raw/`.

## 2. Recall en el arnés (job 2250973, `reports/lessons/virtual_tier_2250973.json` + `.parquet` por molécula)

- La identidad se compara con la del metric (InChIKey14 tautómero-canónico). Se calcula solo para los productos que comparten
  fórmula y esqueleto con alguna verdad (68,532 de 4,989,824).
- **(a) cualquiera:** algún padre genera la verdad.
- **(b) estricto:** algún padre distinto de la verdad y con Morgan-r2 Tanimoto < 0.85 a ella genera la verdad. Es
  la aproximación de lo que el arnés oculta.
- **ventana:** estructuras del tier dentro de ±10 ppm de la masa neutra de la verdad.
- **en la lista:** la verdad está entre los 200 candidatos del OOF de producción (`runs/2250563/oof.parquet`).

| clase | n | (a) cualquiera | (b) estricto | estricto por semilla | en la lista hoy | (b) y no en la lista | unión lista ∪ (b) | ventana mediana / p95 | misma fórmula mediana / p95 |
|---|---|---|---|---|---|---|---|---|---|
| **v31 c3** | 1000 | **0.637** | **0.529** | 0.45–0.57 | 0.320 | **0.312** | **0.632** | 1,490 / 9,003 | 862 / 8,511 |
| **v2h c3** | 1000 | **0.640** | **0.530** | 0.48–0.58 | 0.294 | **0.317** | **0.611** | 1,427 / 9,863 | 773 / 9,155 |
| v2h c2 (popular) | 1000 | 0.643 | 0.540 | 0.52–0.58 | 0.923 | 0.046 | 0.969 | 1,484 / 9,613 | 851 / 8,602 |
| v31 c2′ (cls 5) | 1000 | 0.477 | 0.395 | 0.36–0.42 | 0.887 | 0.057 | 0.944 | 1,523 / 9,119 | 823 / 7,585 |
| v31 c2″ (cls 6, solo PubChem) | 1000 | 0.002 | 0.002 | 0–0.005 | 0.910 | 0.001 | 0.911 | 660 / 4,711 | 63 / 1,595 |

Más cortes en `reports/lessons/virtual_tier_breakdown_2250973.json`:

- Los aciertos estrictos de c3 vienen de padres con Tanimoto mediano **0.79** (p10 0.59, p90 0.93) y tienen una mediana de 2 rutas.
- Por edición, los aciertos estrictos de v31 c3 se reparten así: desmetilación 240, metilación 206, des-OH 202, OH 177, deshidrogenación 139, reducción 84,
  desglicosilación 76, desacetilación 73, oxo 61 y glc 50.
- **Solapamiento con el generador de hoy:**
  - De las c3 que ya están en la lista, el 68–72 % también está en el tier.
  - De las que no están en la lista, el 45–46 % sí está en el tier.
  - El tier y la lista actual se complementan: el tier aporta +31 puntos de recall.

## 3. Sanidad: ¿es realista "a un paso de un NP conocido"?

- **c2 popular, con la verdad fuera de los padres:** el 64 % de los NP conocidos es derivado a un paso de *otro* NP conocido, y el 54 % lo es
  de uno con Tanimoto < 0.85. La c3 del arnés da lo mismo (53 %), como se espera, porque sale de la misma población
  (verdades de train que están en COCONUT).
- **c2′ (NP menos populares, la zona más parecida al test):** baja a **40 %**.
- **c2″ (estructuras solo de PubChem, no NP):** 0.2 %. El tier es específico de NP, como debe.

**Lectura.**

- **Hay que descontar la cifra para la clase 3 real.** El arnés toma como "novedosos" NP conocidos que quitamos del pool, mientras que la clase 3
  real son estructuras que ni PubChem ni COCONUT tienen. Si se parecen a las c2′, una estimación razonable de
  recall real es **~35–45 %**, no 53 %. Sigue siendo muy superior a la alcanzabilidad estricta del generador actual
  con ~20 padres por molécula.
- **El cuello de botella pasa a ser el orden.** La verdad compite con una mediana de ~850 estructuras de su misma fórmula
  dentro del tier (p95 ~8,500), y las de fórmula distinta en la ventana suman otras ~600.

## 4. Costo en el kernel de Kaggle y propuesta de integración (no implementada)

Medido en 1 CPU (job 2250976, `reports/lessons/virtual_tier_timing_2250973.json`, 100 masas de verdades c3):

- **Índice:** la columna `mono_mass` del tier (32 M float64 = 256 MB) carga en 0.3 s.
- **Lectura de la ventana:** 0.07 s por molécula con `casmi.candidates.CandidateIndex`, sin cambios.
- **Morgan del tier en la ventana:** 131 µs por estructura, 0.25 s por molécula de media y 0.9 s en el p95.
- **RSS pico:** 1.4 GB.

Propuesta:

1. **Asset:** `tier.parquet` reducido a smiles, mono_mass, formula y edit (≈0.6 GB), como dataset de Kaggle generado por este
   repo (cumple reproducibilidad: solo COCONUT/LOTUS/train y RDKit). Se excluyen las filas con `in_pool`: ya son
   candidatos del pool.
2. **Por molécula:**
   - se toman las estructuras de la ventana con las 3 primeras fórmulas del ranking (como hace hoy
     `generate`), ~800 en la mediana;
   - se calculan su Morgan y `score_rows` (enc_tani + analog_score), y se pasan las 200 mejores como filas
     `is_generated` al LTR, en lugar de, o además de, las del generador de 2 pasos;
   - entran solo en los rangos 2+ detrás de márgenes (`merge_tail`), como ya se hizo en fase 3.
3. **Costo estimado:** ~0.3–1 s por molécula y núcleo. Con 4 CPUs es del orden de minutos para todo el test, y sobra memoria en
   30 GB.
4. **Arnés honesto antes de integrar.** Al construir las filas del tier para una molécula c3 del arnés hay que excluir
   los productos cuyos **todos** los padres están ocultos para esa molécula (la verdad y sus vecinos ≥ 0.85). Se hace con las
   rutas de `raw/` y es la versión estricta (b). Además, la verdad **no** se debe quitar del tier por estar en el pool: en c3 se
   quitó del pool.

**Siguiente paso concreto.**

- Hay que medir el **MRR de c3 con el tier como fuente de candidatos**: cuántas verdades del tier llegan al top-25 y al top-1
  con enc + analog, frente al 22 % y el 10 % del generador actual.
- Hay que medir cuánto daño hacen esas filas en c1 y c2, porque el tier también mete ~1,400 estructuras por molécula en clases donde la verdad ya
  está en el pool.

## Jobs y archivos

- **Jobs:**
  - 2250956: tests en rojo (TDD);
  - 2250964 y 2250974: tests en verde (25 de 25);
  - 2250965 y 2250966: inspección (el 2250965 falló por un import);
  - 2250968: padres;
  - 2250971: muestra del 2 %;
  - 2250973: tier completo y recall;
  - 2250975: cortes;
  - 2250976: timing.
- **Datos:** `data/artifacts/virtual_tier_v1/` (1.5 GB) y `data/artifacts/virtual_tier_v1_sample2/` (29 MB).
