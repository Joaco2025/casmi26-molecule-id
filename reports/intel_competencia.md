# Inteligencia competitiva — CASMI 2026 (2026-11-23)

**Pregunta.** ¿Qué hacen los equipos y los notebooks con mejor score y con más votos, por qué les funciona y qué podemos adoptar con nuestro propio código?

**Respuesta corta.**

- El top público (0.50–0.51) sigue siendo **un solo pipeline**. Los 25 notebooks descargados hoy embeben la misma base congelada de 0.465: la celda base64 con SHA-256 `d1e757c2…` es la misma del 11-19.
- Desde el 11-19 el linaje subió de 0.495 a 0.505 con **cuatro capas baratas y nuevas**, que no son retoques de parámetros:
  - **APRIOR:** prior del patrón de aductos, aprendido de enveda-180.
  - **E180X:** manda al final de la lista las estructuras sintéticas de enveda-180.
  - **NPX:** clasificador de "producto natural", que reordena los rangos 2–25.
  - **FR tras P5:** el re-ranker de fragmentos aprendido pasa a correr después de la cola P5.
- En las cuatro, el rank 1 queda bloqueado.
- El único público por encima es el de **heliosli (0.508)**, con modelos propios:
  - un transformer de recuperación;
  - un ranker conjunto sobre todos los isómeros de PubChem de la fórmula del rank 1;
  - un juez de isómeros con forward model;
  - FRIGID en una segunda T4.
- Del top 15 privado (0.52–0.554) no hay código ni write-ups.

**Para nosotros (mejor público 0.301, puesto ~4,200 de 5,859).** Hay tres señales limpias, baratas y ausentes en nuestro pipeline:

1. el prior de producto natural frente a lo sintético de enveda-180;
2. la librería externa GNPS MULTIPLEX-SYNTHESIS, con un overlay de rank 1 a coseno 0.80;
3. el prior de aductos.

A eso se suma una regla de composición: **las señales nuevas tocan los rangos 2–25 y el rank 1 solo con una compuerta fuerte**. Detalle en el §5.

Fuentes: CLI oficial de Kaggle 2.2.5, solo en jobs:

| job | qué hizo |
|---|---|
| 2248141 | prueba de red y autenticación: TLS verificado y autenticación correcta |
| 2248143 | LB (top-100 y CSV completo); listas de kernels por score, votos, fecha de creación, fecha de ejecución y hotness (3 × 100 cada una); submission pública del top-30 |
| 2248147 | `kernels pull -m` de 25 notebooks, metadata de sus 15 datasets y búsquedas de datasets por tema |
| 2248145 | biblioteca local `kaggle-top-solutions` |
| 2248149 | conteo de `ingest_lib` en `train.parquet` |

Todo está en `$CASMI_ROOT/runs/<jobid>/`. No se descargó ningún dataset ni peso. Los notebooks son solo código y no se ejecutaron. No se leyó ningún token.

---

## 1. Leaderboard público (descarga 2026-11-23 15:26 UTC, 5,859 equipos)

| # | equipo | score | envíos | última submission (UTC) |
|---|---|---|---|---|
| 1 | Shehab Alshehabi | **0.554** | 302 | 11-23 07:16 |
| 2 | democat | 0.542 | 171 | 11-23 01:58 |
| 3 | Oleksandr Parfionov | 0.539 | 158 | 11-22 09:18 |
| 4 | Savko | 0.532 | 299 | 11-23 05:24 |
| 5 | Legends (5 miembros) | 0.530 | 259 | 11-23 07:59 |
| 6 | pjmathematician | 0.526 | 337 | 11-23 03:52 |
| 7 | HMC_Stevelee | 0.525 | 279 | 11-23 00:05 |
| 8 | goonew | 0.525 | 90 | 11-23 05:34 (su mejor: 11-19) |
| 9 | 한밭대 컴퓨터공학과 | 0.524 | 145 | 11-23 06:33 |
| 10 | Muku | 0.523 | 292 | 11-23 08:51 |
| 11 | minhtu.mt.mt | 0.523 | 51 | 11-23 05:08 |
| 12 | Aneesh & Yash | 0.523 | 73 | 11-23 05:36 |
| 13 | tu tu tu du | 0.522 | 255 | 11-23 01:09 |
| 14 | Johnny Lee | 0.521 | 130 | 11-23 02:36 |
| 15 | Terry Luo | 0.520 | 65 | 11-23 07:53 |
| 16 | Tyler Martin | 0.518 | 223 | 11-23 00:05 |
| 17 | Shuta TAKANO | 0.518 | 242 | 11-23 07:31 |
| 18 | muse | 0.517 | 206 | 11-23 00:42 |
| 19 | huytngo | 0.517 | 125 | 11-23 04:20 |
| 20 | Sergey Bryansky | 0.516 | 103 | 11-23 07:02 |
| 21–30 | Murat Kolic … RUBlevka | 0.514–0.510 | 50–202 | 11-22/23 |
| — | **Definitely Not Meth (nosotros)** | 0.293 en la descarga; **0.301** después (ref 58780886) | 5 → 6 | rank 4,214 |

**Distribución y líneas de corte:**

| rango | score |
|---|---|
| 10 | 0.523 |
| 21 (≈ oro) | 0.514 |
| 50 | 0.509 |
| 150–293 (≈ plata) | **0.505** |
| 586 (≈ bronce) | 0.500 |
| 1,000 | 0.495 |
| 2,000 | 0.480 |
| 3,000 | 0.440 |

**Lectura:**

- Hay 652 equipos entre 0.50 y 0.52, con una media de 65 envíos. El escalón de 0.505 es exactamente el notebook público de kozykappa y goodpjw2008: el puesto 293, a 0.505, tiene **1 envío**.
- La plata es hoy "correr el notebook público". El oro está a +0.009 de él.
- El top 20 promedia **190 envíos** (el líder 302, pjmathematician 337). Sondean mucho el LB público, así que conviene esperar un shake-up en el privado.
- `team-submissions` solo expone la mejor submission pública (id, fecha y score). No da descripción ni kernel.
- El líder pasó de 0.552 (11-19) a 0.554: 4 días casi planos arriba, mientras el público subió +0.010.

## 2. Notebooks relevantes

### 2.1 La base común (todos los notebooks ≥ 0.46)

Es la celda `FROZEN_B64` del pipeline 0.465 de Dmitrii Gluzdov. Se ejecuta en un subproceso verificado por SHA-256, sobre GPU T4 y sin internet. Detalle previo en `research/analisis_notebooks.md`; está decodificada en `research/core_engine/FROZEN_B64.txt`.

| etapa | qué hace |
|---|---|
| **Candidatos** | Pool de 710,701 estructuras (train + COCONUT) a ±10 ppm (30 ppm de respaldo), sobre la masa neutra de cada aducto, más el **tier PubChem**: 105.9 M estructuras ordenadas por masa. Engine 2 añade COCONUT, ChEBI, LIPID MAPS y PubChemLite. **Engine 1 genera estructuras** editando análogos espectrales (biotransformaciones, 6 padres; la cola P5 lo vuelve a correr con los padres "transformables primero"). |
| **Scorer espectro → estructura** | FPNet (espectro → fingerprint) más 4 LightGBM en Engine 1, y 2 GBM de profundidad 6 en Engine 2 (match de librería, propagación de análogos, fingerprints, fragmentos). Canal PubChem: `S = z(FPNet) + 0.15·pop`, con FPNet fold-safe. Forward models **ICEBERG/GLACIER** (ms-pred, pesos MSG) reordenan el top-40 dentro de la misma fórmula. |
| **Priors** | `pop = ln(1+SID) + ln(1+PMID)` con peso 0.15. En el canal PubChem hay bonos: +0.5 si lo depositó una librería espectral, +1.0 si está en COCONUT, LOTUS o NPAtlas, 0.5·ln(1+refs LOTUS) y 0.5·ln(1+sinónimos). Prior de exactitud de masa timsTOF: el rank 1 baja si está a más de 5 ppm. |
| **Fusión** | RRF entre motores y colapso por InChIKey14. Scorer neural de sanpier fusionado "leader-safe": peso 0.25 en el rank 1 y **0.75 en los rangos 2–25**. |

### 2.2 Las capas que añadió cada notebook (orden de ejecución en el stack de 0.505)

Los Δ son del LB público, medidos por sus autores sobre la base indicada (1 molécula de rank 2 a 1 ≈ 0.004; misma corrida ±0.002).

| capa | autor / notebook | qué hace | Δ LB medido | datos |
|---|---|---|---|---|
| Overlay de librería externa (APEX) | ozertuu → taeyangg4 → goodpjw2008 | Espectro de referencia a ≤ 10 ppm + 0.002 Da, coseno ≥ **0.80** y ≥ 4 picos: sube a rank 1 salvo que el match propio sea ≥ 0.90. Banda 0.72–0.80: rank 2. Identidad por IK14 y chequeo de masa exacta. | on/off **+0.007**; TAU 0.85→0.80 **+0.006**; un overlay estricto (≥ 0.95) es tan malo como apagarlo | `taeyangg4/casmi26-extlib-gnps-full`: 198,581 espectros / 147,414 estructuras, **194,652 de GNPS MULTIPLEX-SYNTHESIS-LIBRARY-ALL** (CC BY-NC-SA el paquete; upstream GNPS CC0, MassBank CC BY / BY-NC-SA, MoNA CC BY); MassBank armonizada de samartalwar |
| Red test-test N-1c + D-L1 | analyticaobscura, rogersjohnson, taeyangg4 | Enlaza espectros del test con coseno modificado ≥ 0.6 y ≥ 6 picos. Cada candidato suma w⁴·Tanimoto al top-5 de sus vecinos. Orden `z(−log rank) + 0.35·z(vecinos)`; D-L1 añade anclas de train y 2 pasos. **Rank 1 bloqueado.** | λ 0.25: +0.001; λ 0.35: **+0.004**; D-L1: +0.001; desbloquear el rank 1: −0.004; λ 0.5: −0.004 | solo test y train |
| FR 3-25 | agentili (arquitectura), taeyangg4 (pesos propios) | FRNet: re-ranker de fragmentos aprendido sobre los rangos 3–25 (rangos 1–2 bloqueados), `-rank + W·z` | +0.001 | `taeyangg4/casmi26-fr3to25-clean` (CC BY-NC-SA, con script de entrenamiento) |
| P5 tail | taeyangg4 | Corre Engine 1 de nuevo con los padres "transformables primero" e inserta solo candidatos nuevos en los rangos 3–25 | +0.002 | — |
| FR después de P5 | omerfarukmerey ("Arsokan fp5") | El FR también ordena lo que inserta P5 | +0.001 / +0.002 | — |
| **APRIOR** | goodpjw2008 | LightGBM por aducto ([M+H]+, [M−H]−, formiato, [M+Na]+) entrenado en 60k moléculas de **enveda-180** (la campaña timsTOF del test). Features: Morgan count r2 de 1,024 bits, 22 SMARTS ácido/base y 11 descriptores. Reordena 2–25 por `−1.5 ln(rank) + 0.5·LL(patrón de aductos observado)`. AUC: [M−H]− 0.946, formiato 0.903, [M+H]+ 0.824, [M+Na]+ 0.751. | **+0.003** (rank 1 bloqueado); dejar que mueva el rank 1 por compuerta (APRIOR-G): **−0.039**; λ 1.0: −0.002; λ 0.75: −0.001 | solo `train.parquet` |
| + intensidad del pico base | mathleteutd | Un regresor por aducto de la intensidad del pico base (eficiencia de ionización). Offline, entre isómeros de la misma fórmula, la verdad queda por encima del 68.3 % de ellos (solo aductos) o del **70.5 %** (aductos + intensidad); la intensidad sola, 57.2 %. | sin score propio todavía | solo `train.parquet` |
| UNIQ 1.1 | goodpjw2008 | Una estructura por molécula del test: si X es rank 1 de varias moléculas, se la queda la que mejor coincide con las referencias de X | **+0.000** (4 envíos) | — |
| **E180X 1.0 / 1.1** | goodpjw2008 | El test viene de extractos biológicos; **enveda-180 es una librería sintética** (4 de 182,941 estructuras son productos naturales de LOTUS; ninguno de los 250 `enveda-np-examples` está en ella). Las estructuras de enveda-180 que no son productos naturales van **al final de toda la lista, rank 1 incluido**. Las solo-train no-NP, al final de 2–25. La 1.1 exime las estructuras con ≥ 2 librerías de train y mete `pluskal_ms2` y `drug_plus` en el tier A. | +0.001 / +0.003 | `train.parquet` + tablas NP |
| **NPX** | kozykappa | LightGBM de p(producto natural \| estructura) (Morgan counts sin estéreo + descriptores), entrenado con 25k COCONUT/LOTUS/NPAtlas contra 25k enveda-180. Reordena 2–25 por `−1.5 ln(rank) + 0.35·clip(logit p)`. Toca el rank 1 solo si el líder parece sintético (p < 0.02, fuera de toda tabla NP) y hay un NP de tabla con p > 0.6 en los rangos 2–5. Compuerta: AUC ≥ 0.9 y mediana de p ≥ 0.6 en los 250 np-examples. | **+0.004** (0.501 → 0.505) | `dmitriigluzdov/...knowledge-table` (LOTUS + NPAtlas) y COCONUT |
| Filtro NIST ("nistclean") | kchuang | Quita de la librería externa las filas con "NIST" en `source_library` (regla 750330) | sin cambio medible | — |
| FRIGID e230 | kchuang | Inserta en rank 2 candidatos de novo con la fórmula del rank 1 y Tanimoto ≥ 0.6 al FP de MIST | sin score: la tabla FRIGID se precalculó para el test visible, así que **no sirve en el rerun** | tabla privada |

### 2.3 Fichas por notebook

| notebook | score | qué es | datos externos (licencia) | tiempo en Kaggle |
|---|---|---|---|---|
| `heliosli/public-inference-pipeline-v4-final` | **0.508** (según sachchidanandadaki; es el primero del Code tab por score; 140 votos) | La base 0.477 (busyaprime) más capas propias: **RR3**, re-ranker de isómeros de la misma fórmula (picos ↔ fragmentos de 1–2 cortes, GNN + transformer) con corrección por estructuras de train (el modelo puntúa las de train 0.34 SD por debajo, así que las "congela"); **CV-JOINT**, LightGBM conjunto sobre **todos los isómeros del tier PubChem de la fórmula del rank 1** + tablas NP + la lista, con features de FPNet fold-safe, canal `z+0.25·pop`, su **"RT"** (transformer de recuperación espectro→estructura propio) y pertenencia NP; cambia el rank 1 solo con margen ≥ 2.66 (91 % de acierto in-domain en desacuerdos); **M5**, juez de isómeros con ICE-T (ICEBERG) + MAGMa (profundidad 4) + 5 modelos M3; **FRIGID + E1** (de novo condicionado por la fórmula del rank 1 y su FP) en la **segunda T4** hasta 7.6 h; luego APEX y APRIOR | 6 datasets privados de heliosli (pesos de RT, ranker conjunto, M5 y FRIGID; procedencia no documentada en el notebook); los públicos del linaje | GPU **T4 ×2**; guardas de 7.6 h (FRIGID), 7.9 h (CV-JOINT) y 8.75 h (sesión) |
| `kozykappa/casmi26-lb-0-505` | 0.505 | stack 0.501 + NPX | knowledge-table (other) | T4; NPX ≤ 1,200 s |
| `goodpjw2008/...stack-npx-e180x-1-1-lb-0-505` | 0.505 | stack + NPX + E180X 1.1, con la tabla de **todos sus envíos y Δ** (§2.2) | extlib-gnps-full, fr3to25-clean, popularity-prior, … | T4; rerun de "varias horas" < 9 h; commit de 21–30 min |
| `ozertuu/0-498-...dual-neural-physical-isomer` | 0.501–0.505 | Lo mismo, reescrito en 14 secciones; dos scorers neurales (sanpier v1 + popwenman v80, mezcla 50/50 en z) | + kernel `popwenman/casmi26-scorer-train-v80` | T4 |
| `alexchilton/...68-arms` | 0.501 | Copia del stack 0.501 más **la tabla de 185 envíos**: de 68 brazos de un solo parámetro, 4 ganaron > +0.002 (máximo +0.006), 39 perdieron (peor −0.047). Su mejor puntaje subió sobre todo **copiando notebooks nuevos**, no ajustando. | igual | T4 |
| `omerfarukmerey/...aprior-stack-fr-after-p5-tail` | 0.500 | Mueve el FR después de P5 | igual | FR se salta pasadas 8.2 h |
| `kchuang/e274`, `e278` (nistclean), `e230-frigid-v6` | 0.498 / 0.500 / s.s. | Copias + filtro NIST; FRIGID con tabla del test visible | + `nakhun/casmi26-extlib2` | — |
| `mathleteutd/...aprior-base-peak-intensity-prior`, `...npx-e180x-aprior-weight-0-65` | s.s. (forks de 0.498/0.505) | APRIOR λ 0.65 + prior de intensidad del pico base | igual | — |
| `prvsiyan/casmi-fox-analog-propagation` | V4 **0.494** | **Reescritura del linaje 0.495 en código propio** (paquete `foxnet`), verificada etapa a etapa contra el original | igual | — |
| `backtracking/...clean-train-only-frnet-reranker-v2` | s.s. | FRNet re-entrenado solo con train | fr3to25-clean | budget FR 2,400 s |
| `gloriachen0816/casmi26-0510-trainret` | 0.488 (el "0.510" del título es un intento) | N-1c + retrieval de espectros de train (en otro stack, +0.000) | — | — |
| `sachchidanandadaki/casmi26` | s.s. | Base 0.508 de heliosli + APEX + APRIOR | + extlib-gnps-full, massbank | T4 ×2 |
| `lucifer19/ionwraith-v11`, `pablodiegoo/...starter-notebook`, `rishabhbafnaiiitd/...`, `koushikrudra/casmi26-with-180x`, `flexonafft/...anchored-spectral-network`, `dennis6886/...` | 0.495–0.505 | Recompilaciones del mismo stack, sin señal nueva | igual | — |
| Más votados antiguos (`inversion` de novo con 538 votos, `haideptry` cosine con 294, `dmitriigluzdov` datos y pipeline) | 0.1–0.465 | Ya analizados el 11-19 (`research/`) | — | — |

**Uso de datos** (25 notebooks): los 25 adjuntan `sanpier/casmi-spectrum-model-v1` (Apache-2.0, pesos sin entrenamiento verificable), `dmitriigluzdov/...popularity-prior` (44 GB), `...fold-safe-fpnet`, `...attributed-v4g-reproduction-assets` (CC BY-NC-SA, con copias de `prvsiyan/ranker-features` y `megayak/sim-ranker-rows` **sin generador**: riesgo de no reproducibilidad, ver `research/forum_digest.md` §5), además de `taeyangg4/extlib-gnps-full` (22), `taeyangg4/fr3to25-clean` (23) y `samartalwar/massbank` (23). heliosli tiene además 6 datasets privados.

## 3. Patrones entre los mejores y qué los separa

**Comunes al linaje 0.495–0.508:**

1. **Recall primero.** Usan varias fuentes de candidatos: pool, tier PubChem de 106 M, catálogos, estructuras generadas a partir de análogos y la cola P5. heliosli va más allá y puntúa **todos** los isómeros de PubChem de la fórmula del rank 1.
2. **El rank 1 es sagrado.** Todas las capas que ganaron bloquean el rank 1 (APRIOR, FR, P5, N-1c, NPX salvo su compuerta). Cada vez que una señal "mejor" pudo mover el líder, perdió:

| señal | Δ LB |
|---|---|
| APRIOR-G | −0.039 |
| N-1c sin bloqueo | −0.004 |
| peso neural en el rank 1: 0.5 / 1.0 | −0.024 / −0.113 |
| reranker de isómeros NX | −0.058 |
| prior de masa + isomer reranker | −0.020 |

3. **Explotar que el test es una campaña concreta.** Las ganancias recientes vienen de priors sobre la **población del test**, no del espectro:
   - extractos biológicos, luego productos naturales (E180X, NPX);
   - medidos en el mismo timsTOF que enveda-180, luego patrón de aductos e intensidad (APRIOR), exactitud de masa;
   - moléculas emparentadas dentro del mismo test (red N-1c).
4. **Librerías externas amplias con umbral laxo.** Coseno 0.80, porque el timsTOF real coincide con las referencias a cosenos más bajos que los de librería contra librería. Un umbral estricto es tan malo como no usarlas.
5. **Señales nuevas, no ajustes.** 68 brazos de un parámetro: 4 de ganancia > +0.002. Y **7 FPNet re-entrenados, mejores offline (+26.5 % de Tanimoto), perdieron todos en el LB** (−0.013 a −0.024).
6. **Fallar sin romper nada.** Cada capa reescribe `submission.csv` de forma atómica, con presupuesto de tiempo propio, y si falla deja la entrada intacta.

**Lo que separa a heliosli (0.508) de la pared de 0.505:**

- modelos propios entrenados en train;
- un ranker conjunto que **amplía la búsqueda a todos los isómeros de la fórmula**;
- un juez de isómeros con forward model;
- 2 GPUs.

Es el perfil más parecido a nuestra ruta.

**Lo que separa al top 15 (0.52–0.554):** desconocido, porque no publican. Indicios:

- envían muchísimo (~190 de media);
- llegaron a 0.484 cuando el público iba por 0.44 (foro 745072, 746302).

Si el privado tiene más clase 3 (hilo 755039), tendrán generación de estructuras con compuerta.

**Analogías de la biblioteca de write-ups** (job 2248145; detalle en `runs/2248145/topsol.md`):

- **Eedi 2024** (MAP@25, conceptos no vistos en train), puestos 3 y 4: calibrar el prior de "visto en train" contra "no visto" fue decisivo. Un multiplicador para que los no vistos ocupen ~75 % de los top, o los vistos por 0.40, dio +0.04 en el privado ([3.º](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551498), [4.º](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551559)).
  - Es la misma idea que E180X y la "corrección de estructuras de train" de heliosli: nuestro arnés siempre saca la verdad de train, y el test no.
- **LECR 2023** ([1.º](https://www.kaggle.com/competitions/learning-equality-curriculum-recommendations/discussion/394812)), **H&M 2022** ([1.º](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/discussion/324070), [2.º](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/discussion/324197)) y **OTTO**: unión de varios recuperadores, luego un GBDT ranker; el recall de candidatos manda. Es nuestra apuesta G.
- **Landmark Retrieval 2021**, 5.º puesto, [*bridged connections*](https://www.kaggle.com/c/landmark-retrieval-2021/discussion/275955): unir test e índice a través de imágenes de train dio +0.075–0.09. Es el análogo del D-L1 (anclas de train en la red test-test).
- **BMS 2021:** candidatos por beam search, filtro de validez con RDKit y re-ranking por verosimilitud media del ensemble. Es el patrón de "generar y luego juzgar" para c3.

## 4. Comparación con nuestro pipeline

(Según `reports/fase3_ltr_gen.md`, `reports/harness_v3.md`, `reports/fase3_fragscore.md` y `reports/fase3_portfolio.md`.)

| componente | linaje público / heliosli | nosotros | hueco |
|---|---|---|---|
| Pool | train + COCONUT + tier PubChem 106 M + catálogos | PubChem ∪ COCONUT ∪ train, prior propio | ≈ igual |
| Recall dentro de la ventana | varias fuentes; heliosli: todos los isómeros de PubChem de la fórmula del rank 1 | regla-500; G0 (regla ∪ encoder ∪ COCONUT, hasta 800 filas) +0.021 en el arnés, sin enviar | en curso (apuesta G) |
| Generación | Engine 1 (análogos + biotransformaciones) + P5; FRIGID (heliosli) | ediciones (`generate.py`) + decoder de novo | ≈ igual; sin medir en el LB |
| Espectro → estructura | FPNet + 4 LGBM + neural sanpier/v80; RT (heliosli) | encoder multi-cabeza (FP + InfoNCE) + LambdaRank | ≈ igual en concepto |
| Fragmentos | FR 3-25 (FRNet aprendido) + MetFrag-lite | `fragscore` como feature del LTR (+0.041 en el arnés) | cubierto |
| Forward model | ICEBERG/GLACIER en el top-40 de la misma fórmula; ICE-T en M5 | ICEBERG con fusión z +0.006 (59 % de cobertura en CPU) + juez J512 +0.011 | **cobertura** (CPU) |
| **Librería externa** | GNPS MULTIPLEX-SYNTHESIS (147k estructuras) + MassBank + MoNA; overlay a 0.80 | solo `train.parquet` (275,810 estructuras; GNPS aporta 45,750). MassBank + MoNA descargados: +~3k identidades | **falta MULTIPLEX** |
| **Prior de aductos (APRIOR)** | sí | no (el aducto entra en el encoder, pero el *patrón de aductos registrados* por molécula, no) | **falta** |
| **Prior de producto natural / sintético** | E180X + NPX | `in_coconut` (que en el arnés es un atajo); nada que penalice enveda-180 | **falta** |
| Red test-test | N-1c + D-L1, rank 1 bloqueado | probada como feature del LTR: sin ganancia en el arnés (que no simula series de congéneres del test) | sin probar en el LB |
| Prior de popularidad | `pop` 0.15 + bonos NP, LOTUS, sinónimos y depositante | `pop`, `log_nsid`, `log_npmid`, `in_coconut` | parcial |
| Composición | leader-safe: las señales nuevas solo tocan 2–25 | el LTR y la fusión z tocan el rank 1 (c1 −0.003 con juez + ICEBERG) | **regla a adoptar** |
| Hardware de Kaggle | T4 (heliosli T4 ×2) | CPU (4,338 s para 400 moléculas) | GPU sin usar |
| Reproducibilidad | depende de pesos e intermedios de terceros, algunos sin generador | 100 % propio | **ventaja nuestra** |

## 5. Qué copiar o adaptar (priorizado)

Convenciones:

- **Ganancia:** el Δ del LB medido por el linaje (sobre una base de 0.495–0.501) y lo que razonablemente esperamos nosotros, partiendo de 0.301.
- **Clases:** las del arnés v3.2 (c1, c2pop, c2′, c2″, c3).
- **Reglas:** todo se reimplementa con código del repo. **No** se usa ningún peso, tabla ni dataset de otro participante. Lo nuevo se registra en `data/external/SOURCES.md`.

| # | qué | ganancia esperada (razonada) | días | riesgo | ¿cumple reglas? datos / licencia | clases |
|---|---|---|---|---|---|---|
| 1 | **Prior de producto natural frente a sintético (E180X + NPX propios).** (a) Las estructuras cuya única fuente en train es enveda-180, `pluskal_ms2` o `drug_plus` y que no están en COCONUT van al final de la lista; (b) LightGBM de p(NP \| Morgan counts + descriptores) entrenado con COCONUT frente a enveda-180, aplicado en 2–25 (`−1.5 ln r + 0.35 logit p`), con la compuerta de rank 1 de NPX. | Linaje: +0.004 (NPX) + 0.001–0.003 (E180X) sobre 0.501. **Para nosotros probablemente más**: el LTR se entrenó en un arnés donde la verdad *siempre* es de train, y nada le dice que el 66 % de las estructuras de train (180k de enveda-180) son sintéticas que casi nunca serán respuesta. Estimado: +0.005–0.015. **Diagnóstico barato previo:** % de rank 1 de nuestro modelo en c2′/c2″ que son solo-enveda-180 y no NP. | 1 | El arnés está sesgado (c2′ sale de COCONUT ∩ train, así que un feature NP luce de más; foro 743254: "las flags de DBs curadas lucen bien en holdout y perjudican en el LB"). Por eso va como **regla post-LTR con los pesos del linaje**, no como feature, y se confirma con 1 submission de diagnóstico. | Sí: `train.parquet` + COCONUT (CC0, ya en `SOURCES.md`). LOTUS (CC0) y NPAtlas (CC BY 4.0, aceptado por el host en 745072/750252) **requieren tu OK** para descargarlos; se puede empezar sin ellos. | c2pop, c2′, c2″, c3 |
| 2 | **Librería externa GNPS MULTIPLEX-SYNTHESIS-LIBRARY-ALL** (+ MassBank/MoNA ya bajados) dentro de nuestra librería espectral (`lib_cos` y análogos), más un **overlay de rank 1**: coseno ≥ 0.80, ≥ 4 picos, ≤ 10 ppm + 0.002 Da, salvo match propio ≥ 0.90; banda 0.72–0.80 → rank 2. Identidad por IK14; filas NIST fuera (`casmi/extlib.py` ya lo hace). | Linaje: on/off **+0.007**, umbral 0.85→0.80 **+0.006**. Para nosotros: train tiene 45,750 estructuras de GNPS frente a las 147k del paquete MULTIPLEX, del orden de 100k identidades nuevas (MassBank + MoNA aportaron ~3k). Estimado: +0.005–0.010 (más si parte del "c2" oculto es c1 en esta librería). | 1–1.5 | El arnés no lo mide (las verdades de holdout también estarían en la librería nueva; hay que excluirlas por identidad). Promociones erróneas: 9 de 11 en un held-out de kchuang y, aun así, positivo en el LB. Descarga de ~1–2 GB (MGF). | Sí: GNPS con depósitos CC0 (confirmar la licencia de esa librería en GNPS). **Requiere tu OK** (recurso externo nuevo). No se usa el paquete de taeyangg4: se reconstruye desde GNPS. | c1 (y "c2" que pasan a c1) |
| 3 | **APRIOR propio + intensidad del pico base.** LightGBM por aducto en enveda-180 (Morgan counts r2 1,024 + SMARTS ácido/base + descriptores), más un regresor por aducto del log de la intensidad del pico base. Primero como reordenamiento 2–25 con `−1.5 ln r + 0.5·LL`; después, como feature del LTR (LL y p por aducto). | Linaje: **+0.003** con el rank 1 bloqueado; offline separa la verdad del 68–70 % de sus isómeros de la misma fórmula. Es una señal **ortogonal al espectro** justo donde está nuestro hueco (isómeros). Estimado: +0.003–0.008. | 1 | En el arnés, los patrones de aductos de c2′/c2″ salen de librerías no timsTOF: hay que medirlo con consultas tipo enveda-180 (c2b) o con un muestreo de aductos como el del test. Moverlo en el rank 1 costó −0.039 en el linaje. | Sí: solo `train.parquet` | c2pop, c2′, c2″, c3 |
| 4 | **Composición leader-safe** para todas las señales nuevas (juez J512, ICEBERG, APRIOR, NPX, red): actúan en los rangos 2–25 y el rank 1 cambia solo con margen alto (estilo CV-JOINT: 91 % de acierto en desacuerdos por encima del umbral) o por regla de datos (E180X). | Evita pérdidas que en el linaje fueron de −0.004 a −0.113. En el arnés: comparar "rank 1 libre" contra "bloqueado" en la fusión actual (+0.015, c1 −0.003). Estimado: protege 0.005–0.02 y recupera c1. | 0.5 | Bajo. Con nuestro LTR más débil, el líder lleva menos evidencia que en el linaje: medir antes de fijar. | Sí | c1, todas las c2 |
| 5 | **Red test-test N-1c + D-L1 como post-proceso** (receta exacta: coseno modificado ≥ 0.6 y ≥ 6 picos, w⁴·Tanimoto al top-5 de los vecinos, `z(−log r) + 0.35·z`, rank 1 bloqueado, anclas de train en 2 pasos). | Linaje: +0.004–0.006 en total. Nuestro intento anterior era un *feature* del LTR medido en un arnés sin series de congéneres. Estimado: +0.003–0.006. **Solo se puede decidir con el LB** (1 submission de diagnóstico). | 0.5–1 | λ 0.5 ya pierde: el ajuste fino es peligroso. | Sí: el host permite el procesamiento transductivo (752297, 751373) | c2′, c2″, c3 |
| 6 | **Recall al estilo CV-JOINT:** puntuar con el LTR *todos* los isómeros de PubChem de la fórmula del rank 1 (y de la 2.ª fórmula), no solo la ventana regla-500. | Ya medido como G0: +0.021 en el arnés (c2′ +0.046, c2″ +0.055); 31–36 % de las verdades de c2 caen fuera del top-100. Es lo que separa a heliosli de la pared de 0.505. | 1 (en curso) | Tiempo de inferencia (miles de filas por molécula). | Sí | c2′, c2″ |
| 7 | **Kernel con GPU (T4 o T4 ×2)** para ICEBERG/juez sobre todas las filas del top y para el decoder de novo. | En el linaje, cada vez que el forward model cubrió más moléculas: +0.008 (hilo 752356). Hoy nuestro ICEBERG cubre el 59 % de las filas. Estimado: +0.003–0.008 sobre la fusión actual. | 1–2 | Kaggle usa CUDA y nosotros entrenamos en ROCm (los pesos de torch son portables). Cuota semanal de GPU de Kaggle: **sin verificar** si el rerun la consume. | Sí (pesos MSG de ICEBERG aprobados en 744338/749217) | c2′, c2″, c3 |
| 8 | **Prior de documentación más completo:** bono por pertenencia NP, 0.5·ln(1+sinónimos), depositante librería espectral (+0.5, **sin NIST MSDC**: pregunta abierta en 760328) y peso 0.15. | Linaje: +0.008 en un replay del panel, LB no aislado. Estimado: +0.000–0.005, sobre todo en c2pop. | 1 | Trampa del prior de popularidad (+0.50 en CV y +0.075 en el LB, 748068); el arnés lo sobreestima. | Sí: PubChem FTP (dominio público), CID-Synonym-filtered y SID-source. Descarga nueva: **requiere tu OK** | c2pop |
| 9 | UNIQ (una estructura por molécula) | Linaje: +0.000 en 4 envíos | 0.25 | — | Sí | — (no prioritario) |
| 10 | FRIGID / MIST de novo | Sin ganancia demostrada en el LB por nadie; heliosli lo usa con compuerta | 2–3 | Alto (tiempo, GPU, c3 pesa ~0.1 en v3.2) | Sí (checkpoints CC BY-NC aprobados en 746430/748882) | c3 |

**Lo que NO hay que copiar:**

- Tunear umbrales y pesos sobre el LB público: el ruido es ±0.002 por corrida y 1 molécula vale 0.004.
- Juzgar un encoder o FPNet nuevo por métricas offline (7 de 7 perdieron en el LB). Aplica a nuestra apuesta B: decidir solo con el arnés v3.x y con IC.
- Cualquier dataset del linaje (`dmitriigluzdov/*`, `sanpier/*`, `taeyangg4/*`, `prvsiyan/*`, ni los privados de heliosli): son intermedios o pesos de terceros.

**Orden recomendado** (cabe en ~4 días de trabajo en paralelo con la cartera):

1. **Día 1:** el diagnóstico de la idea 1 (cuántos rank 1 son sintéticos de enveda-180) y la idea 4 en el arnés.
2. **Días 1–2:** las ideas 1 y 3 como reglas 2–25.
3. **Con tu OK:** la descarga GNPS MULTIPLEX de la idea 2.
4. **Una submission de diagnóstico por idea** que el arnés no pueda medir (1, 2, 5), siempre sobre la mejor submission enviada y con una sola diferencia.

## 6. Huecos y URLs para leer a mano

**Lo que no se pudo averiguar:**

- Qué hacen los equipos del top 15 (0.52–0.554): no publican notebooks y `team-submissions` solo da id, fecha y score.
- El score oficial de cada notebook: la CLI no lo expone. Los scores de arriba salen de títulos y textos de los propios autores.
- El contenido y la procedencia de los 6 datasets privados de heliosli (RT, ranker conjunto, M5, FRIGID-E1). Tampoco si su 0.508 es reproducible: flexonafft ya advirtió el 11-19 de "pesos demo" en sus datasets públicos.
- La licencia exacta de GNPS MULTIPLEX-SYNTHESIS-LIBRARY y si contiene registros derivados de NIST: hay que confirmarlo en GNPS antes de la idea 2.
- Si el rerun de una submission consume la cuota semanal de GPU de Kaggle (idea 7).
- La proporción de clases del test oculto: el host no la revela; las estimaciones están en `research/forum_digest.md` §2.2.
- La CLI no da acceso a las discusiones.

**URLs para leer:**

- Foro, el único hilo enlazado desde los notebooks nuevos: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/749251 (RRF con top-1 protegido y split S2 de enveda-180 como proxy de c2).
- Reglas citadas por los notebooks: hilos **750330** (NIST y derivados; base del filtro "nistclean"), **748882** y **756893** (reproducibilidad), **752297** (transductivo permitido), **760328** (flag de depositante NIST en el prior de popularidad).
- Para revisar hilos nuevos desde el 11-19 (el digest local es del 11-19), usar la URL base: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion?sort=recent-comments
- Notebooks con la mejor documentación de "qué movió el LB":
  - https://www.kaggle.com/code/goodpjw2008/enveda-casmi-stack-npx-e180x-1-1-lb-0-505 (todas las Δ de APRIOR, UNIQ y E180X; figuras C–H)
  - https://www.kaggle.com/code/alexchilton/casmi26-0-501-what-moved-the-board-68-arms (185 envíos)
  - https://www.kaggle.com/code/kozykappa/casmi26-lb-0-505 (NPX)
  - https://www.kaggle.com/code/heliosli/public-inference-pipeline-v4-final (0.508; RR3, CV-JOINT, M5, FRIGID)
  - https://www.kaggle.com/code/prvsiyan/casmi-fox-analog-propagation (reescritura propia del linaje: modelo de cómo hacerlo reproducible)
- Dataset para reconstruir la librería externa: https://www.kaggle.com/datasets/taeyangg4/casmi26-extlib-gnps-full. Leer su `BUILD.json` solo como receta; la fuente es GNPS (`MULTIPLEX-SYNTHESIS-LIBRARY-ALL`).
- Referencias citadas en los notebooks: https://arxiv.org/abs/2606.29161, https://doi.org/10.1021/acs.analchem.3c04654, https://doi.org/10.1093/nar/gkae1059.
- Biblioteca de write-ups: Eedi [551498](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551498) y [551559](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551559) (prior de visto/no visto); Landmark 2021 [275955](https://www.kaggle.com/c/landmark-retrieval-2021/discussion/275955) (*bridged connections*).

**Artefactos de este análisis** (no versionados):

| ruta en `$CASMI_ROOT/runs/` | contenido |
|---|---|
| `2248143/lb/` | LB completo en CSV y top-100 |
| `2248143/lists/` | 15 listados de kernels |
| `2248143/teams/` | submission pública del top-30 |
| `2248147/kernels/` | 25 notebooks + `kernel-metadata.json` |
| `2248147/sources.tsv`, `2248147/datasets/` | fuentes y metadata de los datasets |
| `2248147/search/` | búsquedas de datasets |
| `2248145/topsol.md` | write-ups análogos |
| `2248149/train_libs.tsv` | `ingest_lib` de train |

Jobs: `jobs/intel_probe.slurm`, `jobs/intel_lists.slurm`, `jobs/intel_pull.slurm`, `jobs/intel_topsol.slurm` (+ `jobs/intel_topsol.py`), `jobs/intel_trainlibs.slurm`.
