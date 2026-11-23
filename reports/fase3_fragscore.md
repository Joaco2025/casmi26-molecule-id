# Fase 3 — Fragmentación in silico (MetFrag-style) como feature del LTR (2026-11-22)

**Resultado.** Una familia de features de explicación del espectro por fragmentación in silico (`casmi/fragscore.py`, sin popularidad) añadida a G-nopop sube **lb_v31 de 0.345 a 0.383** en el arnés v3.1 (holdout_v31_s0..4, 4,225 moléculas):

- **G-nopop-frag-top100** (features solo en las 100 mejores filas de G-nopop): lb_v31 **+0.041 [IC95 +0.034, +0.049] frente a `ltr_gen_v1_g_nopop`** y +0.038 [+0.030, +0.045] frente a G-nopop reentrenado con los mismos datos.
- **G-nopop-frag** (features en todas las filas): +0.038 [+0.031, +0.046] y +0.034 [+0.027, +0.042].
- La ganancia está en c2″ (+0.112) y c2′ (+0.035–0.046), justo el isómero impopular; c3 +0.001 a +0.012; c1 ≈ 0.
- Coste: 1.0 s/molécula en un núcleo (todas las filas) o **0.19 s/molécula** (top-100).

Modelos guardados (dirs nuevos): `data/artifacts/ltr_gen_frag_v1` (G-nopop-frag) y `data/artifacts/ltr_gen_frag_v1_top100` (G-nopop-frag-top100 + su ranker de primera etapa en `topn_ranker/`). **Recomendado: top-100**, que es más barato y no peor (pares abajo).

## Diseño (`casmi/fragscore.py`)

- **Fragmentos:** piezas conexas que quedan al quitar un conjunto S de ≤ 3 enlaces del grafo de átomos pesados (cada átomo lleva sus H implícitos).
  - Un enlace de anillo solo separa algo junto con otro enlace del mismo sistema de anillos: la apertura de un anillo cuesta 2 cortes. La enumeración poda S para que cada sistema de anillos aporte 0 o ≥ 2 enlaces.
  - **Como mucho dos eventos de ruptura** (un puente, o una apertura de anillo de 2–3 enlaces): no se enumeran tres puentes (equivale a la profundidad 2 de MetFrag). Con más de 110 enlaces, como mucho 2 cortes.
  - Penalización del fragmento = suma de las energías de disociación (kJ/mol / 100, tabla de promedios de libro) de los enlaces de su frontera; por masa distinta (redondeo 1e-5 Da) se guarda la mínima. La molécula entera es un fragmento con penalización 0.
  - Enumeración y unión-búsqueda en numba (`_enumerate`, `_process`).
- **Iones:** fragmento neutro + portador (H⁺; −H⁺ en modo negativo; también Na⁺/K⁺ para esos aductos) + k H, |k| ≤ 2 (0.5 de penalización por H).
- **Picos:** finitos, > 0, ≥ 1 % del pico base, los 50 más intensos; se ignoran los ≥ precursor − 0.5 (precursor sin fragmentar). Un pico se explica si hay un ion a ≤ max(15 ppm, 0.002 Da); se usa el de menor penalización.
- **Features** (promedio sobre los espectros de la molécula; ninguna usa popularidad, bases de datos ni `in_train`):

| feature | definición |
|---|---|
| `fs_int` | fracción explicada de la intensidad relativa |
| `fs_sqrt` | fracción explicada de √intensidad |
| `fs_peaks` | fracción de picos explicados |
| `fs_top5` | fracción de los 5 picos más intensos explicados |
| `fs_score` | Σ_expl w·exp(−pen/5) / Σ w, con w = √I·(m/z)^0.6 (estilo MetFrag, ponderado por energía de enlace) |
| `fs_pen` | penalización media (ponderada por √I) de los picos explicados |
| `fs_decoy` | `fs_sqrt` con los picos desplazados +7 y −13 Da (nivel de azar de ese conjunto de fragmentos, mismo defecto de masa) |
| `fs_excess` | `fs_sqrt − fs_decoy` |
| `fs_nfrag` | log1p(nº de masas de fragmento distintas) |
| `*_rel`, `*_rk` | para fs_int, fs_sqrt, fs_top5, fs_score, fs_excess: x − max(x) y rango descendente (0 = mejor) dentro de la lista puntuada (pool + generados) |

- **Caché:** tablas de fragmentos LRU por SMILES y tablas de iones por (SMILES, portadores).
- **Tests:** `tests/test_fragscore.py` (16): masas a mano (etanol, ciclohexano, tolueno, metilciclohexano, isobutano), penalizaciones, H-shift, modo negativo, tolerancia, promedio de espectros, NaN, separación de isómeros (propan-1-ol vs propan-2-ol), caché, relativos. `tests/test_train_ltr_frag.py` (máscara top-N).

## Tiempo

| medición | job | resultado |
|---|---|---|
| primera versión (con 3 puentes), 500 moléculas honest | 2247956 | 1.85 s/molécula (p95 7.1), 2.6 ms/candidato |
| versión final (≤ 2 eventos), mismas 500 | 2247967 | **0.90 s/molécula** (p95 2.5), 1.3 ms/candidato; c1 0.51 s, c2 1.17 s, c3 1.27 s, c2b 0.66 s |
| dataset completo, 5.87 M filas (8,450 moléculas, pool top-500 + generados) | 2247968 | 105 s de pared con 64 núcleos |
| v3.1, caché fría por molécula (como una molécula de Kaggle), 643 filas/molécula | 2247970 | **todas las filas 1.02 s** (p95 2.90); **top-100 0.19 s** (p95 0.57) |

En v3.1, `t_base` (candidate_frame + generación) es 7.2 s/molécula: el fragmentador añade un 14 % (todas las filas) o un 3 % (top-100).

**Proyección a Kaggle** (4 CPU). El log del kernel v6 (`reports/lb_log.md`, submission 58744287) da 4,338 s en Kaggle para las 400 visibles, frente a 672 s en yuca: Kaggle es ~6.5× más lento por molécula. Con ese factor:

| variante | yuca, 1 núcleo | Kaggle, 1,200 moléculas / 4 CPU | Kaggle, 400 moléculas |
|---|---|---|---|
| todas las filas | 1.02 s/mol | 1,200 × 1.02 × 6.5 / 4 ≈ **33 min** | ≈ 11 min |
| top-100 | 0.19 s/mol (+ una predicción LightGBM extra, ms) | ≈ **6 min** | ≈ 2 min |

- La compilación de numba es de unos segundos por proceso. En Kaggle el dataset es de solo lectura, así que conviene `NUMBA_CACHE_DIR=/kaggle/working/numba_cache`.
- La cola pesada son las moléculas > 110 enlaces (glicósidos): ahí la enumeración baja a 2 cortes.
- Si hiciera falta recortar más, top-50 bajaría a ~0.1 s/molécula. No lo medí.

## Resultados

### OOF en v2/v2h (job 2247969, `reports/ltr_frag_v1.json`)

Mismos datos, folds y protocolo que `train_ltr_gen.py`: pool top-500 de `ltr_data_enc_2247113` + generados de edición de los jobs 2247867/8; se entrena con honest y se predice OOF. G-nopop reproduce exactamente las best_iteration del job 2247935 ([174, 274, 309, 433, 416]).

| config (honest) | c1 | c2 | c2b | c3 | lb_est | lb_v3 | lb_v3 vs G-nopop [IC95] |
|---|---|---|---|---|---|---|---|
| G-nopop | 0.9049 | 0.5064 | 0.5266 | 0.0648 | 0.4070 | 0.3016 | — |
| G-nopop-frag | 0.9107 | 0.5372 | 0.5937 | 0.0721 | 0.4410 | 0.3151 | +0.0134 [+0.0079, +0.0186] |
| G-nopop-fragbase (sin rel/rk) | 0.9133 | 0.5307 | 0.5822 | 0.0779 | 0.4385 | 0.3171 | +0.0155 [+0.0095, +0.0213] |
| G-nopop-frag-top100 | 0.9115 | 0.5331 | 0.5918 | 0.0736 | 0.4408 | 0.3149 | +0.0133 [+0.0077, +0.0187] |

- **G-nopop-frag frente a G-nopop, por clase (honest):** c1 +0.006 [−0.003, +0.017], c2 +0.031 [+0.016, +0.046], **c2b +0.067 [+0.054, +0.080]**, c3 +0.007 [+0.001, +0.014].
- **Variante std:** mismo cuadro, lb_v3 +0.015 [+0.010, +0.020].
- **Importancia (gain):** `fs_score_rk` es la 4.ª feature de G-nopop-frag, tras analog_rel, in_coconut y nb_tani_max. En top-100, `fs_score_rel` es la 1.ª.

### Arnés v3.1 (job 2247970, `reports/frag_v31_v1.json`, `_rows.parquet`)

Cada molécula se procesa una vez: candidate_frame → análogos → `pool_gen_frame` (pool top-500 + generados de edición, 5 s) → fragmentos de todas las filas. Todos los modelos puntúan las mismas filas (comparación pareada). La referencia es `ltr_gen_v1_g_nopop` (G-nopop-v1, el modelo desplegado); G-nopop es su reentrenamiento con los datos reconstruidos.

| config | c1 | c2′ | c2″ | c3 | lb_v31 (sd semillas) | vs G-nopop-v1 [IC95] | vs G-nopop [IC95] | lb_v3 vs G-nopop-v1 [IC95] |
|---|---|---|---|---|---|---|---|---|
| G-nopop-v1 | 0.9365 | 0.3699 | 0.3372 | 0.0799 | 0.3416 (0.003) | — | −0.003 | — |
| G-nopop | 0.9356 | 0.3763 | 0.3372 | 0.0837 | 0.3450 (0.004) | +0.0034 [−0.0006, +0.0077] | — | +0.0039 [+0.0002, +0.0079] |
| G-nopop-frag | 0.9414 | 0.4108 | 0.4494 | 0.0844 | 0.3794 (0.008) | **+0.0378 [+0.0312, +0.0455]** | +0.0344 [+0.0274, +0.0415] | +0.0144 [+0.0089, +0.0203] |
| G-nopop-fragbase | 0.9397 | 0.4183 | 0.4165 | 0.0903 | 0.3775 (0.007) | +0.0359 [+0.0296, +0.0427] | +0.0325 [+0.0256, +0.0393] | +0.0197 [+0.0143, +0.0254] |
| **G-nopop-frag-top100** | 0.9337 | 0.4161 | 0.4490 | 0.0917 | **0.3826** (0.010) | **+0.0410 [+0.0339, +0.0486]** | +0.0376 [+0.0303, +0.0452] | +0.0191 [+0.0132, +0.0253] |

**Por clase, frente a G-nopop-v1:**

| clase | G-nopop-frag | G-nopop-frag-top100 |
|---|---|---|
| c1 | +0.005 [−0.000, +0.011] | −0.003 [−0.010, +0.003] |
| c2′ | +0.041 [+0.024, +0.059] | +0.046 [+0.029, +0.066] |
| c2″ | +0.112 [+0.095, +0.129] | +0.112 [+0.095, +0.129] |
| c3 | +0.005 [−0.001, +0.010] | +0.012 [+0.006, +0.019] |

**Pares** (job 2247992, `reports/frag_v31_v1_pairwise.json`):

| comparación | lb_v31 | lb_v3 | por clase |
|---|---|---|---|
| top100 − frag | +0.003 [−0.001, +0.008] | +0.005 [+0.001, +0.009] | c1 −0.008 [−0.018, −0.000], c3 +0.007 [+0.002, +0.013] |
| fragbase − frag | −0.002 [−0.007, +0.003] | +0.005 [+0.001, +0.010] | c2″ −0.033 [−0.045, −0.021]: los relativos ayudan entre isómeros |
| top100 − fragbase | +0.005 [−0.000, +0.011] | −0.001 | |

**Rango mediano de la verdad dentro de su lista por `fs_score`** (0 = mejor, ~643 filas): c2″ 3, c2′ 39, c3 56, c1 93. La señal es fuerte donde la estructura es drug-like o simple (c2″ sale de train, `enveda-180`) y más débil en los productos naturales grandes, lo esperable para una fragmentación combinatoria.

**Proyección al LB** (regla del arnés v3: LB ≈ 0.250 + Δ frente a la regla): +0.04 de lb_v31 sobre G-nopop. Con pesos v3, que no ven c2″, es +0.019. Lectura prudente: **+0.02 a +0.04** sobre lo que dé G-nopop (submission 58744287, pendiente).

### Cautelas

- c2″ sale de train (química drug-like, `enveda-180`): la fragmentación combinatoria funciona mejor ahí que en productos naturales grandes. La ganancia en c2′ (productos naturales sin espectros) es la más representativa del test oculto: +0.04.
- c1 es in-sample para todos los LTR (las mismas 245 moléculas), igual que antes.
- `in_coconut` sigue en el conjunto de features de G-nopop (definición heredada de `POP_FEATURES`; no lo cambié).
- Las features dependen de la tolerancia (15 ppm, 0.002 Da) y de la tabla BDE. No hice barrido: es un experimento barato si se quiere más.

## Receta de integración en `infer.py` (no es mío)

Variante recomendada: `data/artifacts/ltr_gen_frag_v1_top100`. Es un `LTRModel` con FRAG_FEATURES; `topn_ranker/` es su G-nopop de primera etapa y `frag.json` guarda `scorer` y `topn`.

1. **Asset:** copiar el dir como `ltr_gen/` del dataset (o `ltr_gen_frag/` con su propia rama en la cascada). Se carga `LTRModel.load(dir)` y `LTRModel.load(dir/topn_ranker)`, y se lee `frag.json`.
2. **Por molécula, en el worker** (en `casmi.gen_rank`, tras `pool_gen_frame`; hoy `ltr_gen_order`):
   ```python
   both = pool_gen_frame(frame, neigh, group, ltr.k, enc_probs, exclude_ident, time_budget, top_n)
   sc0 = ranker.predict(both)                                   # topn_ranker (G-nopop)
   sel = np.zeros(len(both), bool); sel[np.argsort(-sc0, kind='stable')[:topn]] = True
   fr = SCORER.score(both['smiles'].to_numpy()[sel].tolist(), group)   # FragScorer(**frag['scorer']), uno por proceso
   vals = np.full((len(both), len(FRAG_BASE)), np.nan); vals[sel] = fr.to_numpy()
   both[FRAG_BASE] = vals
   both = add_frag_relative(both, ['_grp'])
   order = order_from_scores(first, both, ltr.predict(both))
   ```
   Es exactamente `scripts/eval_frag_v31.py::process` + `with_frag`. Para la variante sin top-N (`ltr_gen_frag_v1`): `fr = SCORER.score(all smiles)` sin máscara.
3. **Respaldo:** cualquier excepción del paso de fragmentos → orden de `topn_ranker` (G-nopop) y, si no, la cascada actual (`ltr_enc` → regla).
4. **Entorno:** `NUMBA_CACHE_DIR` escribible. `casmi/fragscore.py` solo necesita rdkit, numpy, pandas y numba, ya presentes. El padre no necesita importar lightgbm.
5. **Paridad:** comparar, sobre holdout_v2h_s0, las features de `frag_features.py` (`runs/2247968/frag`) con las del camino de inferencia (mismas filas, `exclude_ident`), como `check_gen_parity.py`. Las features son deterministas dados SMILES y espectros. La generación con `time_budget` no lo es, pero eso ya lo maneja la paridad sin presupuesto.
6. **De novo (GD):** `frag_features.py` ya calculó las features también para las filas `gen_source=1` (`runs/2247968/frag`, clave `variant, seed, molecule_id, smiles`). Para un GD-nopop-frag basta unirlas en el entrenador GD con `add_frag_relative` sobre la lista puntuada.

## Archivos y jobs

- **Código:** `casmi/fragscore.py`, `scripts/frag_features.py`, `scripts/train_ltr_frag.py` (importa `train_ltr_gen.py` sin modificarlo), `scripts/eval_frag_v31.py`.
- **Jobs:** `jobs/casmi_frag_features.slurm`, `jobs/casmi_ltr_frag.slurm`, `jobs/casmi_frag_eval_v31.slurm`, `jobs/casmi_frag_pairwise.slurm`.
- **Tests:** `tests/test_fragscore.py`, `tests/test_train_ltr_frag.py`.

| job | qué |
|---|---|
| 2247952 / 2247954 | tests rojo / verde |
| 2247956 / 2247967 | timing v1 / final |
| 2247958 | features v1, cancelado: obsoleto tras el límite de 2 eventos |
| 2247968 | features finales (`runs/2247968/frag`, 5.87 M filas) |
| 2247969 | OOF + modelos (`runs/2247969/models`) |
| 2247970 | v3.1 |
| 2247992 | pares |
| 2247993 | suite completa: 362 tests en verde |

## Fase 3d — de novo (GD), compuerta de producción y variante con pop (2026-11-23)

**Qué se entrenó.**

- **GD-nopop-frag-top100:** los mismos datasets que GD-nopop (2247867/8, con las filas de novo `gen_source=1` y `DN_FEATURES`; job 2248051).
- **G-frag-top100:** features de G *con* pop + frag (job 2248050).
- Cada modelo top-N tiene su primera etapa en `topn_ranker/`: GD-nopop y G, entrenados aquí.

**Evaluación en v3.1** (job 2248052, `reports/frag_v31_v2.json`):

- Las filas de novo se añaden como en el stage C de `infer`: `gd_payload` + `append_denovo`, con los candidatos de novo v3.1 del job 2247884 (`runs/2247884/gen_eval/cands.parquet`).
- **GDgate*** = compuerta de producción: el modelo GD sobre pool + ediciones + las **25** mejores de novo (por lp) donde `lib_cos_max < 0.5`; en el resto, el orden G. La compuerta se abre en el 45 % de las moléculas (69 % de c3, 70 % de c2′, 3 % de c1).

### v3.1 (4,225 moléculas; IC por clúster)

| config | c1 | c2′ | c2″ | c3 | lb_v31 | vs G-nopop-frag-top100 | vs GD-nopop | lb_v3 vs G-nopop-frag-top100 |
|---|---|---|---|---|---|---|---|---|
| G-nopop2 (`ltr_gen_v2_g_nopop`) | 0.9356 | 0.3763 | 0.3372 | 0.0837 | 0.3450 | −0.0374 [−0.0450, −0.0302] | −0.0065 | −0.0151 |
| GD-nopop (`ltr_gen_v2_gd_nopop`) | 0.9364 | 0.3752 | 0.3261 | 0.1107 | 0.3516 | −0.0309 [−0.0392, −0.0227] | — | +0.0007 [−0.0080, +0.0092] |
| GDgate (GD-nopop / G-nopop2) | 0.9359 | 0.3796 | 0.3326 | 0.1019 | 0.3514 | −0.0311 | −0.0002 [−0.0025, +0.0022] | −0.0034 |
| G-nopop-frag-top100 (`ltr_gen_frag_v1_top100`) | 0.9337 | 0.4156 | 0.4490 | 0.0917 | 0.3824 | — | +0.0309 [+0.0227, +0.0392] | — |
| **GD-nopop-frag-top100** | 0.9360 | 0.4123 | 0.4301 | **0.1169** | **0.3863** | +0.0039 [−0.0011, +0.0087] | **+0.0347 [+0.0270, +0.0426]** | **+0.0143 [+0.0079, +0.0210]** |
| **GDgate-frag-top100** (GD-nopop-frag-top100 / G-nopop-frag-top100) | 0.9351 | 0.4142 | 0.4379 | 0.1084 | 0.3855 | +0.0031 [−0.0014, +0.0075] | +0.0339 [+0.0262, +0.0420] | +0.0097 [+0.0035, +0.0159] |
| G-frag-top100 (con pop) | 0.9493 | 0.3913 | 0.4509 | 0.0863 | 0.3745 | −0.0079 [−0.0143, −0.0012] | +0.0229 [+0.0134, +0.0324] | −0.0076 [−0.0135, −0.0015] |
| G (con pop) | 0.9483 | 0.3435 | 0.3436 | 0.0821 | 0.3359 | −0.0465 | −0.0157 | −0.0231 |

**Por clase, frente a G-nopop-frag-top100:**

- GD-nopop-frag-top100: **c3 +0.025 [+0.015, +0.036]**, c2″ −0.019 [−0.027, −0.011], c2′ −0.003 (n.s.), c1 +0.002 (n.s.).
- GDgate-frag-top100: c3 +0.017 [+0.007, +0.027], c2″ −0.011 [−0.018, −0.005].
- G-frag-top100 (con pop): c1 +0.016 [+0.007, +0.027], c2′ −0.024 [−0.041, −0.008], c2″ +0.002 (n.s.), c3 −0.005 (n.s.).

### OOF en v2h (honest; lb_est = `mrr_lb_est` viejo)

| comparación | lb_v3 | lb_est | c2b | c2 |
|---|---|---|---|---|
| GD-nopop-frag-top100 − GD-nopop (2248051) | +0.0155 [+0.0093, +0.0215] | +0.0360 [+0.0288, +0.0430] | +0.0687 [+0.0544, +0.0830] | +0.034 |
| **G-frag-top100 − G-nopop-frag-top100** (2248050) | +0.0169 [+0.0103, +0.0232] | **+0.0161 [+0.0100, +0.0223]** | **+0.0352 [+0.0242, +0.0468]** | +0.062 [+0.045, +0.079] |
| G-frag-top100 − G | +0.0048 [−0.0005, +0.0100] | +0.0304 [+0.0240, +0.0371] | +0.0619 [+0.0486, +0.0762] | +0.003 |
| G − G-nopop | +0.0254 | +0.0196 | +0.0386 | +0.085 |

Niveles (honest):

| modelo | lb_est | c2b | lb_v3 |
|---|---|---|---|
| G-nopop-frag-top100 | 0.4408 | 0.5918 | 0.3149 |
| G-frag-top100 | **0.4570** | **0.6270** | 0.3318 |
| GD-nopop-frag-top100 | 0.4481 | 0.5890 | 0.3279 |

### Lectura

- **El fragmentador suma lo mismo con o sin de novo:** GD-nopop-frag-top100 vs GD-nopop da lb_v31 +0.035 [+0.027, +0.043]. La parte de novo añade c3 (+0.025) y resta algo de c2″. En lb_v31 la combinación es la mejor (0.3863), pero frente a G-nopop-frag-top100 la diferencia no es significativa (+0.004, IC toca 0). En lb_v3, que pesa más c3, sí lo es (+0.014 [+0.008, +0.021]).
- **Con la compuerta de producción** (n_return 25, 45 % de moléculas) se conserva el 80 % de la ganancia: lb_v31 0.3855 y lb_v3 +0.010 [+0.004, +0.016] frente a G-nopop-frag-top100.
- **Con pop:**
  - en v3.1 pierde −0.008 [−0.014, −0.001], por c2′ (−0.024), aunque gana c1;
  - en v2h, que tiene c2 popular y el lb_est viejo, gana +0.016 [+0.010, +0.022] en lb_est y +0.035 en c2b;
  - es decir, el mismo signo que el LB actual (fase2b con pop 0.293 > fase3a sin pop 0.275).
  - Si la recalibración del arnés favorece pop, `ltr_gen_frag_v2_pop_top100` está listo.
- **Tiempo:**
  - el top-100 sobre las filas con de novo cuesta 0.19 s/molécula, igual que sin de novo;
  - calcular los fragmentos de las filas de novo añade 0.09 s/molécula si se hace sobre todas.

### Dirs nuevos

| dir | qué |
|---|---|
| `data/artifacts/ltr_gen_frag_v2_gd_top100` | **ganador**: GD-nopop-frag-top100. `topn_ranker/` = GD-nopop (reentrenado aquí, 271 rondas); `frag.json`. Para la compuerta: este modelo donde se abre, `ltr_gen_frag_v1_top100` en el resto. |
| `data/artifacts/ltr_gen_frag_v2_pop_top100` | G-frag-top100 (con pop). `topn_ranker/` = G (con pop). |

**Integración:** la receta de arriba, con dos cambios.

1. Para GD, la primera etapa (`topn_ranker`) y el modelo puntúan la tabla de `append_denovo`. Los fragmentos se calculan sobre las 100 mejores filas de esa tabla (pool + ediciones + de novo), y `add_frag_relative` se hace sobre la tabla completa.
2. Si el paso de fragmentos falla en una molécula con compuerta, se cae al GD-nopop de `topn_ranker/`.

**Jobs:**

| job | qué |
|---|---|
| 2248039 / 2248040 | smokes de entrenamiento / evaluación |
| 2248049 | tests |
| 2248050 | pop |
| 2248051 | GD |
| 2248052 | v3.1 |
