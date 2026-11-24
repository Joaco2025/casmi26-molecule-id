# Fase 3 — cartera hacia 0.40 público: tablero de combinaciones

Abierto el 2026-11-23 (sesión "cartera"). Objetivo: un zip reproducible cuya proyección al público sea ≥ 0.400 con el límite inferior del IC por encima del mejor público. Juez: el arnés local más reciente (v3.1 + c2 popular aparte), nunca el leaderboard. Proyección = mejor público conocido + Δ del estimador frente a esa misma configuración, con IC por bootstrap pareado por clúster.

## Línea base

| qué | público | local | estado |
|---|---|---|---|
| Fase 2b, M2 (`ltr_enc`), zip `runs/2247225/casmi26_submission_v2026-11-21-fase2b.zip` | **0.293** (mejor público) | c1 0.950 / c2′ 0.364 / c2″ 0.361 / c3 0 / c2pop 0.588; lb_v31 0.319 | enviado (58734378) |
| Zip de la sesión "entregable": G con pop + fragmentos top-100 (`ltr_gen_frag_v2_pop_top100`), `runs/2248087/casmi26_submission_v2026-11-23-fase3b-popfrag2.zip` | **sin enviar** al 11-23 05:30 | c1 0.949 / c2′ 0.391 / c2″ 0.451 / c3 0.086; lb_v31 0.3745 (5 semillas, job 2248052), +0.055 sobre M2; en c2 popular (v2h) ≈ G, que queda −0.02 bajo M2 | **línea base de esta cartera**; proyección ≈ 0.293 + 0.055 ≈ 0.35 con pesos v3.1 (menos con v3.2, que da poco peso a c3 y c2″) |

Aritmética del objetivo con el estimador v3.2 (0.14·c1 + 0.17·c2pop + 0.12·c2′ + 0.06·c2″ + 0.11·c3, orientativo): M2 da ≈ 0.30. Llegar a 0.40 pide, a la vez, c2pop 0.59 → ~0.80, c2′ 0.36 → ~0.60, c2″ 0.36 → ~0.60 y c3 0 → ~0.10. Ninguna pieza sola lo da; hace falta un juez de isómeros fuerte en las tres c2 y, probablemente, forward models externos (petición E1–E3 al usuario, sin respuesta todavía).

## Reglas de adopción

- No se adopta nada que empeore c1 o c2 popular.
- Las ganancias de c3 del arnés no cuentan como ganancia real mientras no se mida cuánto llega al público.
- Semillas de elección: `holdout_v31_s0..2`. **Semillas reservadas: `holdout_v31_s3` y `s4`**, que solo se miran para confirmar la combinación final.
- Una familia se cierra tras dos rondas sin IC > 0.

## Cartera (por retorno esperado)

| # | apuesta | precedente | crítica propia | estado |
|---|---|---|---|---|
| A | **Juez de isómeros** (`casmi/judge.py`): cross-encoder espectro × candidato con anotación por pico de los fragmentos del candidato; entrenado con ~252k identidades de la librería contra señuelos de la misma fórmula; reordena el top-100 | Recuperar → reordenar con negativos difíciles es el patrón que se repite en los oros de ranking (Eedi 2024, Learning Equality 2023, CAFA-5; `vendor/`). En el foro, el re-ranker de fragmentos aprendido fue de lo poco que movió el LB (+0.03–0.04 en [748524]); ICEBERG/GLACIER (forward) dieron las ganancias repetidas | (1) La librería es sobre todo química drug-like: ahí la puntuación de fragmentos sin entrenar ya da MRR 0.79 en las listas, y el test son productos naturales grandes. (2) Los señuelos son al azar/por Tanimoto, no los del primer ranker: falta minar negativos del top-k real. (3) Siete intentos públicos de separar isómeros dieron ~0 [742055] | ronda 1 en curso: listas 2248061 (252k identidades) → entrenos 2248065 (d256L4 desde cero) y 2248066 (d512L6 iniciado con el encoder s1); smoke del arnés 2248064 OK (1.5 s/molécula en CPU) |
| B | Encoders nuevos (d512L6augreg, ensemble s1–s4) + reentreno del LTR | El modelo espectro→FP es la palanca individual más grande del linaje público (+0.08, shiferaxa) | val_cos 0.63 → 0.68 no garantiza MRR; cambiar entradas de un ranker calibrado ha perdido en el LB (−0.015, alexchilton) | ronda 1 lanzada con el ensemble s1+s2: cadena `jobs/casmi_encB_chain.slurm`, job 2248068 (dataset → generados → fragmentos → G/G-nopop ± frag top-100); s3/s4 siguen entrenando (otra sesión) |
| C | Popularidad + fragmentación in silico (G con pop + frag top-100) | +0.041 [+0.034, +0.049] lb_v31 sobre G-nopop; G con pop tiene el menor regret (harness v3.2) | es la línea base que prepara la sesión "entregable": no se duplica | en curso (otra sesión) |
| D | Fusión de rankers (RRF G + G-nopop + juez) y compuertas por tipo de molécula (lib_cos_max, masa, glicósido) | RRF con top-1 protegido +0.001 [749251]; "mover el rank-1 es donde se gana y se pierde todo" | ganancia pequeña si las piezas están correlacionadas | pendiente de A y C |
| E | Forward models externos (ICEBERG/GLACIER MSG), DreaMS, librerías nuevas | Los saltos repetidos del linaje público (+0.008 cada vez que ICEBERG/GLACIER cubría más moléculas) | integración pesada y tiempo de kernel; depende del permiso y de la descarga | **aprobada por el usuario (11-23)**. Descargado y registrado en SOURCES.md: código ms-pred e2fc3a9, MassBank 2026.11, MoNA experimental (job 2248075). DreaMS: Zenodo cortó la descarga, reintento con reanudación y respaldo HF (2248078). Ingestión msp → columnas de librería: `casmi/extlib.py`, job 2248080. **Pesos ICEBERG/GLACIER: solo en Dropbox, bloqueado por certificado en yuca; pedida copia manual al usuario** |
| F | Minado de negativos del primer ranker para el juez (ronda 2 de A) | Eedi 2024 (oro, rank 8): negativos minados de forma iterativa | solo si la ronda 1 de A da IC > 0 | pendiente |

## Tablero de combinaciones probadas

| fecha | combinación | qué es | c1 | c2pop | c2′ | c2″ | c3 | Δ lb_v31 vs base [IC95] | coste | veredicto |
|---|---|---|---|---|---|---|---|---|---|---|
| 11-23 | juez smoke (2.8k listas, d256L4, 12 épocas; job 2248063) | solo valida el entrenador | — | — | — | — | — | — (val listas: MRR 0.82 vs 0.79 de la base sin entrenar) | 2.5 min GPU | no es candidato |
| 11-23 | juez J256 (d256L4, 238k listas, 12 épocas; job 2248088) | validación en listas de librería (verdad + 23 isómeros) | — | — | — | — | — | — (MRR 0.873 / top-1 0.79 vs 0.742 / 0.61 de la puntuación de fragmentos sin entrenar; sobreajusta desde la época 5) | 1.8 h GPU | pasa a arnés (job 2248101) |
| 11-23 | juez J512 (d512L6 iniciado con encoder s1; job 2248089) | ídem | — | — | — | — | — | — (MRR 0.873 / top-1 0.796: el tamaño y el encoder no añaden) | 3 h GPU | pasa a arnés (job 2248101) |
| 11-23 | B con ensemble s1+s2 (cadena 2248068), OOF v2h honest | G-frag-top100 reentrenado con features del encoder nuevo | 0.918 | 0.569 (c2 v2h) | — | — | 0.073 | lb_est 0.4618 vs ≈0.457 con el encoder viejo (+0.005; c2b +0.010): pequeño | 1.1 h × 64 CPU | pendiente v3.1 (job 2248102); relanzada con 4 semillas (2248103) |
| 11-23 | E3: MassBank 2026.11 + MoNA experimental (job 2248080) | cobertura frente a la librería actual (273,681 identidades) | — | — | — | — | — | solo 343 + 2,611 identidades nuevas (~1 %) | 10 min | **prioridad baja**: la librería de train ya las contiene casi todas |
| 11-23 | **base + juez J512, fusión z λ=0.5** (job 2248101, semillas 0–2, top-100) | Gpop-frag100 (línea base) con el top reordenado por z(base) + 0.5·z(juez) | 0.950 (+0.000) | sin medir | 0.401 (+0.016 [+0.006, +0.025]) | 0.466 (+0.019 [+0.011, +0.028]) | 0.093 (+0.006) | **+0.0113 [+0.0075, +0.0152]** | 8.8 s/molécula en CPU (J512); J256: 1.9 s y +0.0095 [+0.0054, +0.0142] | IC > 0 pero pequeño: el juez repite en buena parte la señal de fragmentos (sobre G sin fragmentos da +0.037). Con λ ≥ 1 daña c1. Se queda como pieza; no es el salto |
| 11-23 | B: ranker reentrenado con ensemble s1+s2 (job 2248102, semillas 0–2) | B-G-frag100 | 0.948 | sin medir | 0.379 | 0.441 | 0.064 | lb_v31 0.3606 vs 0.3716 de la base en las mismas semillas (**−0.011**, comparación no pareada) | 1.1 h × 64 CPU | **no concluyente**: el encoder viejo vio las verdades c2′/c3 de v3.1 al entrenar y el nuevo no, así que el arnés favorece al viejo. Ronda 2 con 4 semillas (2248103); si tampoco gana, se cierra |

Nota operativa: la lista final solo mira las primeras 60 entradas (prefijo de librería + candidatos; `SHORTLIST` en `casmi/ranker.py`), así que reordenar más allá del top-60 no tiene efecto.
| 11-23 | base + ICEBERG (MassSpecGym), fusión z λ=0.5 (jobs 2248121 + 2248128; top-50, semillas 0–2) | similitud de entropía entre el espectro predicho y el observado | 0.949 (−0.000) | sin medir | 0.391 (+0.006 [+0.001, +0.012]) | 0.462 (+0.015 [+0.005, +0.026]) | 0.090 (+0.003) | +0.0061 [+0.0032, +0.0091] | 0.78 s/predicción en un núcleo; solo cubre el 59 % de las filas (45 % de los espectros: faltan energía de colisión o aducto soportado) | IC > 0 pero pequeño. Como señal sola pone la verdad en mediana 3 de 50 (el juez: 6) |
| 11-23 | **base + ICEBERG 0.5 + juez J512 0.5** (job 2248128) | las dos señales sumadas en z | 0.947 (−0.003 [−0.008, +0.001]) | sin medir | 0.407 (+0.022 [+0.010, +0.033]) | 0.477 (+0.030 [+0.018, +0.043]) | 0.093 (+0.006) | **+0.0150 [+0.0102, +0.0199]** | suma de ambos | mejor combinación hasta ahora; c1 baja dentro del ruido, vigilar. Proyección ≈ línea base + 0.015 |

## Hallazgo: el techo es de recall, no solo de orden (job de diagnóstico `scripts/topn_recall.py`, semillas 0–2)

| clase | MRR base | verdad en top-1 | top-25 | top-100 | **fuera del top-100** | MRR de un re-ranker perfecto del top-50 |
|---|---|---|---|---|---|---|
| c1 | 0.950 | 0.981 | 1.000 | 1.000 | 0.000 | 0.953 |
| c2′ | 0.385 | 0.322 | 0.648 | 0.692 | **0.308** | 0.612 |
| c2″ | 0.447 | 0.412 | 0.625 | 0.640 | **0.360** | 0.579 |
| c3 | 0.086 | 0.052 | 0.237 | 0.303 | 0.697 | 0.234 |

Lectura: los re-rankers (juez, ICEBERG, GLACIER) pelean por, como mucho, +0.23 en c2′ y +0.13 en c2″; un tercio de las moléculas de clase 2 ni llega a la lista que el ranker ordena. **Nueva apuesta G (prioridad alta): recall de candidatos** — elegir las filas que ve el LTR con algo mejor que "las 500 primeras por la regla" (unión con la similitud del encoder sobre toda la ventana de masa, miembros de COCONUT, K mayor). Diagnóstico por etapas en curso (job 2248130, `scripts/recall_stages.py`).

### Diagnóstico por etapas (job 2248130, `scripts/recall_stages.py`, semillas 0–2)

La ventana de masa tiene una mediana de 5–9 mil candidatos y el LTR solo veía las 500 primeras filas por la regla (popularidad + análogos).

| forma de elegir las filas | filas (mediana) | c1 | c2′ | c2″ |
|---|---|---|---|---|
| regla 500 (lo que había) | 500 | 1.000 | 0.710 | 0.688 |
| regla 1000 / 2000 | 1000 / 2000 | 1.000 | 0.755 / 0.815 | 0.745 / 0.820 |
| encoder 500 | 500 | 0.895 | 0.737 | 0.873 |
| regla 500 + encoder 500 | ~750 | 1.000 | 0.802 | 0.902 |
| **regla 500 + encoder 500 + COCONUT** | ~750 | 1.000 | **0.875** | **0.902** |

Además, en c2′ el 12 % de las verdades no está en la ventana de masa (sin investigar todavía).

| fecha | combinación | qué es | c1 | c2pop | c2′ | c2″ | c3 | Δ lb_v31 vs base [IC95] | coste | veredicto |
|---|---|---|---|---|---|---|---|---|---|---|
| 11-23 | **G0: línea base + selección 500/800/COCONUT, sin reentrenar** (jobs 2248132–34; `casmi/select.py`) | el mismo modelo puntúa regla-500 ∪ COCONUT ∪ encoder hasta 800 filas | 0.950 (=) | sin medir | **0.431 (+0.046)** | **0.502 (+0.055)** | 0.068 (−0.018) | ≈ **+0.021** (sin IC todavía; +0.027 sin contar c3) | despreciable: los fingerprints de la ventana ya se calculan | **mayor ganancia de la cartera**. Sin COCONUT: 0.424 / 0.506, así que no depende del sesgo del arnés. Con 1000 filas: igual que 800. Reentreno con la misma selección y K=800 en curso (cadena 2248137). Falta c2 popular y entender la caída de c3 |
| 11-23 | **G0 + ICEBERG 0.5 + juez 0.5** (job 2248153; top-50, semillas 0–2) | las dos señales sobre la selección ampliada, sin reentrenar | 0.948 (−0.002 [−0.007, +0.002]) | sin medir | 0.464 (+0.032 [+0.020, +0.045] sobre G0) | 0.551 (+0.049 [+0.036, +0.063]) | 0.080 (+0.012) | **+0.0241 [+0.0187, +0.0294] sobre G0**; frente a la línea base original: lb_v31 0.3716 → 0.4164, c2′ 0.385 → 0.464 | juez 8.8 s/molécula; ICEBERG 0.78 s/predicción | las señales suman más sobre la selección que sobre la base (+0.015). Con pesos v3.2 el total es ≈ +0.015 sin contar c2 popular |
| 11-23 | G0 + bono a miembros de COCONUT (fusión `r4_coco_first_b`, 800 filas) | z(base) + λ·z(in_coconut); λ grande = COCONUT primero | 0.950 (=) | sin medir | 0.472 / 0.481 / 0.487 con λ 0.25 / 0.5 / ≥ 2 | 0.479 / 0.430 / 0.07 | 0.051 → 0.015 | +0.004 (λ 0.25, n.s.) a −0.080 (COCONUT primero) | nulo | **el arnés no puede decidirlo**: sube c2′ y hunde c2″ (sintéticos de enveda-180, que no representan al test). Aun con COCONUT primero c2′ solo llega a 0.487: ordenar entre productos naturales sigue siendo difícil. Decidirlo exige una submission de diagnóstico |

## Lectura tras el 0.301 público de la línea base (11-23)

- La línea base (pop + fragmentos) sacó **0.301** (+0.008 sobre M2) cuando lb_v31 esperaba +0.055: llegó ~15 %. Las ganancias en c2″ no se trasladan; c2″ deja de contar para decidir.
- Con pesos v3.2, lo medido hasta aquí proyecta **0.301 + ~0.015–0.02 ≈ 0.32**, sin contar c2 popular. **No llega a 0.40.**
- Cuenta aproximada del LB: 0.301 ≈ 0.135 (clase 1) + resto. Si la clase 2 real se comporta como c2′ (MRR ~0.4) y pesa ~40 %, el resto del test (~45 %) nos da casi cero. El linaje público (0.505) tiene que estar sacando bastante de moléculas que para nosotros son inalcanzables: generación desde análogos (el Engine 1 público) y un orden mejor entre productos naturales. Esa es la brecha, y ningún re-ranker de nuestro top la cierra.

## Cierre de la ronda (11-23): zip candidato `fase3c-selG`

Informe de una página: `reports/fase3_portfolio_informe.md`.

| fecha | combinación | qué es | c1 | c2pop | c2′ | c2″ | c3 | Δ vs línea base [IC95] | coste | veredicto |
|---|---|---|---|---|---|---|---|---|---|---|
| 11-23 | **selG-frag100: selección 500/800/COCONUT + reentreno K=800** (cadena 2248137; modelo `data/artifacts/ltr_gen_sel_v1_pop_top100`), semillas 0–2 | G con pop + fragmentos top-100, entrenado y aplicado sobre la selección | 0.9455 (−0.004 [−0.012, +0.000]) | 0.5945 en v2h OOF (antes ~0.595; no pareado) | 0.440 (+0.056 [+0.036, +0.076]) | 0.519 (+0.072) | 0.091 (+0.005) | lb_v31 +0.034 [+0.026, +0.043]; **pesos v3.2 sin c2pop: +0.0109 [+0.0078, +0.0138]** | mismo tiempo que la base: 586 s vs 582 s para las 400 visibles en 4 CPU | **adoptado como candidato** |
| 11-23 | ídem en **semillas reservadas 3–4** por la función real de inferencia (jobs 2248180 / 2248181) | confirmación | 0.9447 (−0.004 [−0.014, +0.003]) | — | 0.464 (+0.064 [+0.036, +0.093]) | 0.553 (+0.096) | 0.095 (+0.009) | lb_v31 +0.043 [+0.032, +0.056]; **pesos v3.2: +0.0138 [+0.0098, +0.0182]** | — | **confirmado**. La bajada de c1 es casi una sola molécula repetida entre semillas |
| 11-23 | selG-frag100 + juez J512 0.5 (fusión `r5_selG_judge`) | juez sobre el modelo reentrenado | 0.9429 (−0.003 [−0.007, −0.000]) | sin medir | 0.462 (+0.022) | 0.550 (+0.031) | 0.094 | lb_v31 +0.014 [+0.010, +0.019] sobre selG | +95 min de kernel | **no adoptado**: baja c1. Con rank 1 bloqueado (`r5_selG_judge_lock`): c1 −0.001, c2′ +0.009 → no compensa |

- **Zip:** `runs/2248189/casmi26_submission_v2026-11-23-fase3c-selG.zip`. Paridad arnés ↔ `rank_molecule_gen` exacta en c1/c2′/c2″ (job 2248179); `infer.py --local` con `candidate selection: (500, 800, True)`, sin WARNING y `submission valid` (job 2248182). **Sin enviar.**
- **Proyección:** 0.301 + 0.011 a 0.014 ≈ **0.31**. No llega a 0.40.
- **Resultado público (ref 58792113, kernel v8, enviado por orden del usuario): 0.320, nuevo mejor (+0.019 sobre 0.301).** Lo esperado con pesos v3.2 era +0.011 a +0.014 (rango 0.29–0.33): signo acertado, magnitud dentro del ruido. La selección queda adoptada y `ltr_gen_sel_v1_pop_top100` es la nueva línea base.
- **Sin evaluar al cierre:** GLACIER (job 2248124)

## Ronda 2 sobre la base 0.320 (11-23, tarde)

Reparto de trabajo desde ahora (decisión del usuario): esta sesión prepara zips verificados y experimenta; **los envíos los hace la sesión de envíos**.

| qué | resultado | veredicto |
|---|---|---|
| Verdades de c2′ fuera de la ventana de masa (12 %; `scripts/frame_miss.py`, job 2248213) | las 72 son espectros de librería con el precursor a > 10 ppm de la masa real (mediana 121 ppm) | artefacto del arnés; en el test (timsTOF, < 5 ppm) no ocurre. **Cerrado, nada que arreglar** |
| GLACIER (MassSpecGym, solo [M+H]+; jobs 2248124 + 2248211), top-50 sobre la base antigua | lb_v31 +0.0074 [+0.0049, +0.0100]; con ICEBERG +0.0096 [+0.0063, +0.0132]; c1 = | señal real pero pequeña y parcial; 3.6 h de CPU para el top-50. En pausa |
| Cadena B con ensemble de 4 semillas (2248103 + 2248212), sin selección | B4-G-frag100: c1 0.948 / c2′ 0.385 / c2″ 0.441 / c3 0.074, igual que el encoder viejo (0.950 / 0.385 / 0.447 / 0.086) | empata estando fuera de muestra (el viejo vio las verdades de v3.1). Segunda ronda sin IC > 0 como re-ranker: **familia cerrada como features**; queda viva solo como canal de selección (en medición, job 2248218) |
| Techo del modelo nuevo (`scripts/topn_recall.py` sobre 2248170) | c2′: top-1 0.365, top-5 0.603, top-25 0.755, top-100 0.808; re-ranker perfecto del top-50: 0.734 (hoy 0.440) | **el cuello de botella pasa a ser el orden dentro del top-5/top-10**. Si basta reordenar el top-10, ICEBERG cabe en CPU en Kaggle (~2 h). En medición: fusiones restringidas al top-10 y top-5 |

| ICEBERG + juez restringidos al **top-10** del modelo nuevo (ICEBERG 2248220; fusiones `r7_top10`, `r7_top10_lock`, `r7_top5`, `r7_top5_lock`) | top-10 libre, ICEBERG 0.5 + J256 0.5: c2′ +0.023 [+0.011, +0.034], c2″ +0.036, c3 +0.007, **c1 −0.003 [−0.007, +0.000]**; lb_v31 +0.017 [+0.012, +0.022]. Top-10 con rank 1 bloqueado (ICEBERG 1 + J512 1): c2′ +0.009, c1 −0.001; lb_v31 +0.006. Top-5: aproximadamente la mitad | reordenar solo el top-10 conserva casi todo lo que daba el top-50, así que el coste deja de ser el obstáculo (ICEBERG ~2 h de CPU en Kaggle; el juez pequeño, segundos). Pero con pesos v3.2 son ≈ +0.003 y c1 baja siempre que el rank 1 queda libre. **Tercera ronda de re-rankers sin un salto: familia en pausa**; solo se retoma si el diagnóstico de COCONUT abre el pool pequeño o si aparece una compuerta que proteja c1 |

| Ensemble de 4 encoders como canal de selección (`recall_stages` 2248218, fuera de muestra) | regla 500 + encoder 500 + COCONUT: c2′ 0.875, c2″ 0.890 (producción: 0.875 / 0.902); encoder 500 solo: 0.728 / 0.857 (producción 0.737 / 0.873) | no elige mejor. **Familia de encoders cerrada del todo** |
| **Pool de productos naturales + re-rankers** (exportación de 800 filas 2248243; juez 2248244 e ICEBERG 2248245 solo sobre miembros de COCONUT, ~24 por molécula; fusión `r8_members`) | COCONUT primero: c1 0.946 / c2′ 0.492. Con ICEBERG 0.5 + J512 0.5 dentro de los miembros: **c2′ 0.523 (+0.031 [+0.018, +0.045])**, c1 −0.001 [−0.002, −0.000]; con pesos 1 + 1: c2′ 0.529 pero c1 −0.009. c2″ y c3 quedan hundidos por construcción (0.09 / 0.02) | apuesta **contingente** al diagnóstico de COCONUT (ref 58804671). Si sale favorable: c2′ pasaría de 0.440 a ~0.52 con ICEBERG sobre ~24 candidatos por molécula (cabe en CPU). No es un salto a 0.40: en el mejor caso ≈ +0.01 a +0.03 en el público |

## Resultado del diagnóstico COCONUT primero: 0.310 (ref 58804671, 11-24 UTC)

- **−0.010 frente a la base de 0.320**, en la zona gris definida de antemano (0.30–0.315), a ~1 sd de cada hipótesis (≈ 0.29 y ≥ 0.32). No concluyente.
- Lo que sí dice: el orden duro "miembros de COCONUT primero" no mejora el público, así que hay verdades de clase 2 fuera de COCONUT (o lo perdido al relegar generados pesa). La pérdida es un tercio de la que preveían los pesos v3.2 (−0.029), de modo que esa fracción parece menor de lo supuesto.
- **Decisión:** no se prepara el zip "COCONUT primero + juez/ICEBERG sobre miembros" (su c2′ 0.523 dependía de un resultado ≥ 0.32). **La vía del pool único de productos naturales queda cerrada**; como prior suave la llevan las otras sesiones (`reports/intel_competencia.md`, idea 1).
- **Estado de la cartera al cierre del 11-23:** mejor público 0.320 (selección de candidatos). Re-rankers (juez, ICEBERG, GLACIER), encoders nuevos y pool de productos naturales: medidos y cerrados o en pausa; ninguno proyecta más de +0.01 con pesos v3.2. **Proyección honesta: ~0.32–0.33 con lo que hay; 0.40 no es alcanzable reordenando los candidatos actuales.**

## Clase 3 sobre la base 0.320 (11-23, noche)

| qué | resultado | veredicto |
|---|---|---|
| Embudo de c3 (`scripts/c3_funnel.py`, exportación de 800 filas 2248243) | la verdad llega a generarse en el **32.7 %** de las moléculas. Entre solo los generados es la primera en el 15.3 % de la clase (top-5: 21.7 %); en la lista completa, en el 5.2 % (top-5: 16.0 %). Techos de MRR: generados primero 0.160, verdad primera entre los generados 0.137, oráculo sobre lo puntuado 0.279 (hoy 0.090) | el 67 % no tiene nada que ordenar (cobertura), y lo que hay se pierde al mezclarse con filas del pool |
| Refuerzo global a los generados, `prior.json` `{"generated_boost": 0.35}` (fusión `r9_gen_boost`; por la función real, job 2248288) | c3 +0.042 [+0.032, +0.052], **c2′ −0.041 [−0.052, −0.031]**, c2″ −0.036, c1 −0.001; pesos v3.2: −0.003. Con 0.1: c3 +0.014, c2′ −0.007 | intercambio casi uno a uno con la clase 2. **No se adopta ni se empaqueta como diagnóstico**: entre "c3 pesa poco" y "c3 pesa mucho" el público cambiaría ~0.01, menos que el ruido |
| ¿Se hunde el pipeline en moléculas grandes? (`scripts/mass_bins.py`) | no: c2′ 0.44–0.58 por encima de 500 Da (38–61 moléculas por tramo); lo peor es < 300 Da (0.28). Por aducto: [M+Na]+ 0.29 y [M+NH4]+ 0.34 frente a 0.48 de [M+H]+; con 1 espectro 0.26 frente a 0.42–0.44 con 4–5 | la masa no explica la brecha con el público. Los aductos de sodio y amonio son un punto débil conocido, sin medir cuánto pesan en el test |

**Lectura.** Los scores públicos con y sin generación (0.293 sin ella; 0.275, 0.301 y 0.320 con ella) ya indicaban que c3 pesa poco (≤ ~0.11 en el ajuste v3.2). Con cobertura del 33 % y un intercambio uno a uno con la clase 2, la clase 3 no ofrece un salto con el generador de ediciones; haría falta a la vez un detector de clase 3 fiable y bastante más cobertura. **Familia en pausa.**

## Diagnóstico preparado: COCONUT primero sobre la base 0.320 (11-23)

**Decisión que resuelve:** ¿las verdades de clase 2 del test son, en su mayoría, miembros de COCONUT? Si lo son, el pool de trabajo puede ser el de productos naturales (~30 candidatos por ventana en vez de miles) y entonces ICEBERG y el juez caben en CPU sobre todos los candidatos. El arnés no puede contestarlo: sus c2″ son sintéticos de enveda-180.

Único cambio frente a la submission de 0.320 (`prior.json` del modelo; por defecto apagado): en el orden final, los miembros de COCONUT van por encima de todos los demás; cada grupo conserva el orden del ranker.

| variante (por la función real de inferencia, semillas 0–2) | c1 | c2′ | c2″ | c3 | pesos v3.2 sin c2pop |
|---|---|---|---|---|---|
| base nueva selG (0.320 público) | 0.9455 | 0.440 | 0.519 | 0.090 | — |
| **COCONUT primero** (`ltr_gen_sel_v1_pop_top100_cocofirst`, job 2248203) | +0.000 | +0.052 [+0.039, +0.067] | −0.456 | −0.073 [−0.089, −0.059] | −0.029 [−0.032, −0.026] |
| COCONUT + generados primero (`..._cocogen`, job 2248206) | +0.000 | +0.022 [+0.011, +0.033] | −0.513 | +0.017 [+0.011, +0.024] | −0.026 [−0.029, −0.024] |

**Qué se espera y cómo leerlo** (ruido de una Δ pareada: sd ≈ 0.02):

- Si el test tiene una parte apreciable de verdades solo-PubChem (lo que suponen los pesos v3.2): **≈ 0.29**, es decir −0.03.
- Si casi todas las verdades de clase 2 son miembros de COCONUT: **≥ 0.32**, entre +0.00 y +0.02 (c2′ +0.052 por su peso real, menos lo poco que aporte c3).
- La separación entre las dos hipótesis es de ~0.04 (2 sd): informativa, no concluyente. Un resultado ≤ 0.29 cierra la vía del pool de productos naturales; uno ≥ 0.32 la abre.
- Se propone la primera variante (la pregunta más limpia sobre la clase 2); su coste conocido es relegar los candidatos generados (c3 −0.073 en el arnés, con peso real desconocido). y cadena B de 4 semillas (2248103).
