# CASMI 2026 — identificar moléculas a partir de espectros de masas

Proyecto integrador de **Reconocimiento de Patrones**: participación en la competencia de Kaggle
[Enveda CASMI 2026: Molecule ID from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

| | |
|---|---|
| Mejor puntuación pública (código propio) | **0.375** (MRR@25, ref 59192183, 2026-12-01) |
| Lugar equivalente del 0.375 | **4,626 de 7,092** equipos (percentil 65; tabla del 2026-12-07 en `leaderboard/`) |
| Equipo en Kaggle | «Definitely Not Meth»: `jqnx25` (Joaquín Castro) · `gabrielconsv` (Gabriel Cons Valenzuela) · `csarrojasm` (compañero de equipo en Kaggle, ajeno al curso) |
| Licencia | MIT (`LICENSE`) |

Mapa del repositorio (estructura pedida por el curso):

```
README.md            este reporte
pyproject.toml       entorno (uv) con versiones fijas
datos/descargar.py   descarga los datos con la API de Kaggle
datos/descargar_modelos.py   descarga los modelos entrenados (dataset público de Kaggle)
libretas/            01-exploracion · 02-validacion-y-linea-base · 03-modelos · 04-envio-final
src/casmi/           funciones reutilizables: métrica, química, espectros, pool de candidatos,
                     ranker, LTR, encoder, validación, envío
scripts/             un script por paso del pipeline (construir librería, pool, holdouts, entrenar, validar)
jobs/                los mismos pasos como jobs de SLURM, tal como se corrieron en el clúster Yuca
kaggle/              los kernels de inferencia que corren en Kaggle; el final es kaggle/inference_gpu_ens4_head/
tests/               ~785 pruebas (pytest)
experimentos.csv     bitácora: un renglón por experimento
reports/             informes y ledgers de cada fase (la bitácora larga)
leaderboard/         capturas de la tabla y de los envíos
```

---

## 1. El problema

**Qué se predice.** Para cada molécula del test hay de 1 a 16 espectros MS/MS (timsTOF, distintos aductos y
energías de colisión). Hay que proponer **25 estructuras (SMILES) ordenadas** de la más a la menos probable.

**Datos.** `train.parquet` (≈ 2.5 M espectros de librerías públicas, ≈ 274 k estructuras distintas, varios
instrumentos), `test.parquet` (400 moléculas visibles de ejemplo; el test oculto tiene ~400 moléculas y ~1,500
espectros). El organizador permite datos externos públicos y gratuitos (NIST está prohibido); usamos PubChem y
COCONUT como espacio de candidatos (registro en `data/external/SOURCES.md`).

**Métrica: MRR@25.** Para cada molécula, 1/rango de la estructura correcta si está en el top-25 (0 si no), promediado.
La igualdad se decide por el bloque InChIKey-14 tras canonizar tautómeros (RDKit 2026.03.3; implementación propia
verificada contra la oficial en `src/casmi/metric.py`).

**Por qué tiene sentido.** Un químico revisa una lista corta de candidatos, no una sola respuesta: MRR premia
mucho acertar el primero (1.0), todavía algo el segundo (0.5) y casi nada el vigésimo (0.05). Es la métrica natural
de un problema de **recuperación/ranking**, que es como lo planteamos: no clasificamos entre clases fijas (hay
millones de estructuras posibles), sino que **generamos candidatos y los ordenamos**.

El test oculto mezcla tres tipos de moléculas, y eso decide todo el diseño:

| clase | qué es | cómo se puede acertar |
|---|---|---|
| 1 | la estructura tiene espectros públicos | buscar el espectro en la librería |
| 2 | está en PubChem o COCONUT, pero sin espectros | buscar candidatos de la masa correcta y ordenarlos (isómeros) |
| 3 | estructura nueva | generar estructuras que no están en ninguna base |

## 2. Los datos

Lo que encontramos en la exploración y **qué cambió** (detalle y gráficas en `libretas/01-exploracion.ipynb`;
análisis del foro y de los notebooks públicos en `research/`):

- **El test es otro dominio.** El test es timsTOF de extractos de productos naturales. En train solo dos librerías
  son timsTOF: `enveda-180` (183 mil moléculas) y `enveda-np-examples` (250 productos naturales); el resto es
  Orbitrap, QTOF, etc. → La clase 1 del arnés se construye con `enveda-np-examples`, y las consultas de modo positivo
  llevan la corrección del electrón (−0.549 mDa) igual que el test.
- **El test visible no sirve para validar.** Sus 1,213 espectros son copias exactas de filas de `enveda-180`. → Solo
  se usa para comprobar que el código corre; para medir hace falta un arnés que esconda moléculas enteras.
- **Varios espectros por molécula** (1–9 en el visible; media ≈ 3.75 en el oculto según el organizador). → Se agregan
  las evidencias por molécula, y el holdout muestrea el número de espectros con 1 + Poisson(2.75) para imitarlo.
- **Aductos y modos.** El test es casi todo `[M+H]+` y `[M-H]-`; el train timsTOF trae además dímeros que el test no
  tiene, y ~30 % de las moléculas tiene algún espectro negativo. → Masa neutra por aducto; el modo negativo queda
  como límite conocido.
- **La mayoría del test no está en la librería.** Nuestra primera submission (búsqueda en librería) sacó 0.166 cuando
  la clase 1 local daba 0.915: implica que solo ~5–10 % del test es clase 1. → Todo el esfuerzo se movió a las
  clases 2 y 3 (pool de candidatos de 92 M estructuras de PubChem ∪ COCONUT ∪ train, y un ranker aprendido).
- **El ~95 % del problema de la clase 2 son isómeros** (misma fórmula, misma masa): la masa sola no distingue nada.
  Solo dentro de train, el 91 % de las estructuras comparte fórmula con otra.
  → Hacen falta señales espectrales que separen isómeros (encoder de espectros, fragmentación in silico).
- **Popularidad.** Las verdades del test tienden a ser estructuras "conocidas" (muchas referencias en PubChem).
  → La popularidad es una feature crucial; quitarla costó −0.018 en el LB (experimento E10).
- **Fuga potencial: `in_train`.** En nuestros holdouts, las verdades de clase 2 y 3 siempre vienen de train, así que
  "estar en train" delataría la respuesta. → **Nunca** se usa `in_train` como feature (lo protege la prueba
  `test_ranking_ignores_in_train_flag`).

## 3. La validación

**Por qué no basta un K-fold.** El LB público tiene ~125 moléculas (1 molécula ≈ 0.004 de MRR) y una Δ entre dos
envíos tiene sd ≈ 0.02. Elegir mirando el LB sería sobreajustarlo. Por eso todas las decisiones se toman con un
**arnés local** (`scripts/run_validation.py`, `src/casmi/validation.py`) que imita las tres clases del test:

- **Partición por estructura, no por espectro.** Se esconde la molécula entera: todos sus espectros salen de la
  librería, y en la variante "honesta" también los vecinos casi idénticos (Tanimoto ≥ 0.85). Clase 3: la verdad sale
  además del pool de candidatos. Así ningún espectro de la misma molécula queda en "train".
- **Clases del arnés** (versión vigente v3.1 + c2 popular): c1 (timsTOF de `enveda-np-examples`), c2′ (producto
  natural sin espectros, muestreado para igualar la distribución de popularidad y de similitud con la librería de
  COCONUT sin espectros), c2″ (solo en PubChem), c2pop (clase 2 popular) y c3 (nueva).
- **5 semillas** de holdout; las semillas 3 y 4 se reservan para confirmar lo que se eligió con 0–2.
- **Los rankers se entrenan con GroupKFold por identidad** y se evalúan fuera de fold.
- **Comparaciones con bootstrap pareado por clúster** (IC 95 %); una mejora se adopta solo si el límite inferior del
  IC es > 0 y no empeora c1 ni c2 popular.
- **Pesos por clase** para proyectar al LB: `0.14·c1 + 0.17·c2pop + 0.12·c2′ + 0.06·c2″ + 0.11·c3` (v3.2, ajustados
  con los envíos anteriores; orientativos).

### Validación contra leaderboard público

| envío | validación local (estimador de la época) | Δ local esperada | LB público | Δ LB |
|---|---|---|---|---|
| Fase 1: librería + pool reducido | v3: 0.165 | — | 0.166 | — |
| Fase 1.5: análogos | v2: 0.356 · v3: 0.212 | v2 +0.204 · v3 +0.047 | 0.227 | +0.061 |
| Pool completo (PubChem) | v2: 0.365 · v3: 0.194 | v2 +0.009 · v3 −0.018 | 0.250 | +0.023 |
| Fase 2b: LTR + encoder (M2) | v2: 0.4105 | ≈ +0.013 (proyección) | 0.293 | +0.043 |
| Fase 3a: candidatos generados sin popularidad | lb_v31 +0.022 | +0.022 | 0.275 | **−0.018** |
| Fase 3b: generados con popularidad + fragmentos | lb_v31 0.3745 | +0.055 (v3.1) / ≈ 0 (v3.2) | 0.301 | +0.008 |
| Fase 3c: selección ampliada de candidatos | pesos v3.2 | +0.011 [+0.008, +0.014] | 0.320 | +0.019 |
| Diagnóstico: COCONUT primero | pesos v3.2 | −0.029 | 0.310 | −0.010 |
| Fase 3e: sin prefijo de librería | pesos v3.2 | +0.012 (IC > 0 en todas las clases) | 0.321 | +0.001 |
| Fase 3g: ranker entrenado con la mezcla de holdouts, 500 rondas | fuera de fold, pesos v3.2 | +0.014 | 0.346 | +0.025 |
| Fase 3h: + panel timsTOF en el entrenamiento | fuera de fold | sin IC > 0 en ninguna clase | 0.343 | −0.003 |
| Fase 4: ICEBERG en GPU reordena el top 50 (líder bloqueado) | fuera de fold, pesos v3.2 | +0.0016 [+0.0010, +0.0023] | 0.353 | +0.007 |
| ICEBERG con el líder libre | pesos v3.2 | +0.0023 [+0.0009, +0.0038] | 0.349 | −0.004 |
| Etapa de cabeza de lista (top 10, ~2 % de cambios de líder) | semillas reservadas, pesos v3.2 | +0.0037 [+0.0021, +0.0055] | 0.366 | +0.013 |
| Red test-test sobre la cabeza | pesos v3.2 | +0.0002 [−0.0003, +0.0007] | 0.367 | +0.001 |
| Ensamble de 4 encoders + cabeza (**final**) | semillas reservadas, pesos v3.2 | +0.0064 [+0.0014, +0.0112] | **0.375** | +0.009 |

Además enviamos seis **diagnósticos** que no son candidatos: responden solo una parte de las moléculas para medir de
dónde sale el score (por ejemplo, las moléculas con hit de librería aportan 0.103 del 0.321 y 0.108 del 0.375; los
puestos 2–25 valen 0.078 del 0.353). Están en `reports/lb_log.md` con lo que se esperaba de cada uno.

**¿Se parecen? Al principio no, y eso guió cómo cambiamos el arnés:**

- **v2 sobreestimaba ~3×** (solo ~30 % de la ganancia local llegaba al LB). Causa: su clase 2 usaba verdades muy
  populares y con vecinos cercanos en la librería, más fáciles que el test. → Construimos **v3**, que muestrea la
  clase 2 con la distribución de popularidad/similitud real; acertó el nivel de la Fase 1 (0.165 vs 0.166) y la
  magnitud de los cambios de ranker.
- **v3 ordena mal los cambios de pool** (predijo −0.018 al añadir PubChem; el LB subió +0.023): sus verdades de
  clase 2 siempre están en COCONUT, así que PubChem solo les añadía competidores. → **v3.1** añade c2″ (solo PubChem).
- **v3.1 falló el signo con G-nopop** (+0.022 esperado, −0.018 real). Causa: no medía la clase 2 popular, justo la
  que pierde al quitar la popularidad. → **v3.2** añade c2pop y la regla "nada que empeore c2pop o c1".
- Desde v3.2 el **signo** se acierta en casi todos los envíos siguientes; la magnitud sigue siendo optimista en
  cambios cuya ganancia local está en c2′/c2″ (la Fase 3e esperaba +0.012 y dio +0.001, dentro del ruido de ±0.02).
- **Dos signos fallados después de v3.2**, ambos con Δ local menor que el ruido del LB: el panel timsTOF (0.343 frente
  a 0.346) y soltar el líder en ICEBERG (esperado +0.002, salió −0.004). Lectura: con ~125 moléculas públicas, una Δ
  local de milésimas no se puede confirmar ni refutar con un envío; por eso la regla exige IC > 0 en el arnés y no
  empeorar c1 ni c2 popular, y no se elige por el LB.
- **Hallazgo tardío (E65):** el arnés v3.1 estaba inflado en c2″ y c3 porque el encoder había visto esas moléculas
  al entrenar. Las Δ pareadas entre modelos siguen valiendo, pero los niveles absolutos de esas clases no.
- **El test visible no sirve para validar:** sus 400 moléculas son copias de filas de train (E59), así que el modelo
  final baja ahí (0.0775 frente a 0.1126) mientras sube en el arnés y en el LB.

## 4. Línea base y ruta de mejora

Cada renglón cambia **una sola cosa** frente al anterior; la bitácora completa (90 experimentos, incluidos los que no
funcionaron) está en `experimentos.csv`.

| paso | qué cambia | validación local | LB |
|---|---|---|---|
| **Línea base (Fase 1)** | similitud coseno contra la librería + candidatos por masa en COCONUT∪train, ordenados por una regla (popularidad, hits de librería) | c1 0.915 / c2 0.127 / c3 0 | 0.166 |
| + análogos espectrales | propagar la evidencia de espectros vecinos a sus estructuras parecidas | v3 c2′ +0.176 [+0.152, +0.202] | 0.227 |
| + pool completo | PubChem (92 M estructuras) como espacio de candidatos | (v3 no lo mide bien) | 0.250 |
| + ranker aprendido (Fase 2) | LightGBM LambdaRank sobre ~56 features por candidato, con un encoder de espectros (transformer) entrenado con fingerprint + InfoNCE | c2b +0.020 [+0.010, +0.030] | 0.293 |
| + candidatos generados con popularidad + fragmentos | ediciones de estructuras cercanas (para la clase 3) y puntuación por fragmentación in silico | lb_v31 +0.055 | 0.301 |
| + selección ampliada (K = 800) | el 29–31 % de las verdades de clase 2 no llegaba al ranker: se amplía la ventana con COCONUT y el encoder | c2′ +0.056 [+0.036, +0.076] | 0.320 |
| − prefijo de librería | quitar una regla de la Fase 1 que forzaba hits de librería arriba; el ranker decide | IC > 0 en c1, c2′, c2″, c3 | 0.321 |
| + mezcla de holdouts y 500 rondas | el ranker se entrena con los holdouts v2h ∪ v3.1 y un número fijo de árboles (la parada temprana cortaba en 294) | c2′ +0.063 [+0.047, +0.079] | 0.346 |
| + ICEBERG en GPU | un modelo público de fragmentación (ICEBERG, pesos MassSpecGym) puntúa el top 50 y lo reordena sin tocar al primero | v3.2 +0.0016 [+0.0010, +0.0023] | 0.353 |
| + etapa de cabeza | segundo modelo sobre el top 10 que cambia al líder solo si supera un umbral (~2 % de las moléculas) | v3.2 +0.0037 [+0.0021, +0.0055] | 0.366 |
| + ensamble de 4 encoders | cuatro semillas del encoder grande en lugar de un encoder; ranker y cabeza reentrenados encima | v3.2 +0.0064 [+0.0014, +0.0112] | **0.375** |

**Lo que no funcionó** (detalle en `experimentos.csv` y `reports/`):

- **Ajustar hiperparámetros**: la rejilla de pesos de la regla (+0.006) y un barrido de 20 configuraciones del LTR
  no superaron con IC > 0 a lo que había.
- **Quitar la popularidad** para no sesgar hacia estructuras conocidas: ganaba en c2′/c3 del arnés y **perdió −0.018
  en el LB**. Fue el error que nos obligó a añadir c2 popular al arnés.
- **Red test-test** (usar los espectros del test entre sí): sin ganancia.
- **Encoders más grandes y ensembles de semillas** (val_cos 0.631 → 0.682): no se tradujo en el ranker.
- **Juez de isómeros e ICEBERG** (forward model): +0.011 / +0.015 en lb_v31 pero bajan c1 o no caben en CPU en
  el tiempo de Kaggle.
- **COCONUT primero** como orden duro: 0.310 (−0.010).
- **Decoder de novo**: +0.0065 a 30 s por molécula; no compensa.
- **Otros algoritmos de ranking** (XE-NDCG, DART, extra-trees, logit lineal): todos peores que LambdaRank (E33).
- **Más datos o más capacidad para el ranker**: la curva de aprendizaje se aplana (E31, E32).
- **ICEBERG afinado con timsTOF**: se especializa en la química de un subconjunto y pierde en productos naturales (E49).
- **Segundo motor y fusión por rangos, rankers especialistas**: cometen los mismos errores que el principal (E50, E70).
- **Otros modelos públicos como señal** (GLACIER, DreaMS, MIST, FIORA): nulos o bajo el ruido (E46, E52, E53, E82–E84).
- **Ensamble de 8 encoders** en lugar de 4: no aporta (E77).
- **Features nuevas de librería**: ganan en clase 2 popular pero dañan la clase 1 (E85–E88).

## 5. El modelo final

Pipeline de recuperación + ranking en cinco etapas (`kaggle/inference_gpu_ens4_head/infer.py`, ranker
`ltr_gen_sel_v5_ens4_r500_pfxnone`, dataset de Kaggle `jqnx25/casmi26-gpu-assets-ens4-head`):

1. **Candidatos.** Ventana de masa (por aducto y modo) sobre el pool PubChem ∪ COCONUT ∪ train; selección de hasta
   800 (las 500 primeras por la regla ∪ miembros de COCONUT ∪ vecinos por el encoder) + candidatos generados por
   ediciones de estructuras cercanas (presupuesto de 5 s por molécula).
2. **Features (56 por candidato):** coseno contra la librería, análogos, vecinos (Tanimoto), popularidad
   (log n_sid, log n_pmid), pertenencia a COCONUT, error de masa, similitud con la predicción del encoder, rasgos de
   la generación, puntuación de fragmentación in silico y versiones relativas dentro de la molécula. Lista exacta en
   `features.json` del modelo.
3. **Ranker:** LightGBM 4.7.0 **LambdaRank** (`src/casmi/ltr.py`: `num_leaves=31`, `min_data_in_leaf=50`,
   `learning_rate=0.05`, `feature_fraction=0.8`, `bagging_fraction=0.8`, `lambda_l2=1.0`,
   `lambdarank_truncation_level=60`, `deterministic=True`, `seed=0`), **500 rondas fijas** (la parada temprana cortaba
   en 294 y medimos que 500 era mejor, E32). Se reordena el top-100 con un segundo ranker que añade las features de
   fragmentos.
4. **Encoder de espectros:** transformer sobre picos (`src/casmi/encoder.py`, 512 dimensiones, 6 capas), AdamW
   lr 3e-4 con warmup y coseno, batch 512; predice el fingerprint de la estructura y se alinea con InfoNCE. El modelo
   final promedia **4 semillas** (`encoder_augreg_v31_s1..s4`, coseno de validación 0.692).
5. **ICEBERG** (modelo público de fragmentación de `ms-pred`, pesos entrenados con MassSpecGym; no lo entrenamos
   nosotros): predice el espectro de los 50 primeros candidatos y la lista se reordena con
   `z(ranker) + 0.5·z(ICEBERG)`, **sin mover al primero**.
6. **Etapa de cabeza** (`src/casmi/head_stage.py`): un LightGBM pequeño sobre los 10 primeros (98 features) que
   cambia al líder solo si su puntuación supera un umbral (1.2947), lo que ocurre en ~2 % de las moléculas.

**Cómo se eligieron los hiperparámetros:** barrido de 20 configuraciones del LTR (`reports/fase3_ltr_sweep.md`)
evaluadas en el arnés con bootstrap pareado; se quedó la de truncamiento 60 (mejor en c2 reponderado). K = 800 y
top-100 salieron de curvas de recall por etapa (`scripts/recall_stages.py`). El número de rondas, de un barrido de
capacidad (E32). En ICEBERG, el top 50 frente a 100–200 (E44) y el líder bloqueado frente a libre (E45). En la cabeza,
la tasa de cambios de líder del 2 % frente a 5–30 % (E72). El ensamble de 4 encoders frente a 1 y a 8 (E66, E77). Todo
en el arnés, fuera de fold, con bootstrap pareado; las semillas 3–4 solo para confirmar.

**Tiempos:** un encoder, 39 min en 1 GPU AMD MI210 (el ensamble son cuatro); dataset LTR ~1 h 20 min y
entrenamiento del LTR ~1.5 h en 32 CPU. Inferencia de las 400 moléculas visibles: ~1,900 s en el clúster (ranker
712 s en 4 CPU + ICEBERG 1,186 s en 30 CPU) y entre 2,870 y 5,130 s en Kaggle con 2 GPU T4, según la máquina; lejos
del límite de 9 h.

## 6. El resultado

| | |
|---|---|
| Envío final (mejor público con código propio) | **0.375** — ref 59192183, kernel `jqnx25/casmi26-gpu-infer-ens4-head` v1 |
| Puntuación privada | no existe todavía: la competencia cierra el 2026-12-14 |
| Lugar equivalente | **4,626 de 7,092** equipos (percentil 65) con la tabla pública del 2026-12-07 (`leaderboard/tabla_publica_2026-12-07.csv`; cálculo en `libretas/04-envio-final.ipynb`) |
| Lugar de la línea base | 5,956 de 7,092 (percentil 84) |
| Línea base trivial | nuestra Fase 1 (búsqueda en librería): 0.166 |

Historial completo de los 25 envíos en `reports/lb_log.md` y la tabla de la sección 3.

**Aviso sobre el lugar en la tabla.** El 2026-11-30 enviamos, solo como referencia, un **clon sin cambios de una
libreta pública** (`alexchilton/casmi26-0-511-what-moved-the-board-77-arms`), que dio **0.511** (ref 59139655), y dos
variantes que insertaban nuestro primer candidato en su lista (0.505 y 0.508; no la mejoraron). Ese código y esos
pesos **no son nuestros** y no forman parte del proyecto (E90 en la bitácora). Como la tabla pública muestra la mejor
puntuación del equipo, nuestro lugar visible (2,280) corresponde al 0.511; el lugar que reportamos para el proyecto es
el **lugar equivalente del 0.375**: los equipos con puntuación mayor, más uno, en el CSV descargado de la tabla.

## 7. Qué haríamos con más tiempo

- **Un juez de isómeros con señal nueva para la clase 2.** Los techos por etapa (E42, E78) dicen que lo que falta no
  es recall ni más encoders, sino elegir entre isómeros; ICEBERG acierta ~68 % de los pares verdad contra líder y
  nuestras señales ~51 %.
- **Modo negativo.** ICEBERG no cubre las moléculas que solo tienen espectros negativos (~7 % del visible).
- **Cerrar la brecha con las libretas públicas (~0.51).** Los diagnósticos por partición dicen que perdemos tanto en
  moléculas con hit de librería como sin él; no llegamos a identificar qué componente suyo hace la diferencia.
- **Mejorar el arnés** para que la magnitud de las ganancias en c2′/c2″ se parezca más al LB, y rehacer la clase c2″,
  que resultó no representar al test.

## 8. Equipo y uso de IA

| integrante | usuario de Kaggle | qué hizo |
|---|---|---|
| Joaquín Castro | `jqnx25` | pipeline completo (fases 1–3): librería, pool de candidatos, arnés de validación, ranker LTR, encoder, envíos |
| Gabriel Cons Valenzuela | `gabrielconsv` | _por completar_ |
| (compañero de equipo en Kaggle, ajeno al curso) | `csarrojasm` | _por completar_ |

**Uso de IA.** Usamos Claude Code (Anthropic) como asistente de programación y de análisis:
escribir código y pruebas (TDD), resumir el foro y los notebooks
públicos para investigación (`research/`), y redactar informes. Las decisiones (qué probar, qué enviar, qué recursos
externos usar) las tomó el equipo.

**Ideas y recursos de terceros.** Leímos los notebooks y el foro públicos (`research/analisis_notebooks.md`,
`research/forum_digest.md`); de ahí salieron ideas como la propagación por análogos y la importancia de la
popularidad. El código del pipeline es propio. Lo que **no** es nuestro y usamos tal cual:

- **ICEBERG** (código de [ms-pred](https://github.com/coleygroup/ms-pred) y pesos entrenados con MassSpecGym),
  en la etapa 5 del modelo final; el organizador lo permite por nombre.
- **PubChem y COCONUT** como espacio de candidatos (`data/external/SOURCES.md`).
- El **clon de la libreta pública** de 0.511 descrito en la sección 6, enviado solo como referencia y fuera del
  proyecto.

## 9. Cómo reproducirlo

Hay dos caminos. El **corto** usa los artefactos ya entrenados, publicados como datasets de Kaggle, y llega al
`submission.csv` final. El **completo** reconstruye todo desde los datos crudos y necesita un clúster.

> **Nota.** A principios de diciembre de 2026 se borró nuestro espacio en el clúster Yuca, con los artefactos intermedios (`data/artifacts`,
> `runs/`). Lo que sobrevive es este repositorio y los datasets de Kaggle con los que se hicieron los envíos. Por eso
> el camino corto es exactamente el que produjo el envío del 0.375; el completo está documentado con los jobs tal como se corrieron,
> pero no se ha vuelto a ejecutar de punta a punta.

### Qué se puede descargar y qué no

| pieza | cómo se obtiene |
|---|---|
| Datos de la competencia (train, test) | `datos/descargar.py`; hay que unirse a la competencia en Kaggle y aceptar sus reglas |
| **Modelos entrenados** (4 encoders, rankers, etapa de cabeza; 351 MB) | `datos/descargar_modelos.py`; dataset público [`jqnx25/casmi26-modelos-ens4-head`](https://www.kaggle.com/datasets/jqnx25/casmi26-modelos-ens4-head) |
| PubChem y COCONUT | `scripts/download_external.sh` (públicos) |
| Librería espectral, índice de análogos y pool de candidatos | **no se publican**; se reconstruyen con el camino completo |

Las tres últimas piezas contienen o derivan de los datos de la competencia (la librería son los espectros de train;
el pool marca qué estructuras vienen de train), y sus reglas (sección 4.b) no permiten redistribuirlos a quien no
participa. Ya construidas están en datasets privados del equipo (`jqnx25/casmi26-gpu-assets-ens4-head`,
`jqnx25/casmi26-iceberg-msg`). Quien no sea del equipo tiene dos opciones: unirse a la competencia y reconstruirlas
con el camino completo, o esperar al cierre (2026-12-14), cuando revisaremos con las reglas del organizador si se
pueden publicar completas.

### Camino corto (equipo): del repositorio clonado a `submission.csv`

Se necesita un token de Kaggle en `~/.kaggle/access_token`, haber aceptado las reglas de la competencia y acceso a
los datasets privados del equipo.

```bash
git clone https://github.com/Joaco2025/casmi26-molecule-id casmi26 && cd casmi26
uv sync --all-extras                        # entorno con versiones fijas (pyproject.toml)
uv run python datos/descargar.py            # train/test/sample_submission → data/
uv run python datos/descargar_modelos.py    # modelos entrenados → data/modelos/ (público)
uv run kaggle kernels push -p kaggle/inference_gpu_ens4_head      # corre el kernel final en Kaggle (2 GPU T4)
uv run kaggle kernels status jqnx25/casmi26-gpu-infer-ens4-head   # esperar a "complete" (~1 h)
uv run kaggle kernels output jqnx25/casmi26-gpu-infer-ens4-head -p salida   # salida/submission.csv
```

El kernel usa los datasets privados `jqnx25/casmi26-gpu-assets-ens4-head` (código, librería, pool de candidatos,
encoders, rankers y cabeza), `jqnx25/casmi26-iceberg-msg` (ICEBERG) y `jqnx25/casmi26-py312-cu124-wheels` (ruedas de
PyTorch para correr sin internet). Qué debe decir el log para que el envío sea el bueno:
`kaggle/inference_gpu_ens4_head/README.md`. La salida de la corrida que hizo el envío de 0.375 se revisa en
`libretas/04-envio-final.ipynb`.

### Camino completo: desde los datos crudos

Se necesita Python 3.12, [uv](https://docs.astral.sh/uv/) y una máquina grande (32 CPU, ~100 GB de RAM, ~30 GB de
disco) con GPU para los encoders. Cada paso tiene su job en `jobs/` con los comandos exactos.

```bash
bash scripts/download_external.sh          # PubChem + COCONUT → data/external/ (~7 GB)
uv run pytest -q                           # ~785 pruebas
uv run python scripts/build_library.py --out data/artifacts/library              # librería espectral
uv run python scripts/build_candidates.py ...                                     # pool de 92 M candidatos
uv run python scripts/make_holdouts_v3.py ...                                     # holdouts del arnés (5 semillas)
uv run python scripts/train_encoder.py ... --epochs 20 --batch 512 --device cuda  # encoder (GPU), una vez por semilla
uv run python scripts/build_ltr_dataset.py ...                                    # candidatos + features
uv run python scripts/train_ltr_from_exports.py ...                               # ranker final (500 rondas) + top-100
uv run python scripts/head_stage_oof.py ...                                       # etapa de cabeza
uv run python scripts/run_validation.py ...                                       # arnés de validación
bash scripts/stage_kaggle_assets.sh <versión>                                     # arma el dataset de assets para Kaggle
```

Jobs de referencia: `jobs/casmi_phase1.slurm`, `jobs/casmi_fase2_enc_ltr.slurm`, `jobs/casmi_selG_chain.slurm`,
`jobs/casmi_head_ens4.slurm` e `jobs/casmi_infer_head_local.slurm` (inferencia local con ICEBERG en CPU). La libreta
`libretas/04-envio-final.ipynb` resume este camino.
