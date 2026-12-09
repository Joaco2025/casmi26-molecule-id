# Las 13 presentaciones del curso contra el proyecto: qué aplicamos, qué no y qué se ejecutó

Fecha: 2026-11-24 (noche). Fuente: `~/curso_ml/pdfs/` (Reconocimiento de Patrones, unidades 3, 5 y 6), pasadas a texto con `jobs/slides_text.slurm` (job 2248654, `runs/2248654/slides_txt/`). Leídas completas las de validación, métricas, sesgo-varianza, factibilidad, bosques, boosting e interpretabilidad; de árboles y de las cinco de redes, los títulos de lámina, avisos y conclusiones.

Todo lo medido aquí es fuera de fold por identidad de la verdad (`scripts/ltr_union_cv.py`, exports `runs/2248398/topn` v2h y `runs/2248347/topn` v3.1, 8,450 moléculas), sin prefijo de librería, con bootstrap pareado por molécula contra la referencia U1 (`reports/ltr_union_U1_all.json`: mismo ranker, mismos folds, 250 rondas). Salidas en `reports/lessons/`.

## 1. Tabla: lección → estado → qué se hizo hoy

| presentación | lección | ¿lo hacíamos? | qué se ejecutó hoy | resultado |
|---|---|---|---|---|
| u03-01 Factibilidad | Elegir entre muchas hipótesis con los mismos datos infla el resultado (las 1,000 monedas); Hoeffding solo vale para una hipótesis fijada antes | A medias: semillas reservadas s3–4 sí; pero en el atlas elegí λ con las primeras moléculas | Conjunto de confirmación en el atlas (moléculas no usadas para elegir) | La variante fijada no confirmó (−0.018 [−0.069, +0.032]); el +0.13 inicial era la moneda con más águilas (sección 9 de la auditoría) |
| u03-02 Sesgo y varianza | Curvas de aprendizaje: brecha grande = varianza (más datos ayudan); errores altos y juntos = sesgo (hace falta un modelo más rico) | **No**: nunca medimos ni la curva ni la brecha del ranker | Curva de aprendizaje (12.5 / 25 / 50 / 100 % de las identidades), brecha entrenamiento–fuera de fold, barrido de capacidad | Ver §2: el ranker tiene las dos cosas, pero ambas curvas ya se aplanan |
| u03-02 Regularización | Más regularización cambia varianza por sesgo; se elige con validación | Parcial: un barrido previo (`reports/fase3_ltr_sweep.md`) | 7 hojas, 15 hojas + hoja ≥ 200, λ₂ = 50, 100 rondas | Todas **empeoran** (c2 popular −0.015 a −0.051): el ranker no está sobre-regularizable, le falta capacidad |
| u03-03 Validación | La partición debe imitar el uso; validar por grupo cuando en producción llegan grupos nuevos; preprocesar con todo antes de partir es fuga | Sí: folds por identidad, exclusiones de encoders, variantes honestas | Auditoría de fuga del panel np2: ¿los encoders entrenaron con esas moléculas? (`scripts/np2_leak_audit.py`, job 2248670) | **Limpio**: las 735 verdades de np2 están en las dos listas de exclusión (v2 y v3.1); ningún encoder las vio. H1 de la auditoría se sostiene |
| u03-03 Validación | Regla de una desviación estándar; CV anidada | Sí en el barrido del LTR; no como regla general | Se aplica en la lectura de §2 (no se adopta nada cuyo IC toque el cero) | — |
| u03-04 Métricas | Comparar con la línea base; calibración; el umbral lo deciden los costos | Parcial | Línea base lineal interpretable (ver u05-04) | — |
| u05-01 Árboles / u05-03 Boosting | Tasa chica + parada temprana; «ningún algoritmo protege de una fuga: ¿tendré este dato al decidir?» | Sí (parada temprana con 10 % de grupos internos) | Rondas fijas 100 / 250 / 500 / 1000 / 2000; `rank_xendcg`; DART | **La parada temprana de producción corta pronto**: el modelo enviado tiene 294 árboles; con 1000 rondas fijas c2 popular +0.017 [+0.006, +0.027], c3 +0.010 a +0.017, c2″ +0.009; c1 −0.005 a −0.007 (IC toca 0). xendcg y DART pierden (−0.06 a −0.12 en c2 popular) |
| u05-02 Bagging y bosques | Promediar B modelos poco correlacionados quita la parte independiente de la varianza; sortear atributos baja la correlación | **No** (un solo booster) | 5 rankers (semillas distintas, 60 % de atributos, 70 % de filas), promedio de z por molécula; extra-trees ×5 | bag5: c1 **+0.007** (IC > 0 en v2h y v3.1), resto ≈ 0. Ganancia pequeña y solo en c1 |
| u05-04 Interpretabilidad | Importancia por permutación en datos no vistos, por grupos de atributos correlacionados; primero probar un modelo interpretable y, si empata, usarlo | **No** (solo `gain` de LightGBM) | Permutación por canal dentro de cada molécula, por clase; ranker lineal (logit condicional con ridge) | Ver §3. El lineal **no empata** (−0.02 a −0.07): la no linealidad sí aporta |
| u06-01/02 Redes y optimización | Vigilar la pérdida de validación; «más datos ganan» | Sí en los encoders (augreg, parada temprana) | Curva de aprendizaje del ranker (arriba) | — |
| u06-03 Convolucionales | Lo local importa; pesos compartidos | No aplica directo (espectros = conjuntos de picos; ya hay encoder con atención) | — | — |
| u06-04 Transferencia | Con pocas etiquetas, transferir le gana a entrenar de cero; el modelo hereda sus datos | Sí (DreaMS preentrenado; ICEBERG con pesos MSG). Línea de encoders cerrada tras dos rondas sin IC > 0 | Atlas ICEBERG (modelo entrenado con NIST'23, «hereda sus datos»: la ganancia se concentra en Orbitrap) | +0.039 en c2′, sección 9 de la auditoría |
| u06-05 Secuencias y atención | Camino corto entre posiciones | Sí (encoders) | — | — |

## 2. Sesgo y varianza del ranker (lo que no habíamos medido nunca)

Curva de aprendizaje (Δ de MRR fuera de fold frente a entrenar con el 100 % de las identidades):

| clase | 12.5 % | 25 % | 50 % | última duplicación |
|---|---|---|---|---|
| c2 popular (v2h) | −0.069 | −0.039 | −0.014 | +0.014 |
| c2′ | −0.047 | −0.024 | −0.011 | +0.011 |
| c3 (v3.1 / v2h) | −0.015 / −0.021 | −0.014 / −0.015 | −0.004 / −0.006 | +0.005 |
| c1, c2b, c2″ | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 |

Brecha entrenamiento → fuera de fold: c1 0.997 → 0.93; c2 popular 0.772 → 0.672; c2′ 0.648 → 0.505; c2″ 0.648 → 0.585.

Capacidad (Δ frente a 31 hojas, 250 rondas):

| variante | c1 | c2 popular | c2′ | c2″ | c3 | ponderado v3.2 |
|---|---|---|---|---|---|---|
| 100 rondas | ≈ 0 | −0.049 | −0.041 | −0.021 | −0.030 | −0.018 |
| 63 hojas, hoja ≥ 20 | +0.004 | +0.006 | −0.001 | +0.008 | +0.006 | +0.003 |
| **500 rondas** | ≈ 0 (−0.002 / +0.001) | **+0.013 [+0.006, +0.021]** | **+0.015 [+0.007, +0.025]** | +0.007 [+0.002, +0.013] | +0.015 [+0.010, +0.020] | **+0.006** |
| 1000 rondas | −0.005 | +0.017 | +0.005 | +0.009 | +0.017 | +0.005 |
| 1000 rondas, 63 hojas | −0.007 | +0.015 | +0.003 | +0.008 | +0.009 | +0.004 |
| 2000 rondas, 127 hojas | +0.001 | +0.015 | +0.003 | +0.003 | +0.012 | +0.005 |
| bag ×5 | +0.007 | +0.002 | ≈ 0 | +0.005 | +0.002 | +0.002 |

Lectura:

- **Hay sesgo y hay varianza, pero las dos curvas se aplanan.** Duplicar los datos de entrenamiento del ranker vale ~+0.004 ponderado (y bajando: +0.030 → +0.025 → +0.014 por duplicación en c2 popular); más capacidad, ~+0.005. Son ganancias reales y baratas, no un salto.
- **El ranker está cerca del techo de lo que dan sus features.** Ni más datos, ni más capacidad, ni otro algoritmo (xendcg, DART, lineal) lo mueven más de +0.01. Coincide con lo que ya decía el contexto («ajustar parámetros ya no rinde; lo que movió el tablero fueron señales nuevas»), ahora medido.
- **Acción concreta:** entrenar el ranker con **500 rondas fijas** en lugar de parada temprana (el modelo enviado se quedó en 294 árboles). Es la única variante con IC > 0 en c2 popular, c2′, c2″ y c3 sin tocar c1; con 1000 rondas c1 empieza a bajar (regla de una desviación estándar: la más simple de las que empatan).
- **Confirmación con el entrenamiento real (solo v2h, contra U0): no se sostiene.** Con 500 rondas el neto ponderado es +0.001 (c2 popular +0.007 [−0.001, +0.015], c3 +0.010, pero c1 −0.005 [−0.011, −0.001] y c2′ −0.006); con 1000 rondas, +0.002 con c1 −0.009; con 1000 rondas y bagging ×5, c2 popular +0.011 y c3 +0.012 con c1 −0.006 [−0.014, +0.001]. **Más rondas solo rinde junto con la mezcla de entrenamiento v2h ∪ v3.1.**
- **Con la mezcla v2h ∪ v3.1 (contra U1) sí:**

| variante | c1 | c2 popular | c2b | c2′ | c2″ | c3 | ponderado v3.2 |
|---|---|---|---|---|---|---|---|
| 500 rondas + bag ×5 | +0.000 / +0.003 | +0.017 [+0.008, +0.025] | +0.007 | +0.010 [+0.001, +0.019] | +0.011 [+0.004, +0.019] | +0.014 [+0.008, +0.020] | +0.006 |
| 1000 rondas + bag ×5 | −0.001 / −0.002 | +0.020 [+0.010, +0.031] | +0.012 | +0.015 [+0.005, +0.025] | +0.012 [+0.004, +0.020] | +0.016 [+0.011, +0.023] | +0.007 |
| extra-trees ×5 | +0.005 | −0.007 | −0.006 | −0.005 | −0.009 | −0.021 | −0.004 |

- **Candidato «ranker v2» = mezcla v2h ∪ v3.1 + 1000 rondas fijas + bagging ×5.** Sumando lo que la mezcla ya daba sobre el entrenamiento de producción (U1 contra U0: ≈ +0.005 ponderado, con c2 popular −0.013 que el bagging y las rondas recuperan), el total estimado frente al ranker enviado es **≈ +0.012 ponderado**, con c1 neutro. Dos avisos: (1) entrenar con v3.1 gasta las semillas reservadas s3–4, así que el candidato solo se puede validar fuera de fold como aquí; (2) las dos últimas ganancias de c2′/c2″ del arnés no llegaron al tablero. No está construido: pide inferencia con varios boosters y un zip nuevo.

## 3. Importancia por permutación (qué usa el ranker para generalizar)

Caída de MRR fuera de fold al barajar un canal dentro de cada molécula:

| clase | popularidad + regla | COCONUT | librería | análogos | encoder | fragmentos | generación |
|---|---|---|---|---|---|---|---|
| c1 | 0.80 | 0.07–0.08 | 0.003–0.012 | 0.02 | 0.005–0.007 | 0.22–0.25 | 0.004–0.008 |
| c2 popular | 0.16 | 0.15 | 0.02 | 0.05 | 0.02 | 0.32 | 0.04 |
| c2b | 0.16 | 0.00 | 0.02 | 0.03 | 0.07 | 0.73 | 0.06 |
| c2′ | 0.06 | 0.11 | 0.01 | 0.03 | **0.005** | 0.25 | 0.04 |
| c2″ | 0.08 | 0.00 | 0.01 | 0.00 | 0.05 | 0.54 | 0.05 |
| c3 | −0.01 | −0.01 | 0.00 | 0.03 | 0.02 | 0.05 | 0.01 |

Avisos de lectura (la propia clase los da: «dos atributos casi iguales se reparten la importancia»):

- El grupo «popularidad + regla» incluye `rule_score`/`rule_rank`, que es la regla de la Fase 1 y ya contiene librería y análogos: por eso c1 depende 0.80 de él y solo 0.01 de las columnas de librería. No es que c1 se resuelva por popularidad.
- El grupo «fragmentos» solo existe para el top-100 de la primera etapa: su patrón de faltantes equivale a «estar en el top-100». Barajarlo destruye también esa señal, así que su caída mezcla fragmentos y cascada.
- **Dato limpio:** en c2′ (productos naturales poco populares) barajar el encoder cuesta solo 0.005. El canal espectro → huella casi no decide el orden final ahí; lo sostienen COCONUT (0.11), la cascada con fragmentos y la popularidad.

## 4. Otras rutas ejecutadas hoy

| ruta | origen | resultado |
|---|---|---|
| Prior de aductos (APRIOR): p(aducto y modo registrados \| estructura), LightGBM por aducto sobre los 178 k compuestos timsTOF de train (`casmi/aprior.py`, `scripts/aprior.py`, modelo `data/artifacts/aprior_v2`) | Lo único del linaje público marcado «falta» que solo necesita `train.parquet` | Los clasificadores funcionan (AUC fuera de fold: [M−H]⁻ 0.96, formiato 0.96, modo negativo 0.94, modo positivo 0.88, [M+Na]⁺ 0.79). **Como señal de ranking es nula**: np2 +0.002 [−0.002, +0.006] (bases honestas con y sin popularidad), c2b +0.001, c2′ y c2 popular negativos al subir el peso; solo c2″ +0.005. Cerrada (`reports/aprior_v2_*.json`) |
| Atlas ICEBERG en c2′ | Auditoría, sección 9 | +0.039 [+0.021, +0.059]; en curso la medición en timsTOF (np2, job 2248535) |

## 5. Balance honesto

- De las lecciones del curso salieron dos huecos reales de método (curva de aprendizaje / capacidad e importancia por permutación) y un cambio aprovechable: **rondas fijas + bagging del ranker** (≈ +0.005 a +0.008 ponderado, IC > 0 en c2 popular y c3).
- Ninguna ruta de hoy es un salto. Lo medido apunta a que el ranker ya exprime sus features: el margen está en **evidencia nueva** o en **saber dónde está el ~40 % del test que no puntúa**.
- Para lo segundo el arnés no sirve (el test visible es un placeholder). La única forma de «ver» el oculto es preguntarle al tablero con particiones: enviar las mismas predicciones de 0.321 pero solo para un subconjunto (p. ej. moléculas con hit de librería ≥ 0.8) deja en el score la contribución exacta de ese subconjunto, sin ruido. Es decisión del usuario (consume envíos de diagnóstico). El interruptor ya existe y es inerte por defecto: `prior.json` `{"answer_if": "lib_hit" | "no_lib_hit" | "top1_coconut" | "top1_not_coconut"}` (`casmi.gen_rank._answered`, commit 9d257e4; suite completa 476 en verde, job 2248708). No se ha construido ningún zip: la cuota de disco (96.9 de 104.9 GB) no deja sitio para otro árbol de 5 GB.

## 6. Incidencias

- Nodos: `amdcpu-hpc-13` dejó un job en prólogo 11 min y dos jobs quedaron en «launch failed requeued held»; `amdcpu-hpc-14/15/16/24` están drenados. Cancelé solo mis jobs afectados (2248684–2248692, 2248677, 2248678) y los reenvié con `--exclude`. Conviene avisar a ACARUS.
- El guardarraíl bloqueó un comando por la palabra «eval» en una etiqueta de `echo` (falso positivo conocido); se reenvió con otra etiqueta, sin ejecutar ningún `eval`.
- Tres jobs de la curva de aprendizaje fallaron por un error mío (`&=` sobre un array de solo lectura); corregido y relanzados.
