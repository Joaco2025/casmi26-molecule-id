# Recall de las preguntas de un solo modo — 2026-11-30

Pregunta: ¿por qué, en el grupo débil (sin hit de librería, un solo modo), la verdad de clase 2 falta en las filas que puntúa el ranker en el 12–16 % de los casos, contra 3–5 % con dos modos? ¿Lo arregla algo barato?

Código: `scripts/single_mode_recall.py` (`diagnose`, `masscheck`, `measure`), `casmi/select.py` (interruptor `SINGLE_MODE_TOTAL`), `scripts/export_topn_v31.py --only-single-mode`, `scripts/ltr_union_cv.py --replace --folds-from-train`. Tests: `tests/test_single_mode_recall.py`, `tests/test_select.py`, `tests/test_gen_rank.py`, `tests/test_ltr_union_cv.py`.
JSON crudos: `single_mode_recall_diag_2251350.json`, `single_mode_recall_masscheck_2251354.json`, `single_mode_recall_measure_2251379.json`.

## Veredicto

- **La pérdida de un solo modo tiene dos causas, y ninguna se arregla con algo que suba el LB.**
- En c2 popular y c2′ la verdad se pierde **fuera de la ventana de masa**: el precursor de los espectros públicos de la consulta está mal (Orbitrap/QTOF antiguos, casi siempre sin energía de colisión). Es un **artefacto del arnés**: en timsTOF (train de Enveda y test visible) no pasa.
- En c2″ (enveda-180, timsTOF, lo más parecido al test) la verdad se pierde en **el corte de selección** (800 filas). Ampliar la selección a 1,600 filas en las moléculas de un solo modo recupera recall (+3.9 puntos en c2″) pero **baja el MRR**: v3.2 −0.0010 [−0.0019, −0.0003]; en las semillas reservadas 3–4, −0.0013 [−0.0026, −0.0001]. c2 popular y c1 v2h bajan con IC entero bajo cero.
- **Regla de parada: se para aquí.** No se construye nada. El interruptor queda apagado por defecto.

## 1. Diagnóstico por etapa (job 2251350)

Método: para cada pregunta de c2 (v2h:c2, v31:c2p, v31:c2q) con la verdad ausente de los exports de producción (`runs/2248731`, `runs/2248346`; 280 preguntas, 5 semillas), se vuelve a correr la recuperación real del export (`candidate_frame` → `select_rows(500, 800, COCONUT)` → cabeza de 800 → filtro `exclude_ident`) y se nombra la etapa que perdió la verdad.

Etapas: (a) fuera de la ventana de masa; (b) en la ventana pero fuera de las 800 filas seleccionadas; (c) filtro (`exclude_ident`, `exclude_ik14`); (d) otra cosa.

Pérdida como fracción de **todas** las preguntas del estrato:

| clase | estrato | n | (a) ventana | (b) selección | (c) filtro | (d) otra |
|---|---|---|---|---|---|---|
| c2 popular | sin hit, solo + | 472 | **12.9 %** | 0 | 0 | 0 |
| c2 popular | sin hit, ambos | 273 | 3.3 % | 0 | 0 | 0 |
| c2 popular | sin hit, solo − | 66 | 7.6 % | 0 | 0 | 0 |
| c2′ | sin hit, solo + | 545 | **15.8 %** | 0 | 0 | 0.2 % |
| c2′ | sin hit, ambos | 258 | 4.3 % | 0 | 0 | 0 |
| c2′ | sin hit, solo − | 74 | 14.9 % | 0 | 0 | 1.4 % |
| c2″ | sin hit, solo + | 485 | 0.4 % | **12.0 %** | 0 | 0 |
| c2″ | sin hit, ambos | 314 | 0 | 5.4 % | 0 | 0 |
| c2″ | sin hit, solo − | 61 | 0 | 11.5 % | 0 | 0 |

- Ningún filtro pierde verdades. (d) son 2 casos de identidad no encontrada a su propia masa.
- En «sin hit, solo +» (208 ausentes): 72 % ventana, 28 % selección.

Por aducto y energía de colisión («sin hit, solo +», ausentes):

| corte | n | (a) ventana | (b) selección |
|---|---|---|---|
| sin CE | 120 | **93 %** | 6 % |
| [M+H]+ con CE | 74 | 49 % | 51 % |
| CE en otro aducto | 14 | 7 % | 93 % |
| solo [M+H]+ | 134 | 72 % | 28 % |
| [M+H]+ y [M+Na]+ | 41 | **90 %** | 10 % |
| solo [M+Na]+ | 16 | 56 % | 44 % |
| solo [M+NH4]+ | 7 | 29 % | 71 % |

### (a) Fuera de la ventana (190 casos, todos los estratos)

- Error de la masa neutra (mediana de los espectros) contra la masa de la verdad: mediana 64 ppm; 67 casos entre 10 y 20 ppm; 53 por encima de 1,000 ppm.
- 41 % tiene **algún** espectro dentro de 10 ppm: la mediana la arrastra otro espectro malo. Con dos modos hay más espectros y la mediana aguanta mejor; por eso dos modos pierde menos.
- Hipótesis de aducto que lo recuperarían (algún espectro dentro de 10 ppm): [M+H]+ con su propia etiqueta 43, [M+Na]+ 21, [M−H]− 19, otras 6; **ninguna 105 (55 %)**. No es un problema de aducto mal supuesto: es precursor mal medido.
- Reparaciones posibles: unir la ventana de cada espectro 41 %, ventana de 20 ppm 35 %, cualquiera de las dos 59 %.
- Instrumentos: qTof, Orbitrap, QIT, QQQ de librerías públicas.

### ¿Pasa en el test? (job 2251354, `masscheck`)

| conjunto | espectros | \|ppm\| > 5 | > 10 | > 20 |
|---|---|---|---|---|
| train público (Orbitrap/QTOF…) | 1,348,504 | 13.6 % | **8.9 %** | 4.8 % |
| train enveda-180 (timsTOF) | 821,960 | 0.2 % | **0 %** | 0 % |
| train enveda-np-examples (timsTOF) | 1,184 | 1.7 % | 0.2 % | 0.1 % |

- Test visible (400 moléculas, timsTOF): dispersión de la masa neutra entre los espectros de una molécula, q99 = 3.7 ppm; **ninguna** supera 10 ppm.
- Conclusión: (a) es un artefacto del arnés (consultas con espectros públicos). Coincide con lo cerrado el 11-23 (`scripts/frame_miss.py`). Arreglarlo subiría el arnés y nada el LB. **No se elige.**
- Dato útil para tiempos: en el test visible 276 moléculas son solo +, 27 solo − y 97 de dos modos: **76 % de un solo modo**.

### (b) Corte de selección («sin hit, solo +», 58 casos, casi todos c2″)

- Ventana: mediana 11,896 filas. Ninguna verdad es de COCONUT.
- Rango de la verdad por la regla: mediana 4,077 (< 1,000 solo 16 %). Por coseno del encoder sobre toda la ventana: mediana 2,735; < 1,000 el 28 %, < 2,000 el 41 %.
- Es la única pérdida que puede existir en el test. Es el arreglo elegido.

## 2. Arreglo probado

- `casmi.select.SINGLE_MODE_TOTAL` (variable `CASMI_SELECT_SINGLE_TOTAL`; apagado por defecto): si todos los espectros de la molécula son de un modo, el canal del encoder se llena hasta 1,600 filas en vez de 800, y el ranker las puntúa todas. Con dos modos, nada cambia.
- Aplicado en `gen_rank.pool_gen_frame` (inferencia) y en `export_topn_v31.py`.

## 3. Medición (sin reentrenar)

- Modelos: los del ranker de producción fuera de fold (receta P1: v2h + v3.1, todas las clases, 500 rondas, semilla 0), entrenados con los exports de producción (`--train-topn`, `--folds-from-train`). Los mismos modelos puntúan tres tablas:
  - **ref**: exports de producción (job 2251371). Reproduce `prod_P1_mix_r500.json` exacto (Δ = 0 en todas las clases).
  - **control**: las moléculas de un solo modo re-exportadas con el interruptor apagado (exports 2251365 v2h, 2251367 v3.1; CV 2251378). Control contra ref: Δ ≤ 0.0001 en todo. La re-exportación no mete ruido.
  - **arreglo**: las mismas moléculas con 1,600 filas (exports 2251366, 2251368; CV 2251379).
- 5,207 de 8,450 preguntas son de un solo modo. Medición: job 2251381.

MRR por clase, arreglo contra control (IC95 bootstrap pareado por identidad de la verdad):

| clase | control | arreglo | Δ todas | Δ s0–2 | Δ s3–4 | líderes perdidos / ganados | recall en filas (solo un modo) |
|---|---|---|---|---|---|---|---|
| c1 v3.1 | 0.929 | 0.929 | −0.001 [−0.002, +0.000] | −0.001 | −0.000 | 0 / 0 | 1.000 → 1.000 |
| c1 v2h | 0.930 | 0.927 | **−0.003 [−0.008, −0.000]** | −0.003 | −0.003 [−0.008, −0.000] | 7 / 0 | 1.000 → 1.000 |
| **c2 popular** | 0.681 | 0.677 | **−0.004 [−0.007, −0.000]** | −0.004 | −0.004 [−0.011, +0.003] | 7 / 2 | 0.892 → 0.892 |
| c2b | 0.789 | 0.790 | +0.001 [−0.000, +0.003] | +0.001 | +0.001 | 0 / 3 | 0.974 → 0.982 |
| c2′ | 0.536 | 0.532 | **−0.003 [−0.006, −0.001]** | −0.004 | −0.002 [−0.004, −0.001] | 3 / 0 | 0.852 → 0.852 |
| c2″ | 0.613 | 0.609 | **−0.004 [−0.009, −0.000]** | −0.003 | −0.006 [−0.012, −0.000] | 7 / 2 | **0.890 → 0.929** (+0.039 [+0.025, +0.055]) |
| c3 v3.1 | 0.131 | 0.134 | +0.003 [+0.001, +0.006] | +0.005 | +0.001 [−0.000, +0.002] | 0 / 4 | 0.296 → 0.296 |
| c3 v2h | 0.101 | 0.102 | +0.001 | +0.000 | +0.002 | 1 / 1 | 0.259 → 0.259 |

v3.2 (0.14·c1 + 0.17·c2pop + 0.12·c2′ + 0.06·c2″ + 0.11·c3), bootstrap ponderado por clase:

| semillas | Δ arreglo − control |
|---|---|
| todas | **−0.0010 [−0.0019, −0.0003]** |
| 0–2 (selección) | −0.0008 [−0.0018, +0.0002] |
| **3–4 (reservadas)** | **−0.0013 [−0.0026, −0.0001]** |

- El arreglo hace lo que promete en recall: c2″ de un modo pasa de 89.0 % a 92.9 % de verdades puntuadas.
- Pero las 700 filas extra, elegidas por el encoder, traen distractores parecidos a la verdad. El ranker pierde más líderes correctos (25) de los que gana (12). Las verdades recuperadas están en rango profundo (encoder > 1,000) y casi nunca suben al top.
- c2 popular y c1 v2h bajan con IC entero bajo cero: el arreglo daña las clases guardia.

## 4. Tiempo

| | control | arreglo |
|---|---|---|
| filas puntuadas por molécula de un modo | 898 | 1,549 (+72 %) |
| segundos de worker por molécula en el export | 15.1 | 18.2 (+21 %) |

- El export calcula fragmentos en todas las filas; la inferencia solo en el top 100. Por eso el +21 % no es el tiempo de Kaggle.
- Si el ranker de Kaggle escala con las filas, con 76 % de moléculas de un modo serían ~+55 % de ranker (de 35–40 a ~55–60 min por 400). Sin medir: no hace falta, el arreglo no pasa.

## Conclusiones

1. La diferencia de recall entre uno y dos modos en el arnés es sobre todo **precursor mal medido en espectros públicos** (c2 popular, c2′), un artefacto que no existe en timsTOF. Eso explica parte de por qué el arnés no predice bien el grupo débil, pero no es una palanca del LB.
2. La parte real (c2″, corte de selección) se recupera ampliando la selección, pero el ranker de producción no sabe aprovechar las filas nuevas: v3.2 −0.001 y daño en c2 popular y c1.
3. Recall de c2 no es la palanca del grupo débil en el test. Queda la elección del líder dentro del top 25.

## Sin verificar

- Si un ranker **reentrenado** con 1,600 filas en un modo aprovecharía mejor las filas (aquí, a propósito, no se reentrenó).
- Otros tamaños (1,200 filas) o restringir el canal a moléculas sin hit: no probados; con la pendiente medida es poco probable que crucen a positivo.
- El tiempo real en Kaggle.
