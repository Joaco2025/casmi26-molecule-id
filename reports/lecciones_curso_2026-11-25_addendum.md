# Adenda (2026-11-25): la mezcla de entrenamiento con features de producción, y el diagnóstico `lib_hit`

Continúa `reports/lecciones_curso_2026-11-24.md`.

## 1. La mezcla v2h ∪ v3.1 medida con las features del modelo de producción

Export nuevo de los holdouts v2h con el modelo enviado (`runs/2248731/topn`, job 2248731) más el de v3.1 (`runs/2248346/topn`). Validación cruzada por identidad (`scripts/ltr_union_cv.py`), referencia P0 = entrenamiento tipo producción (solo v2h, 294 rondas). Δ de MRR fuera de fold [IC95]:

| variante | c1 v2h | c1 v3.1 | c2 popular | c2b | c2′ | c2″ | c3 v3.1 | ponderado v3.2 |
|---|---|---|---|---|---|---|---|---|
| solo v2h, 500 rondas | −0.002 | −0.005 | +0.005 | +0.005 | +0.001 | −0.005 | +0.003 | ≈ 0 |
| mezcla, 294 rondas | −0.007 | +0.004 | −0.004 | −0.004 | +0.050 [+0.036, +0.064] | +0.043 [+0.032, +0.055] | +0.013 | +0.010 |
| **mezcla, 500 rondas** | −0.005 [−0.017, +0.005] | +0.003 | +0.003 | −0.002 | **+0.063 [+0.047, +0.079]** | **+0.043 [+0.032, +0.055]** | +0.024 [+0.016, +0.033] | **+0.014** |
| mezcla, 1000 rondas | −0.005 | −0.000 | +0.006 | +0.004 | +0.057 | +0.048 | +0.030 | +0.014 |

- Con las features de producción la mezcla rinde más que con el juego de encoders alternativo (c2′ +0.063 frente a +0.040 + 0.015) y **no** cuesta c2 popular.
- 500 y 1000 rondas empatan en el ponderado: se queda la más simple (500).
- Modelo final: `data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone` (`scripts/train_ltr_from_exports.py`, job 2248856); dataset `kaggle/assets/v2026-11-25-fase3g-mixr500`. Verificación y traspaso en la sección 12 de `docs/CONTEXTO_YUCA.md`.

## 2. Qué dice el diagnóstico `lib_hit` (58889500): 0.103 con hit, 0.218 sin hit

Medición exacta (mismas listas del 0.321). Mi lectura, que es inferencia y no medición:

- En el arnés, las moléculas con hit de librería ≥ 0.8 aciertan casi siempre (c1 con hit ≈ 0.99 de MRR). Si en el oculto rinden parecido, **solo ~11 % de las moléculas del test tienen un hit**, y ese lado ya está casi en su techo: ahí quedan como mucho 1–2 centésimas.
- El ~89 % restante aporta 0.218, es decir, un MRR de ≈ 0.25 por molécula. El linaje público (0.505) tiene que estar sacando ≈ 0.40 de ese mismo lado (≈ 0.45 por molécula). **Los ~0.18 de distancia están casi enteros en las moléculas sin hit de librería**: es un problema de recall y orden de la clase 2 real, no de librería.
- Consecuencia práctica: las librerías externas (GNPS MULTIPLEX) pueden mover moléculas del lado sin hit al lado con hit, pero el linaje midió +0.007 por eso. La palanca grande es ordenar mejor los candidatos sin espectro de referencia, que es justo donde mejora el ranker de la mezcla (c2′ +0.063, c2″ +0.043, c3 +0.024).
- Siguiente partición útil: dentro del lado sin hit, separar por si el primer candidato es un producto natural de COCONUT (`no_lib_hit&top1_coconut`), para saber si lo que puntuamos ahí son productos naturales conocidos o estructuras solo de PubChem.

## 3. Después del 0.346: cinco rutas del mismo tipo (datos y candidatos del ranker), 2026-11-25 tarde

El envío del ranker de la mezcla dio **0.346 (+0.025)**. Todo lo de abajo se mide igual que aquel candidato: fuera de fold por identidad, features de producción (`runs/2248731/topn` v2h, `runs/2248346/topn` v3.1), referencia P1 = mezcla con 500 rondas (el modelo de 0.346), salvo que se diga otra cosa. Salidas en `reports/lessons/`.

### Dónde se pierde la verdad, por etapa (ruta 4, diagnóstico)

| clase | está entre las filas puntuadas (K = 800 + generados) | top-100 de la primera etapa (la que elige a quién se le calculan fragmentos) | top-100 del ranker final | MRR@25 final |
|---|---|---|---|---|
| c1 | 1.000 | 1.000 | 0.996 | 0.93 |
| c2 popular | 0.923 | 0.916 | 0.919 | 0.68 |
| c2′ | 0.887 | 0.818 | 0.858 | 0.54 |
| c2″ | 0.910 | 0.784 | 0.847 | 0.61 |
| c3 | 0.29–0.32 | 0.25–0.29 | 0.28–0.30 | 0.10–0.13 |

- **Selección:** 9–11 % de las verdades de c2′/c2″ no llegan a puntuarse. Es el techo que ataca «más candidatos» (K = 2000, en curso).
- **Primera etapa:** otro 7 % (c2′) y 13 % (c2″) de las verdades están puntuadas pero fuera del top-100 que recibe fragmentos. Lo atacan la ruta 1 y «fragmentos al top-300» (en curso).
- **Orden:** con la verdad ya en el top-100, el MRR se queda en 0.54–0.61. El mayor margen sigue siendo ordenar.

### Ruta 1: primera etapa entrenada con la mezcla

Recall@100 de la primera etapa, fuera de fold, frente a entrenarla solo con v2h (lo que hay en producción):

| clase | solo v2h, 278 rondas | mezcla, 278 rondas | mezcla, 500 rondas |
|---|---|---|---|
| c2′ | 0.818 | 0.853 (+0.035 [+0.019, +0.053]) | 0.860 (+0.042 [+0.026, +0.060]) |
| c2″ | 0.784 | 0.835 (+0.051 [+0.036, +0.067]) | 0.838 (+0.054 [+0.038, +0.071]) |
| c2 popular / c2b | 0.916 / 0.949 | +0.002 / +0.004 | +0.001 / +0.005 |
| c1 | 1.000 | −0.006 [−0.016, 0.000] | −0.006 |
| c3 (v3.1) | 0.294 | −0.013 [−0.021, −0.006] | −0.009 |

Entran al top-100 un 4–5 % más de verdades de c2′/c2″. Cuánto de eso llega al MRR final se está midiendo con la simulación de cascada (`--stage1-features`, sobre el export con fragmentos en el top-300).

### Ruta 2: añadir el panel timsTOF (variante honesta, `runs/2248922/topn`) al entrenamiento

| clase | con popularidad (Q1 contra Q0) | sin features de popularidad (Q3 contra Q2) |
|---|---|---|
| **panel timsTOF** (735 moléculas) | 0.864 → 0.927, **+0.063 [+0.043, +0.083]** | 0.627 → 0.686, **+0.059 [+0.042, +0.077]** |
| c2 popular | +0.009 [−0.000, +0.018] | +0.028 [+0.016, +0.039] |
| c2′ | +0.005 [−0.004, +0.014] | +0.015 [+0.004, +0.025] |
| c2″ / c2b | +0.001 / −0.000 | −0.000 / +0.004 |
| c3 | −0.004 [−0.009, +0.001] | −0.003 |
| c1 (v2h / v3.1) | −0.005 [−0.013, +0.002] / −0.006 [−0.014, +0.002] | −0.019 / −0.017 (IC < 0) |

- La ganancia en el panel timsTOF es casi igual con y sin popularidad: **no es el sesgo de popularidad del panel**, el ranker aprende a usar mejor la evidencia espectral del instrumento del test.
- Coste: c1 −0.005 con popularidad (IC con el cero). El arnés oficial no tiene ninguna clase con IC > 0, así que por la regla automática no se envía solo; es decisión del usuario o va combinado con lo que salga de las rutas 1 y 4.

### Ruta 3: cambiar las proporciones de clase del entrenamiento — descartada

Submuestrear la clase 1 (del 29 % al ~11 % del entrenamiento) cuesta c1 −0.033 a −0.042 y solo da c2 popular +0.016; al 10 % de sus moléculas, c1 −0.13 a −0.16. Variantes sin c2b, con menos c2″ o con menos c2 popular: ninguna compensa. La clase 1 necesita todos sus ejemplos; la mezcla natural se queda.

### Rutas 1 y 4, medidas en el MRR final (contra P1, el modelo de 0.346)

Exports nuevos con el modelo de producción y una sola cosa cambiada: 2000 candidatos (`runs/2248948`, `runs/2248959`), fragmentos para el top-300 (`runs/2248960`, `runs/2248951`), generación con 20 s y 500 padres (`runs/2248952`, `runs/2248961`). La ruta 1 se simula sobre el export de top-300: una primera etapa entrenada fuera de fold decide qué 100 filas conservan fragmentos (`--stage1-features`).

| variante | c1 | c2 popular | c2b | c2′ | c2″ | c3 (v3.1) |
|---|---|---|---|---|---|---|
| 2000 candidatos | −0.004 | −0.003 | 0.000 | −0.010 [−0.022, +0.001] | 0.000 | +0.002 |
| generación 20 s | +0.003 / 0.000 | +0.004 | +0.003 | −0.009 [−0.019, +0.001] | +0.003 | −0.003 |
| **fragmentos al top-300** | 0.000 / −0.003 | −0.003 | **+0.011 [+0.004, +0.019]** | +0.002 | **+0.027 [+0.014, +0.040]** | −0.002 |
| simulación: primera etapa solo v2h (control) | −0.002 | −0.003 | 0.000 | −0.005 | 0.000 | 0.000 |
| simulación: primera etapa con la mezcla | +0.001 / −0.003 | −0.004 | −0.001 | −0.003 | +0.023 [+0.011, +0.034] | +0.001 (v2h: −0.007) |

- **Más candidatos y más generación no aportan.** Las verdades que entran de más no compensan los isómeros que entran con ellas. Descartadas.
- **Más cobertura de fragmentos sí, pero solo en c2″ y c2b** (estructuras sintéticas). Darlos al top-300 rinde igual o más que reentrenar la primera etapa, sin tocar c3 y sin simular: es la forma simple de lo mismo. En c2′ (productos naturales poco populares) ninguna de las dos mueve nada.
- El control (primera etapa solo v2h, fuera de fold) reproduce P1 dentro del ruido: la simulación es fiable.
- Decisión: los fragmentos al top-300 solo valen si el test oculto se parece a c2″. Lo dirá el diagnóstico `no_lib_hit&top1_coconut`; mientras, se mide la combinación con el panel timsTOF (`reports/lessons/combo_mix_nph_frag300.json`).

### Combinación: mezcla + panel timsTOF + fragmentos al top-300 (contra mezcla + panel timsTOF)

Export del panel con fragmentos al top-300: `runs/2249060/topn`. Resultado (`reports/lessons/combo_mix_nph_frag300.json`): c2″ **+0.024 [+0.010, +0.038]**; panel timsTOF −0.008 [−0.019, +0.003]; c2′ −0.007 [−0.017, +0.003]; c1, c2 popular, c2b y c3 ≈ 0.

Los fragmentos al top-300 solo suben los sintéticos solo-PubChem y tiran un poco (sin significación) de las dos clases de productos naturales. **No se incluyen** en el candidato: quedan a la espera del diagnóstico `no_lib_hit&top1_coconut`, que dice a cuál de los dos tipos se parece el test.

### Candidato que sale de esta tanda

`kaggle/assets/v2026-11-25-fase3h-mixnph`: el ranker del 0.346 entrenado además con el panel timsTOF (modelo `ltr_gen_sel_v3_mix_nph_r500_pfxnone`). Verificación y avisos en la sección 12 de `docs/CONTEXTO_YUCA.md`. No cumple la regla de envío automático (la ganancia está en el panel timsTOF, no en una clase del arnés): lo decide el usuario.
