# Fase 3 — encoder condicionado por la fórmula del candidato (fencoder)

Sesión "encoder-fórmula", abierta el 2026-11-23. Plan: `docs/superpowers/plans/2026-11-23-fencoder.md`.

## Encargo

- **Pregunta:** ¿un encoder espectro → fingerprint que conoce la fórmula del candidato (y la subfórmula de cada pico, estilo MIST) separa mejor los isómeros y elige mejor los candidatos que el encoder actual?
- **Cómo se decide:** arnés v3.1, semillas 0–2 (3–4 reservadas), contra la base `data/artifacts/ltr_gen_sel_v1_pop_top100` (0.320 público), de dos formas: (a) como selector de candidatos con el mismo número de filas; (b) como feature del ranker reentrenado. IC por bootstrap pareado por clúster; c1 y c2 popular aparte; proyección con pesos v3.2; c2″ no decide.
- **Comparación justa:** el encoder de producción vio las verdades c2′/c3 de v3.1. Se compara también contra `encoder_augreg_v31_s1..4` (mismas exclusiones).
- **Cierre:** dos rondas sin IC > 0 → se cierra.

## Qué es

- **Anotación** (`casmi/fencoder_data.py`): para una fórmula F y un aducto, cada pico recibe la subfórmula del ion precursor que lo explica (masa dentro de max(15 ppm, 2 mDa), H resuelto por redondeo, RDBE ≥ −1.5, la de menor error) y su pérdida neutra. 0.03 s por molécula para todas las fórmulas de la ventana.
- **Modelo** (`casmi/fencoder.py`): el transformer de picos de `casmi/encoder.py` con dos entradas más: la fórmula en el token del precursor y la anotación en cada pico. Sin fórmula (`has_form` = 0) se comporta como un encoder normal: el mismo modelo sirve de control.
- **Uso:** una pasada por fórmula distinta; cada candidato se compara con la predicción hecha bajo su propia fórmula (`casmi/fencoder_score.py`).
- **Entrenamiento** (`scripts/train_fenc.py`): receta d512L6augreg, exclusiones `encoder_excl_v31.json`, 15 % de ejemplos sin fórmula. La librería se anota en memoria al arrancar (16 s con 16 CPU; no se guarda nada en disco).

## Filtros baratos antes de entrenar (job 2248253, 3 min, 64 CPU; semillas 0–2)

### Filtro 1 — coste: fórmulas distintas por ventana de masa

| clase | filas de la ventana (p50 / p90 / máx) | fórmulas en la ventana (p50 / p90 / máx) | fórmulas en las 800 filas seleccionadas (p50 / p90 / máx) | pares espectro × fórmula por molécula: ventana / selección | filas cubiertas por las 20 fórmulas más frecuentes |
|---|---|---|---|---|---|
| c1 | 5,535 / 12,957 / 33,775 | 50 / 147 / 271 | 13 / 68 / 182 | 204 / 81 | 93.0 % |
| c2′ | 5,261 / 13,931 / 28,863 | 66 / 167 / 275 | 15 / 80 / 221 | 215 / 80 | 91.5 % |
| c2″ | 9,391 / 17,790 / 34,282 | 51 / 104 / 211 | 8 / 26 / 132 | 187 / 36 | 97.0 % |
| c3 | 4,480 / 12,675 / 32,723 | 52 / 157 / 274 | 15 / 82 / 231 | 216 / 94 | 91.7 % |

Lectura (d512L6 en CPU: 10.4 s por 1,000 pasadas con 4 hilos en yuca; Kaggle ×6.5):

- **Ventana completa** (lo que pide un selector): ~205 pasadas por molécula → ~82,000 para 400 moléculas → ~850 s en yuca → **~1.5 h en Kaggle** con un solo modelo. Pasa del límite de ~1 h que fijé.
- **Solo las fórmulas de las 800 filas seleccionadas** (lo que pide una feature del ranker): ~73 por molécula → **~33 min en Kaggle**. Cabe.
- Si el selector ganara, habría que limitarlo a las ~20 fórmulas más frecuentes (93 % de las filas) o usar un modelo d256L4 (5× más barato). Para medir en el arnés se predice la ventana completa.

### Filtro 2 — señal: intensidad anotada, fórmula verdadera frente a las demás de la ventana

Fracción de la intensidad (sin la región del precursor) explicada por subfórmulas, media por clase; "otras" = las demás fórmulas de la misma ventana (mediana: 50–70 por molécula).

| clase | n | tolerancia 15 ppm / 2 mDa: verdadera / otras | P(verdadera > otra) | tolerancia 5 ppm / 1 mDa: verdadera / otras | P(verdadera > otra) | filas de otras fórmulas que explican ≥ que la verdadera (5 ppm) |
|---|---|---|---|---|---|---|
| c1 (timsTOF) | 735 | 0.925 / 0.784 | 0.53 | 0.811 / 0.610 | 0.65 | 31 % |
| c2′ | 525 | 0.857 / 0.729 | 0.57 | 0.729 / 0.548 | 0.65 | 37 % |
| c2″ | 599 | 0.951 / 0.702 | 0.74 | 0.905 / 0.525 | 0.84 | 14 % |
| c3 | 536 | 0.826 / 0.718 | 0.52 | 0.709 / 0.548 | 0.60 | 41 % |

Lectura, sin maquillar:

- **Hay diferencia** (0.11–0.25 en la media, y más con tolerancia estrecha), así que el criterio de corte no se cumple y se entrena.
- **Pero la anotación por sí sola distingue mal la fórmula** en productos naturales: en c1 y c2′ una fórmula equivocada explica tanto como la verdadera un tercio de las veces, y solo en el 9–33 % de las moléculas la verdadera es la que más explica. Las fórmulas equivocadas más pobladas son también CHNO y sus subfórmulas casi coinciden en masa. En c2″ (sintéticos con heteroátomos) distingue mucho mejor, pero c2″ no decide.
- Consecuencia para el diseño: la comparación **entre** fórmulas no puede apoyarse en la anotación; la ganancia, si la hay, tiene que venir de ordenar mejor **dentro** de la fórmula (que es donde está el 95–98 % del gap según el foro).

## Tablero

| fecha | qué | resultado | coste | veredicto |
|---|---|---|---|---|
| 11-23 | Filtros baratos (job 2248253) | coste: 53 fórmulas por ventana, 13 en la selección; señal: verdadera 0.73–0.91 frente a 0.53–0.61 de intensidad anotada a 5 ppm | 3 min × 64 CPU | pasa; se entrena |
| 11-23 | Smoke de la cadena de medida (job 2248277, modelo de 300 pasos) | la cadena corre de punta a punta; 318 s por semilla para predecir toda la ventana en CPU (57,848 pares) | 6 min × 64 CPU | solo fontanería |
| 11-23 | **Base justa**: ranker de la base reentrenado con el ensemble augreg s1–s4 en `enc_*`, mismas filas (job 2248283) y evaluado sobre las filas de la base (job 2248296, semillas 0–2) | base 0.9455 / 0.4399 / 0.5165 / 0.0916 (c1 / c2′ / c2″ / c3; reproduce el tablero de la cartera); base justa c1 +0.003 [−0.001, +0.011], c2′ +0.004 [−0.009, +0.016], c2″ −0.001, c3 −0.008 [−0.015, −0.002]; pesos v3.2 −0.0001 [−0.0022, +0.0022]. OOF v2h: c1 0.9166, c2 popular 0.6125 | 52 min + 7 min × 64 CPU | empate, como ya vio la cartera: es la referencia contra la que se mide el encoder nuevo |
| 11-23 | Entrenamiento B (job 2248273): d512L6augreg iniciado con `encoder_augreg_v31_s1`, 20 épocas, lr 2e-4 | val_cos 0.683 con fórmula / 0.658 sin fórmula (s1 de partida: 0.662; ensemble de 4: 0.692). No decide nada | 1.7 h × 1 GPU | modelo de la ronda 1: `runs/2248273/fenc/best` |
| 11-23 | **Medida (a), selector, modelo B** (job 2248297, semillas 0–2, toda la ventana) | ver tabla "Medida (a)" | 16 min de predicción + 8 min × 64 CPU | **sin ganancia**: iguala dentro de la fórmula y empeora entre fórmulas |
| 11-24 | **Medida (a), selector, modelo A** (entrenamiento 2248272: 4.6 h × 1 GPU; job 2248323) | c2′: recall de la selección 0.872 frente a 0.873; top-500 propio 0.560 frente a 0.728; top-10 dentro de la fórmula 0.317 frente a 0.337 | 16 min de predicción + 9 min × 64 CPU | **sin ganancia**; peor que B entre fórmulas |
| 11-24 | **Ronda 2: ensemble de 4 fencoders** (entrenamientos 2248329–31; selector 2248393; cadenas 2248394–95; evaluación 2248396) | c2′ dentro de la fórmula −0.003 [−0.024, +0.016]; ranker: c2′ −0.005 / −0.006 frente a la base justa, v3.2 −0.0014 [−0.0039, +0.0009] sustituido y −0.0019 [−0.0036, −0.0003] añadido | 5.5 h de GPU + ~5.5 h × 64 CPU | **sin ganancia (añadido: peor). Línea cerrada** |
| 11-24 | **Medida (b), feature del ranker, modelo A** (cadenas 2248324, 2248325; evaluación 2248326) | c2′ −0.007 [−0.019, +0.005] sustituido y −0.008 [−0.018, +0.002] añadido, frente a la base justa; v3.2 −0.0013 y −0.0008 (IC cruzan 0) | 2 × 1.1 h + 24 min × 64 CPU | **sin ganancia**; cierra la ronda 1 |
| 11-23 | **Medida (b), feature del ranker, modelo B** (cadenas 2248298 "añadido" y 2248299 "sustituido"; evaluación 2248301, semillas 0–2) | ver tabla "Medida (b)" | 2 × 1.7 h + 55 min × 64 CPU | **empate**: ningún IC > 0 frente a la base ni frente a la base justa |

## Ronda 1 — medida (b): ¿mejora el ranker reentrenado? (modelo B, job 2248301)

Mismas filas que la base; solo cambia el encoder detrás de las columnas. "Sustituido" = `enc_*` vienen del fencoder; "añadido" = `enc_*` del ensemble augreg más `fenc_cos / fenc_tani / fenc_expl`.

MRR en v3.1, semillas 0–2:

| variante | c1 | c2′ | c2″ | c3 |
|---|---|---|---|---|
| base (0.320) | 0.9455 | 0.4399 | 0.5165 | 0.0916 |
| base justa (ens4) | 0.9489 | 0.4426 | 0.5151 | 0.0832 |
| B sustituido | 0.9429 | 0.4387 | 0.5105 | 0.0947 |
| B añadido | 0.9492 | 0.4384 | 0.5163 | 0.0860 |

Δ pareado [IC95]:

| variante | referencia | c1 | c2′ | c2″ | c3 | pesos v3.2 (sin c2 popular) |
|---|---|---|---|---|---|---|
| B sustituido | base | −0.003 [−0.014, +0.009] | −0.001 [−0.015, +0.013] | −0.006 [−0.026, +0.014] | +0.003 [−0.005, +0.012] | −0.0005 [−0.0033, +0.0023] |
| B añadido | base | +0.004 [−0.000, +0.011] | −0.002 [−0.015, +0.011] | −0.000 [−0.020, +0.020] | −0.006 [−0.013, +0.001] | −0.0003 [−0.0025, +0.0021] |
| B sustituido | base justa | **−0.006 [−0.015, −0.001]** | −0.004 [−0.017, +0.009] | −0.005 [−0.020, +0.011] | +0.012 [+0.004, +0.021] | −0.0003 [−0.0027, +0.0019] |
| B añadido | base justa | +0.000 [−0.001, +0.001] | −0.004 [−0.017, +0.008] | +0.001 [−0.011, +0.014] | +0.003 [−0.001, +0.007] | −0.0001 [−0.0020, +0.0016] |

Fuera de fold en holdout_v2 (variante honesta, G-frag-top100): c1 / c2 popular = 0.9166 / 0.6125 (base justa), 0.9137 / 0.6078 (B sustituido), 0.9139 / 0.6141 (B añadido).

Lectura:

- **Empate en todo lo que decide.** c2′ −0.004 [−0.017, +0.008] frente a la base justa; la proyección v3.2 se mueve en la cuarta cifra.
- **Sustituir empeora c1** frente a la base justa (IC < 0) y baja c2 popular fuera de fold (−0.005): no se adoptaría aunque c3 suba +0.012 (eso es recuperar lo que la base justa pierde en c3, no una ganancia sobre la base).
- **Añadir no aporta**: las columnas `fenc_*` no entran entre las 12 features con más ganancia del ranker, que sigue apoyándose en `enc_cos_rel` del ensemble.
- Coherente con la medida (a): dentro de la fórmula el fencoder ordena igual que el ensemble, así que el ranker no tiene información nueva.

## Ronda 1 — medida (a): ¿elige mejor los candidatos? (modelo B, job 2248297)

Mismo número de filas que la base (regla 500 ∪ COCONUT ∪ encoder hasta 800). "Top-500 propio" es el recall si solo eligiera el encoder; "dentro de su fórmula" mira solo los candidatos con la fórmula de la verdad.

| clase | scorer | recall de la selección | top-500 propio | rango de la verdad (mediana) | rango dentro de su fórmula (mediana) | top-10 dentro de su fórmula | Δ top-10 dentro de fórmula vs ens4 [IC95] |
|---|---|---|---|---|---|---|---|
| c1 | producción | 1.000 | 0.895 | 6 | 6 | 0.592 | −0.082 [−0.125, −0.038] |
| c1 | augreg s1 (1 modelo) | 1.000 | 0.925 | 4 | 4 | 0.638 | −0.035 [−0.064, −0.008] |
| c1 | augreg ens4 (4 modelos) | 1.000 | 0.946 | 3 | 3 | 0.673 | — |
| c1 | **fencoder B** | 1.000 | 0.903 | 4 | 3 | 0.664 | −0.010 [−0.042, +0.024] |
| c1 | fencoder B sin fórmula | 1.000 | 0.928 | 4 | 3 | 0.644 | −0.030 [−0.063, +0.003] |
| c1 | fencoder B + ens4 | 1.000 | 0.932 | 4 | 3 | 0.687 | +0.014 [−0.007, +0.035] |
| c2′ | producción (vio las verdades) | 0.875 | 0.737 | 34 | 22 | 0.358 | +0.022 [−0.005, +0.048] |
| c2′ | augreg s1 | 0.873 | 0.712 | 34 | 23 | 0.323 | −0.013 [−0.032, +0.005] |
| c2′ | augreg ens4 | 0.873 | 0.728 | 31 | 22 | 0.337 | — |
| c2′ | **fencoder B** | 0.872 | **0.593** | 71 | 22 | 0.335 | −0.002 [−0.028, +0.026] |
| c2′ | fencoder B sin fórmula | 0.873 | 0.712 | 44 | 24 | 0.333 | −0.003 [−0.025, +0.020] |
| c2′ | fencoder B + ens4 | 0.873 | 0.692 | 38 | 21 | 0.343 | +0.007 [−0.016, +0.029] |
| c2″ | augreg ens4 | 0.882 | 0.857 | 6 | 4 | 0.597 | — |
| c2″ | **fencoder B** | 0.845 (−0.037 [−0.057, −0.018]) | 0.797 | 13 | 4 | 0.587 | −0.010 [−0.035, +0.015] |
| c3 | augreg ens4 | 0.068 | 0.065 | 84 | 80 | 0.018 | — |
| c3 | **fencoder B** | 0.067 | 0.047 | 257 | 72 | 0.020 | +0.002 [+0.000, +0.005] |

Lectura:

- **Como selector no gana nada.** El recall de la selección de c2′ es 0.872 frente a 0.873: lo fijan la regla y COCONUT, y el canal del encoder apenas cuenta con 800 filas.
- **Entre fórmulas es peor**, como temía la crítica del plan: por sí solo deja la verdad de c2′ en el top-500 el 59 % de las veces frente al 73 % del ensemble (rango mediano 71 frente a 31). Bajo una fórmula equivocada el modelo predice un fingerprint coherente con esa fórmula y sus candidatos suben. Multiplicar por la intensidad anotada lo arregla poco (0.62).
- **Dentro de la fórmula empata**: top-10 0.335 frente a 0.337 del ensemble de 4 y 0.323 de un modelo solo (+0.012, dentro del ruido). Conocer la fórmula sube val_cos (0.658 → 0.683) pero no separa mejor los isómeros, que es lo único que importaba.
- Cautela: B parte de un encoder ya convergido sin fórmula; el modelo A (desde cero, job 2248272) depende más de la fórmula (val_cos 0.672 con / 0.619 sin en la época 10) y se mide igual cuando termine.

## Ronda 1 — medida (a) con el modelo A (desde cero, job 2248323)

Entrenamiento A (job 2248272): 50 épocas desde cero, 4.6 h × 1 GPU; mejor época 41, val_cos 0.683 con fórmula / 0.641 sin fórmula (igual que B con fórmula; depende más de ella). Modelo: `runs/2248272/fenc/best`.

| clase | scorer | recall de la selección | top-500 propio | rango de la verdad (mediana) | rango dentro de su fórmula (mediana) | top-10 dentro de su fórmula | Δ top-10 dentro de fórmula vs ens4 [IC95] |
|---|---|---|---|---|---|---|---|
| c1 | augreg ens4 | 1.000 | 0.946 | 3 | 3 | 0.673 | — |
| c1 | **fencoder A** | 1.000 | 0.891 | 4 | 3 | 0.688 | +0.015 [−0.026, +0.056] |
| c1 | fencoder A + ens4 | 1.000 | 0.944 | 3 | 3 | 0.698 | +0.024 [−0.003, +0.054] |
| c2′ | augreg ens4 | 0.873 | 0.728 | 31 | 22 | 0.337 | — |
| c2′ | **fencoder A** | 0.872 | **0.560** | 185 | 26 | 0.317 | −0.020 [−0.047, +0.007] |
| c2′ | fencoder A + ens4 | 0.873 | 0.683 | 42 | 23 | 0.327 | −0.010 [−0.032, +0.010] |
| c2′ | fencoder A sin fórmula | 0.875 | 0.693 | 54 | 31 | 0.295 | −0.042 [−0.065, −0.018] |
| c2″ | augreg ens4 | 0.882 | 0.857 | 6 | 4 | 0.597 | — |
| c2″ | **fencoder A** | 0.822 (−0.060 [−0.083, −0.039]) | 0.735 | 48 | 5 | 0.567 | −0.030 [−0.062, +0.002] |
| c3 | augreg ens4 | 0.068 | 0.065 | 84 | 80 | 0.018 | — |
| c3 | **fencoder A** | 0.065 | 0.047 | 394 | 81 | 0.018 | +0.000 [−0.005, +0.005] |

Lectura: **A no es mejor que B.** Depender más de la fórmula agrava el problema entre fórmulas (c2′: rango mediano 185 frente a 31 del ensemble; top-500 propio 0.56 frente a 0.73) y dentro de la fórmula c2′ queda igual o algo peor (0.317 frente a 0.337, n.s.). Lo único a favor es c1 dentro de la fórmula (+0.015, y +0.024 [−0.003, +0.054] mezclado con el ensemble), sin IC > 0. Como selector queda descartado con los dos modelos.

## Ronda 1 — medida (b) con el modelo A (cadenas 2248324 "añadido" y 2248325 "sustituido"; evaluación 2248326)

| variante | c1 | c2′ | c2″ | c3 |
|---|---|---|---|---|
| base (0.320) | 0.9455 | 0.4399 | 0.5165 | 0.0916 |
| base justa (ens4) | 0.9489 | 0.4426 | 0.5151 | 0.0832 |
| A sustituido | 0.9481 | 0.4358 | 0.4964 | 0.0896 |
| A añadido | 0.9491 | 0.4348 | 0.5077 | 0.0878 |

| variante | referencia | c1 | c2′ | c2″ | c3 | pesos v3.2 (sin c2 popular) |
|---|---|---|---|---|---|---|
| A sustituido | base | +0.003 [−0.003, +0.011] | −0.004 [−0.017, +0.008] | −0.020 [−0.041, +0.001] | −0.002 [−0.009, +0.006] | −0.0016 [−0.0039, +0.0008] |
| A añadido | base | +0.004 [−0.001, +0.011] | −0.005 [−0.018, +0.007] | −0.009 [−0.029, +0.011] | −0.004 [−0.012, +0.004] | −0.0011 [−0.0032, +0.0012] |
| A sustituido | base justa | −0.001 [−0.003, +0.001] | −0.007 [−0.019, +0.005] | **−0.019 [−0.037, −0.001]** | +0.006 [−0.001, +0.014] | −0.0013 [−0.0034, +0.0007] |
| A añadido | base justa | +0.000 [−0.001, +0.001] | −0.008 [−0.018, +0.002] | −0.007 [−0.020, +0.005] | +0.005 [−0.001, +0.011] | −0.0008 [−0.0024, +0.0008] |

Fuera de fold en holdout_v2 (honesta, G-frag-top100), c1 / c2 popular: 0.9177 / 0.6163 (A sustituido), 0.9138 / 0.6135 (A añadido); base justa 0.9166 / 0.6125.

## Cierre de la ronda 1 (11-24)

- **Qué se midió:** dos fencoders d512L6augreg (B: iniciado en augreg s1, 1.7 h de GPU; A: desde cero, 4.6 h de GPU), como selector (a) y como feature del ranker reentrenado, sustituyendo o añadiendo (b), en v3.1 semillas 0–2, contra la base 0.320 y contra la base justa.
- **Resultado:** ningún IC > 0 en c1, c2′ ni en la proyección v3.2, en ninguna de las 6 comparaciones. c2′ va de −0.001 a −0.008 (todos los IC cruzan 0). c2 popular fuera de fold se mueve ±0.005. Con A, c2″ empeora (−0.019 [−0.037, −0.001] sustituyendo).
- **Por qué:** conocer la fórmula mejora val_cos pero no el orden de los isómeros dentro de la fórmula (top-10 0.317–0.335 frente a 0.337 del ensemble), y entre fórmulas lo empeora.
- **Coste total:** 6.3 h de GPU, ~9 h × 64 CPU.
- **Veredicto:** ronda 1 sin ganancia. Ronda 2 (última): ensemble de 4 fencoders tipo B frente al ensemble de 4 augreg.

## Ronda 2 — ensemble de 4 fencoders (11-24)

Tres fencoders más con la receta de B, iniciados en augreg s2, s3 y s4 (jobs 2248329, 2248330, 2248331; 1.8 h × 1 GPU cada uno; val_cos 0.683–0.684 con fórmula). Ensemble E = media de las probabilidades de los 4 (`runs/{2248273,2248329,2248330,2248331}/fenc/best`), contra el ensemble augreg de 4: misma cantidad de modelos a cada lado.

Medida (a) (job 2248393):

| clase | scorer | recall de la selección | top-500 propio | rango de la verdad (mediana) | top-10 dentro de su fórmula | Δ top-10 dentro de fórmula vs ens4 [IC95] |
|---|---|---|---|---|---|---|
| c1 | augreg ens4 | 1.000 | 0.946 | 3 | 0.673 | — |
| c1 | **fencoder E** | 1.000 | 0.918 | 4 | 0.690 | +0.016 [−0.008, +0.039] |
| c1 | fencoder E + ens4 | 1.000 | 0.939 | 4 | 0.686 | +0.012 [+0.001, +0.026] |
| c2′ | augreg ens4 | 0.873 | 0.728 | 31 | 0.337 | — |
| c2′ | **fencoder E** | 0.872 | 0.623 | 74 | 0.333 | −0.003 [−0.024, +0.016] |
| c2′ | fencoder E + ens4 | 0.873 | 0.695 | 38 | 0.340 | +0.003 [−0.012, +0.018] |
| c2″ | augreg ens4 | 0.882 | 0.857 | 6 | 0.597 | — |
| c2″ | **fencoder E** | 0.863 (−0.018 [−0.037, −0.002]) | 0.822 | 8 | 0.618 | +0.022 [+0.005, +0.040] |
| c3 | augreg ens4 | 0.068 | 0.065 | 84 | 0.018 | — |
| c3 | **fencoder E** | 0.067 | 0.055 | 209 | 0.020 | +0.002 [+0.000, +0.005] |

Medida (b) (cadenas 2248394 "añadido" y 2248395 "sustituido"; evaluación 2248396), Δ pareado [IC95]:

| variante | referencia | c1 | c2′ | c2″ | c3 | pesos v3.2 (sin c2 popular) |
|---|---|---|---|---|---|---|
| E sustituido | base | **−0.006 [−0.015, −0.000]** | −0.002 [−0.017, +0.013] | +0.002 [−0.019, +0.024] | −0.007 [−0.013, +0.000] | −0.0016 [−0.0042, +0.0010] |
| E añadido | base | +0.003 [−0.002, +0.011] | −0.003 [−0.016, +0.011] | −0.010 [−0.031, +0.012] | **−0.014 [−0.022, −0.007]** | −0.0021 [−0.0045, +0.0004] |
| E sustituido | base justa | −0.009 [−0.022, −0.000] | −0.005 [−0.018, +0.008] | +0.004 [−0.009, +0.018] | +0.002 [−0.005, +0.009] | −0.0014 [−0.0039, +0.0009] |
| E añadido | base justa | −0.000 [−0.002, +0.001] | −0.006 [−0.017, +0.004] | −0.008 [−0.020, +0.004] | −0.006 [−0.011, −0.000] | **−0.0019 [−0.0036, −0.0003]** |

MRR: E sustituido 0.9399 / 0.4380 / 0.5189 / 0.0851; E añadido 0.9484 / 0.4368 / 0.5067 / 0.0773. Fuera de fold (honesta), c1 / c2 popular: 0.9155 / 0.6103 (sustituido), 0.9170 / 0.6087 (añadido); base justa 0.9166 / 0.6125.

Lectura: el ensemble mejora algo el orden dentro de la fórmula en c1 y c2″ (IC > 0 solo en c2″, que no decide, y en la mezcla de c1), nada en c2′, y eso no llega al ranker: sustituir empeora c1 (IC < 0) y añadir empeora c3 y la proyección v3.2 (IC < 0). c2 popular fuera de fold baja 0.002–0.004. Coste de la ronda: 5.5 h de GPU, ~5.5 h × 64 CPU; predecir con 4 modelos cuesta 4× (21 min por semilla en yuca para toda la ventana).

## Cierre de la línea (11-24)

**Cerrado tras dos rondas sin IC > 0: el encoder condicionado por la fórmula del candidato (un modelo iniciado en augreg, uno desde cero y un ensemble de 4) no mejora c1, c2′ ni la proyección v3.2 como selector ni como feature del ranker; conocer la fórmula sube val_cos (0.66 → 0.68) pero no ordena mejor los isómeros dentro de la fórmula y ordena peor entre fórmulas.**

- No se usaron las semillas 3–4 (siguen reservadas), no se preparó zip y no se integró nada.
- Quedan como artefactos: modelos en `runs/{2248272,2248273,2248329,2248330,2248331}/fenc/best`, evaluaciones en `runs/{2248301,2248326,2248396}/eval`, medidas de selector en `runs/{2248297,2248323,2248393}/recall`, rankers reentrenados en `runs/<cadena>/models`.
- Subproducto útil para la cartera: la **base justa** (ranker reentrenado con el ensemble augreg, `runs/2248283/models/g_frag_top100`) empata con la base 0.320 (v3.2 −0.0002 [−0.0024, +0.0021]).
- Sin resolver: la base da c2″ 0.5165 en mi evaluación frente a 0.519 en el tablero de la cartera.
