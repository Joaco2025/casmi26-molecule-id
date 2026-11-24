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
