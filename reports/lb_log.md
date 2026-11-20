# Registro de submissions al leaderboard

| fecha (UTC) | ref | kernel | qué es | público | local (c1 / c2 / c3 / media) |
|---|---|---|---|---|---|
| 2026-11-20 05:36 | 58597662 | jqnx25/casmi26-ruta3-infer v2 | Fase 1: búsqueda en librería + pool COCONUT∪train (sin PubChem), tau 0.8, commit 2cfb177 | **0.166** | 0.915 / 0.127 / 0 / 0.347 |

## Lectura

El local da 0.347 con las tres clases pesadas por igual; el público da 0.166. Si la Clase 1 rindiera en el test oculto como en local (~0.9) y el resto como la Clase 2 local (~0.13), el 0.166 implicaría que **solo ~5–10% del test público es Clase 1**. Dos cosas pueden explicarlo, y probablemente pesan ambas:

- el test oculto es casi todo Clase 2/3;
- la búsqueda en librería rinde peor en el timsTOF real que en enveda-np-examples.

Consecuencia para la Fase 2: el margen está en las Clases 2 y 3. Para la 2 hace falta el pool completo con el prior de PubChem y un ranker aprendido; para la 3, generación de candidatos. Más precisión en la Clase 1 apenas mueve el score. Como referencia, los notebooks públicos más simples (cosine baseline) marcaban ~0.33 y el monocultivo ~0.495.
