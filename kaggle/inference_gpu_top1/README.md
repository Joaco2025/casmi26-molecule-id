# Kernel de diagnóstico «solo rank 1» (`jqnx25/casmi26-gpu-infer-top1`)

Es el kernel del 0.353 (`kaggle/inference_gpu`: mismos datasets, mismo código) con **una sola línea cambiada** en
`infer.py`: `KEEP_TOP = 1`. Tras todas las etapas (ranker, ICEBERG), cada lista se recorta a su primer intento.
Aquí `infer.py` es una copia (no un enlace) de `kaggle/inference/infer.py`; `diff` debe dar solo esa línea.

## Qué mide

El score público de este kernel es **exactamente** lo que aportan los rank 1 del 0.353 (59025810): mismas listas,
recortadas. Lo que falte hasta 0.353 es lo que valen los puestos 2–25 en el test oculto.

## Qué decide

Si los puestos 2–25 valen poco (≤ ~0.02), se pueden dedicar a hipótesis alternativas (candidatos generados, NPs
virtuales, otra fórmula, otro canal) sin arriesgar nada; si valen mucho, hay que protegerlos como hasta ahora.
En el arnés el rank 1 lleva 0.435 de 0.536 en c2′ y 0.095 de 0.131 en c3; los notebooks públicos midieron en el
tablero que, sin evidencia de librería, «la respuesta está en el rank 1 o no está».

## Revisar en el log

- `submission valid` tres veces (ranker, ICEBERG, recorte);
- `iceberg stage: ... changed_top1=0`;
- `keep_top stage: k=1 rows=400 guesses N -> 400`;
- ningún `WARNING`.

No es candidato a final.
