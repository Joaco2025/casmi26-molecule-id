# Kernel de diagnóstico «grupo débil» (`jqnx25/casmi26-gpu-infer-weak`)

Es el kernel del 0.353 (`kaggle/inference_gpu`, mismos 4 datasets) con dos interruptores de diagnóstico encendidos
en `infer.py`. Ese archivo es una copia del `infer.py` del commit 1f0a49b (el que corrió en el diagnóstico «solo
rank 1») más el interruptor `ANSWER_MODE`. **No** es el `infer.py` actual del repo, que ya pide `casmi.twins` y no
corre con el dataset de código del 0.353.

- `PRIOR_OVERRIDE = {'answer_if': 'no_lib_hit'}`: solo conservan la lista las moléculas sin hit de librería
  (coseno < tau 0.8). Es la partición ya usada en 58889500.
- `ANSWER_MODE = 'pos_only'`: de esas, solo las que tienen todos los espectros en modo positivo.

Las demás moléculas reciben el relleno `C`, que nunca acierta.

## Qué mide

El score público es **exactamente** lo que aportan al 0.353 las moléculas sin evidencia de librería y solo con
espectros positivos. Es nuestro equivalente del «grupo débil» que publicó ishankarnick (sin match de librería
> 0.825, sin cambio del overlay, solo espectros positivos), que en el linaje público de 0.500 aporta **0.127**.

## Qué decide

Dónde está la distancia de 0.15 con los notebooks públicos:

| score de este kernel | lectura |
|---|---|
| ≈ 0.12–0.14 (como ellos) o más | en el grupo sin evidencia rendimos igual o mejor; la distancia está en las moléculas con evidencia de librería o con espectro negativo (ellos sacan 0.373 ahí): ahí hay que trabajar |
| ≤ 0.09 | también perdemos en el grupo sin evidencia: el problema es el ranker o el pool en general |

Aviso: los estratos no son idénticos (el umbral 0.825 de ellos usa otra similitud, y además excluyen los cambios
del overlay), así que la comparación es aproximada: ±0.02.

## Revisar en el log

- `prior: {'prefix': 'none', 'answer_if': 'no_lib_hit'}`;
- `answer_mode stage: mode=pos_only rows=400 kept=K placeholder=400-K`. En el test visible todas las moléculas
  tienen hit de librería, así que `kept=0`: es lo esperado;
- `submission valid` en cada etapa y ningún `WARNING` nuevo. La etapa ICEBERG puede no tener nada que puntuar en
  el visible: debe dejar la submission del ranker.

No es candidato a final.
