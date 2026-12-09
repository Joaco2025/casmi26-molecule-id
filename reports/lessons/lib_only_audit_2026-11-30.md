# Filas «solo de librería» y la regla «coincidencia casi exacta primero» (2026-11-30)

Seguimiento de `visible_exact_match_2026-11-29.md`: en el test visible la verdad es el mejor hit de librería con
coseno 1.000 en 400/400 moléculas, pero el ranker de producción (`prefix: "none"`) la pone primera en el 1 %.
Esta nota mide, en el arnés fuera de fold, la hipótesis que se propuso para explicarlo y la regla que lo arreglaría.
No cambia nada de producción.

Entradas: los scores fuera de fold de producción (`runs/2250563/oof.parquet`, receta P1: v2h ∪ v3.1, todas las
clases, 500 rondas), unidos fila a fila con las exportaciones `runs/2248731/topn` (v2h) y `runs/2248346/topn` (v3.1)
para tener `in_pool` y `lib_matched`. Orden de referencia: el score fuera de fold sin prefijo, como el `cv_none` de
`ltr_union_cv.py`. IC95: bootstrap pareado por clúster (identidad de la verdad). «v3.2» = 0.14·c1 + 0.17·c2 v2h +
0.12·c2′ + 0.06·c2″ + 0.11·c3 (referencia 0.3612).

| qué | job | salida |
|---|---|---|
| auditoría (tablas 1–4) | 2251115, 2251133 (rerun con el prefijo «estricto») | `reports/lessons/lib_only_audit_2251133.json` |
| ¿existen filas solo de librería? (exportaciones y test visible) | 2251117 | log `logs/casmi-py_2251117.out` |
| test visible con `prefix` none / 0.98 / 0.95 | 2251110 / 2251111 / 2251112 (inferencia), 2251128–30 (puntuación) | `runs/22511{10,11,12}/submission_test.csv` |
| reentreno fuera de fold sin `in_pool` | 2251119 | `reports/lessons/lib_only_retrain_noinpool_2251119.json` |
| reentreno fuera de fold sin los señuelos de librería de c2b/c2″ | 2251136 | `reports/lessons/lib_only_retrain_hitdecoys_2251136.json` |
| Δ v3.2 de los dos reentrenos | 2251143 | log `logs/casmi-py_2251143.out` |
| modelo con todos los datos sin esos señuelos + test visible | 2251141 | `data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone_libhitdrop_2251141`, `runs/2251141/` |

## 1. La hipótesis «solo de librería» es falsa: esas filas no existen

El pool de candidatos incluye las estructuras de la librería (train, GNPS, MassBank), así que todo hit de librería
cae dentro del pool. Una fila con `in_pool = 0` es siempre un candidato generado:

| exportación | filas | `in_pool=0` (todas generadas) | `in_pool=1` con hit de librería | `in_pool=0`, no generada, con hit |
|---|---|---|---|---|
| v2h | 3,849,357 | 714,496 | 28,887 | **0** |
| v3.1 | 3,838,779 | 706,388 | 25,391 | **0** |

En el test visible (job 2251117, `candidate_frame` con el pool y la librería de inferencia) pasa lo mismo: la
verdad está **en el pool en 400/400** (pop > 0 en 399, en COCONUT en 0) y no hay ni una fila solo de librería.
Mediana de picos emparejados de la verdad: 15 (p05 5); su posición en el orden por reglas: mediana 118.

Por clase, la verdad del arnés está en el pool o no está (las de c3 solo como generadas):

| clase | n | en el pool: cuota / MRR / hit@1 | solo de librería | sin fila (ausente) | coseno de la verdad (p50) y cuota ≥ 0.98 |
|---|---|---|---|---|---|
| v2h c1 | 1225 | 1.000 / 0.930 / 0.906 | 0 | 0 | 0.910; 2.9 % |
| v3.1 c1 | 1225 | 1.000 / 0.929 / 0.907 | 0 | 0 | 0.912; 2.9 % |
| v2h c2 | 1000 | 0.923 / 0.737 / 0.630 | 0 | 0.077 | sin espectro público (0) |
| v2h c2b | 1000 | 0.978 / 0.807 / 0.719 | 0 | 0.022 | 0 |
| v3.1 c2′ | 1000 | 0.887 / 0.604 / 0.490 | 0 | 0.113 | 0 |
| v3.1 c2″ | 1000 | 0.910 / 0.673 / 0.587 | 0 | 0.090 | 0 |
| v2h c3 / v3.1 c3 | 1000 | (generadas 0.294 / 0.320: MRR 0.343 / 0.408) | 0 | 0.706 / 0.680 | — |

Cuando la verdad pierde, el ganador nunca es una fila solo de librería: es una fila del pool (90–95 %) o un generado.

**Lo que sí es cierto de la intuición original:** los hits casi exactos del arnés son mayoritariamente señuelos, pero
señuelos *dentro del pool*. Mejor hit de librería con coseno ≥ 0.98 (respuesta / n, y cuántas veces el ranker ya lo
pone primero):

| clase | ≥ 0.98, < 6 picos | ≥ 0.98, ≥ 6 picos |
|---|---|---|
| v2h c1 | 11/25 (top-1 del ranker 8) | **24/24** (top-1 24) |
| v3.1 c1 | 11/17 (7) | **24/24** (24) |
| v2h c2 | 0/17 (2) | 0/26 (6) |
| v2h c2b | 0/14 (0) | 0/51 (**0**) |
| v2h c3 | 0/16 (2) | 0/8 (1) |
| v3.1 c2′ | 0/10 (4) | 0/15 (3) |
| v3.1 c2″ | 0/5 (0) | 0/11 (1) |
| v3.1 c3 | 0/17 (5) | 0/16 (4) |

Con ≥ 6 picos: 48 respuestas (todas de c1, y el ranker ya acierta las 48) frente a 127 señuelos. En c2b, el grupo
de estructuras enveda-180 con sus espectros ocultos, el ranker no pone nunca primero un hit ≥ 0.98 (0/65): aprendió
que en ese contexto el hit casi idéntico es un vecino de la serie. Las moléculas del test visible son justo
estructuras enveda-180, así que la lectura más probable (no demostrada) es que el modelo las trata como c2b y
degrada su coincidencia exacta. No es un efecto de `in_pool`.

**¿Daña el modelo a las verdades de clase 1 fuera del pool?** No se puede medir porque no existen: en el arnés hay
0 de 2,450 y en el visible 0 de 400. Las verdades c1 con coseno ≥ 0.98 (35 por familia) tienen MRR 0.957 / 0.919 y
hit@1 0.91 / 0.89. Los fallos son los hits con menos de 6 picos.

## 2. Barrido de la regla en el arnés (orden fuera de fold, pareado contra producción)

«Forzar» = poner primero el mejor hit (coseno más alto y, en empate, más picos) si coseno ≥ t y picos ≥ m. La
variante «solo si el hit es solo de librería» no se activa nunca (Δ = 0 en todas las celdas, por la sección 1).
`prefix` = la puerta numérica de producción (`_gated_first`: todas las estructuras del prefijo con coseno ≥ t y en
orden de coseno, sin mínimo de picos). La variante «estricta» descarta además las estructuras del prefijo sin fila
puntuada.

| regla | Δ v3.2 [IC95] | activaciones (acierto / error) | Δ por clase donde se mueve |
|---|---|---|---|
| forzar t 0.999, m 10 | **−0.0001** [−0.0003, −0.0000] | 9 (0 / 9) | c2′ −0.0008 |
| forzar t 0.999, m 6 | −0.0004 [−0.0007, −0.0001] | 18 (0 / 18) | c2′ −0.0018 |
| forzar t 0.99, m 6 | −0.0010 [−0.0015, −0.0005] | 76 (0 / 76) | c2b −0.0117, c2 −0.0028 |
| **forzar t 0.98, m 6** | **−0.0020** [−0.0028, −0.0014] | 175 (48 / 127) | c1 0.000 (las 48 ya eran top-1); c2 −0.0071, c2b −0.0204, c2′ −0.0036, c2″ −0.0030, c3 −0.0005 / −0.0020 |
| forzar t 0.98, m 4 | −0.0028 [−0.0037, −0.0020] | 242 (55 / 187) | c1 v2h −0.0016 |
| forzar t 0.98, m 10 | −0.0012 [−0.0018, −0.0007] | 100 (12 / 88) | c2b −0.0157 |
| forzar t 0.95, m 6 | −0.0034 [−0.0046, −0.0020] | 630 (367 / 263) | c1 v3.1 +0.0030 [0.000, +0.009]; c2b −0.041 |
| forzar t 0.90, m 4 | −0.0086 [−0.0106, −0.0065] | — | c2b −0.074 |
| `prefix` 0.999 estricto | −0.0009 [−0.0014, −0.0004] | 22 cambios | c2 −0.0023, c2′ −0.0025 |
| `prefix` 0.98 estricto | −0.0035 [−0.0049, −0.0022] | 171 cambios (7 a hit@1) | c2b −0.028, c2 −0.013 |
| `prefix` 0.95 estricto | −0.0059 [−0.0078, −0.0039] | — | c2b −0.055 |
| `prefix` 0.999 / 0.98 / 0.95 literal | −0.0038 / −0.0061 / −0.0082 | — | c1 −0.023 / −0.024 / −0.020 |

Lecturas:

- **A t ≥ 0.98 la regla no es rara en el arnés:** se activa en 175 moléculas (m ≥ 6) y acierta 48, que el ranker
  ya tenía primero. Las 127 activaciones erróneas son señuelos del pool con espectro casi idéntico (c2b sobre todo).
  Por eso ninguna celda es positiva: el ranker ya pone primero la coincidencia casi exacta cuando es la respuesta.
- La versión barata casi neutra es **t 0.999 y ≥ 10 picos** (−0.0001, 9 activaciones). t 0.98 con ≥ 6 picos
  cuesta −0.002 de v3.2, y la puerta de producción (`prefix` 0.98) cuesta −0.0035 en su versión estricta.
- El «literal» castiga c1 porque `_gated_first` conserva las estructuras del prefijo sin fila puntuada. En el arnés
  son 42 / 29 moléculas c1 y nunca son la verdad; lo más probable es que sean identidades ocultas por el holdout, que
  `pool_gen_frame` quita de las filas y `assemble` quitaría de la lista. La versión estricta es la estimación fiel en
  el arnés. En Kaggle no hay exclusiones, pero una estructura del prefijo que la selección no puntúe entra sin pasar
  por la puerta; eso es un defecto menor de la puerta numérica.

## 3. El test visible con la regla

Modelo `data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone`, `infer.py --local` (HEAD ce3cddb, 4 workers),
`CASMI_PRIOR_OVERRIDE`, puntuado con `scripts/visible_check.py`:

| `prefix` | MRR@25 | hit@1 | tiempo |
|---|---|---|---|
| `"none"` (producción, esta corrida) | 0.081 | 0.010 | 611 s |
| `"none"` (submission del 0.353, kernel GPU, nota anterior) | 0.108 | 0.010 | — |
| **0.98** | **1.000** | **1.000** | 613 s |
| **0.95** | **1.000** | **1.000** | 597 s |

Las dos corridas válidas (`submission valid`). La clave `"prefix"` **no puede exigir un mínimo de picos
emparejados**: solo acepta `"none"`, `"agree"`, `"always"` o un número (coseno). Propuesta, no implementada en
producción: aceptar `{"cos": 0.999, "matched": 10}` en `_gated_first` y descartar las estructuras sin fila
puntuada. Como en el visible todas las verdades tienen coseno 1.000, `prefix` 0.999 también daría 1.000; con
≥ 10 picos quedarían fuera las verdades con menos picos (p05 = 5), así que el visible bajaría algo.

## 4. ¿Ayuda reentrenar? (fuera de fold, receta de producción, mismos folds, 500 rondas, contra `ceiling_cv_2250563.json`)

El experimento pedido («quitar del entrenamiento las filas solo de librería señuelo de c2b y c2″») quita 0 filas,
porque no existen. Se corrieron en su lugar las dos variantes con sentido:

| variante | c1 v2h | c1 v3.1 | c2 v2h | c2b | c2′ | c2″ | c3 v2h / v3.1 | Δ v3.2 |
|---|---|---|---|---|---|---|---|---|
| sin la feature `in_pool` (2251119) | +0.0046 [−0.0010, +0.0115] | −0.0045 [−0.014, +0.004] | +0.0006 | +0.0017 | −0.0016 | +0.0046 | −0.0032 / −0.0004 | −0.0005 [−0.0029, +0.0019] |
| sin los señuelos con hit ≥ 0.8 de c2b y c2″ (839 filas; 2251136) | −0.0002 [−0.006, +0.006] | −0.0060 [−0.014, +0.001] | −0.0025 [−0.011, +0.007] | **+0.0077** [+0.0012, +0.0146] | −0.0076 [−0.018, +0.003] | +0.0001 | −0.0009 / +0.0012 | −0.0020 [−0.0044, +0.0003] |

- Sin `in_pool` es neutro, como se esperaba: en el entrenamiento `in_pool = 1 − is_generated` fila a fila, así que
  la feature es redundante. En el visible no cambiaría nada (la verdad tiene `in_pool = 1`), por eso no se entrenó
  el modelo con todos los datos de esta variante.
- Quitar los señuelos de librería de c2b/c2″ no daña c1 ni c2 de forma significativa, así que se entrenó el modelo
  con todos los datos y se probó en el visible (job 2251141): **MRR@25 0.266, hit@1 0.088** (producción 0.081 / 0.010; 586 s, `submission valid`; un WARNING de metadatos: el
modelo no guarda weights/tau y se asumen los de producción, que son los mismos). Quitar solo 839 filas señuelo
triplica el MRR del visible: confirma que el castigo a la coincidencia exacta viene de los señuelos casi idénticos de
las moléculas tipo enveda-180 del entrenamiento. Pero no basta (hit@1 9 %) y en el arnés cuesta −0.0020 [−0.0044,
+0.0003] de v3.2 (c2′ −0.008), sin ganancia esperable en el oculto. No se propone para producción.

## Veredicto

1. **La hipótesis del entrenamiento era errónea en su mecanismo.** No hay filas «solo de librería» ni en el arnés ni
   en el visible: el pool contiene las estructuras de la librería. Lo que sí pasa es que los hits casi exactos del
   arnés son en su mayoría señuelos del pool (127 de 175 con ≥ 6 picos), concentrados en c2b, y el ranker aprendió a
   degradarlos en moléculas tipo enveda-180, que es justo lo que es el test visible.
2. **«Coincidencia casi exacta primero» no es gratis en el arnés:** con t 0.98 y ≥ 6 picos cuesta −0.0020 [−0.0028,
   −0.0014] de v3.2 sin ganar nada en c1; con `prefix` 0.98 de producción cuesta −0.0035 (estricta) a −0.0061
   (literal). Lo único casi neutro es **t 0.999 con ≥ 10 picos (−0.0001)**, que hoy no se puede expresar con
   `prior.json`.
3. **En el visible la regla lo arregla del todo** (0.081 → 1.000 con `prefix` 0.98 o 0.95). Para el oculto, que no
   tiene copias exactas, no aporta nada esperable y el arnés dice que cuesta un poco. Recomendación: no tocar la
   submission de score. Si para la entrega del curso hace falta que el sistema no falle con el espectro idéntico
   delante, implementar la puerta `{"cos": 0.999, "matched": 10}` estricta (coste ≈ 0 en el arnés). Si no se
   implementa, usar `prefix` 0.999, que cuesta −0.0009 en su versión estricta y hasta −0.004 en la literal.
4. **Sobre el daño a c1 fuera del pool:** no hay ninguna verdad c1 fuera del pool, así que no se puede medir. Dentro
   del pool, las c1 con coseno ≥ 0.98 y ≥ 6 picos ya salen primeras 48/48.
5. **El reentreno no ayudó** en el arnés (Δ v3.2 −0.0005 y −0.0020, IC con el cero dentro). El reentreno sin
   señuelos sube el visible de 0.081 a 0.266. Eso confirma el mecanismo, pero se queda lejos del 1.000 de la regla.
