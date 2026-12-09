# Etapa de cabeza: ¿conviene cambiar más líderes que el 2 %? (2026-12-01 UTC)

El kernel de cabeza (`casmi26-gpu-infer-head` v1, 2 % de cambios de líder) sacó **0.366** en el tablero: +0.013
sobre el 0.353, cuando el arnés esperaba +0.004. Pregunta: si el tablero premia tanto esta etapa, ¿una cabeza más
agresiva es el siguiente candidato? **Respuesta: no.** No se construyó ni se subió nada.

## Qué se midió

- Mismo modelo y mismos datos que el candidato enviado (`head_stage_candidate_2026-11-30.md`): conjunto
  `ice_only`, regla `reorder`, K = 10, fuera de fold, contra la lista del 0.353.
- Solo cambia el umbral de confianza, es decir, la tasa de cambio de líder: 2, 5, 8, 10, 15, 20 y 30 %.
- Job 2251434 (`scripts/head_stage_oof.py oof --rates ...`), salida `head_stage_oof_rates_2026-12-01.json`.
- Comparación pareada contra la tasa enviada (2 %): jobs 2251438–2251440 (`scripts/head_rr_pair.py`), salidas
  `head_rate_pair_r0050_{s34,all}_2026-12-01.json` y `head_rate_pair_r0080_s34_2026-12-01.json`.

## Resultado contra el 0.353 (Δ v3.2, IC95)

| tasa | s0–2 (elección) | s3–4 (confirmación) | líderes cambiados / correctos perdidos / verdades subidas (s3–4) |
|---|---|---|---|
| 2 % (enviada) | +0.0033 [+0.0019, +0.0046] | +0.0037 [+0.0021, +0.0055] | 84 / 2 / 30 |
| 5 % | +0.0049 [+0.0030, +0.0067] | +0.0049 [+0.0026, +0.0074] | 194 / 15 / 52 |
| 8 % | +0.0059 [+0.0036, +0.0083] | +0.0048 [+0.0020, +0.0074] | 297 / 34 / 66 |
| 10 % | +0.0063 [+0.0036, +0.0089] | +0.0041 [+0.0010, +0.0069] | 371 / 45 / 73 |
| 15 % | +0.0065 [+0.0034, +0.0096] | +0.0027 [−0.0007, +0.0062] | 549 / 78 / 95 |
| 20 % | +0.0065 [+0.0031, +0.0102] | +0.0023 [−0.0021, +0.0065] | 703 / 103 / 114 |
| 30 % | +0.0044 [+0.0000, +0.0088] | −0.0017 [−0.0066, +0.0037] | 1,015 / 182 / 150 |

- En las semillas de elección la ganancia sube hasta el 15–20 %. En las de confirmación el máximo está en el
  5–8 % y después cae: la subida de s0–2 por encima del 8 % es sobreajuste del umbral.
- Cada líder extra por encima del 2 % rinde menos: del 2 al 5 % se cambian 110 más, con 13 correctos perdidos y
  22 verdades subidas.

## Pareado contra la tasa enviada (2 %)

| candidata | semillas | Δ v3.2 [IC95] | c1 (v2h) | c1 (v3.1) | c2 popular |
|---|---|---|---|---|---|
| 5 % | s3–4 | +0.0012 [−0.0003, +0.0027] | −0.0010 [−0.0047, +0.0022] | +0.0010 [−0.0031, +0.0064] | +0.0030 [−0.0042, +0.0098] |
| 5 % | todas | +0.0014 [+0.0005, +0.0025] | +0.0000 [−0.0017, +0.0021] | +0.0012 [−0.0024, +0.0061] | +0.0054 [+0.0013, +0.0096] |
| 8 % | s3–4 | +0.0011 [−0.0009, +0.0030] | −0.0041 [−0.0093, +0.0009] | +0.0000 [−0.0045, +0.0057] | −0.0014 [−0.0108, +0.0073] |

## Lectura

- **5 %:** +0.001 sobre la enviada. En las semillas de confirmación el IC incluye el cero; solo es positivo con
  todas las semillas, que incluyen las que fijaron el umbral. No cumple la regla de envío (IC > 0 en confirmación)
  y +0.001 está por debajo del ruido del tablero (±0.004).
- **8 % o más:** la clase 1 empieza a perder (−0.004 con el 8 %) y el c2 popular deja de ganar. Descartado.
- El +0.013 del tablero frente al +0.004 del arnés no se explica subiendo la tasa. Con sd ≈ 0.004–0.005 para una
  diferencia entre dos kernels casi iguales, +0.013 es compatible con una ganancia real de +0.004 a +0.02.
- **Decisión:** se queda el 2 %. Si alguna vez sobra un envío, la variante del 5 % es barata (solo cambia el umbral
  de `head.json` a 0.7444, sin reentrenar), pero no es prioridad.
