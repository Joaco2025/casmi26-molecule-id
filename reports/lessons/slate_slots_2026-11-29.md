# Slots 2..25 con el rango 1 fijo (2026-11-29)

Script `scripts/slate_slots.py` (test `tests/test_slate_slots.py`, job `jobs/casmi_slate_slots.slurm`). OOF del ranker de
producción `runs/2250563/oof.parquet` (8,450 moléculas), fórmula desde `runs/2248346/topn` y `runs/2248731/topn`.
El rango 1 es siempre el top del ranker; cada política solo reordena los rangos 2..25 (pool = primeras 60 o 200
identidades). Δ pareados contra el orden base, IC95 por bootstrap de clústeres (identidad verdad), 1000 réplicas.
JSON: `reports/lessons/slate_slots_2250961.json` (todas las políticas, pools 60 y 200) y
`reports/lessons/slate_slots_2250970.json` (barrido extra de λ de MMR, pool 60).

## Dónde está el MRR (orden base)

| clase | n | MRR | hit@1 | verdad en lista | aporte r1 | aporte r2-5 | aporte r6-25 |
|---|---|---|---|---|---|---|---|
| v2h:c1 | 1225 | 0.9298 | 0.906 | 1.000 | 0.9061 | 0.0211 | 0.0026 |
| v2h:c2 (c2 popular) | 1000 | 0.6805 | 0.581 | 0.923 | 0.5810 | 0.0922 | 0.0074 |
| v2h:c2b | 1000 | 0.7893 | 0.703 | 0.978 | 0.7030 | 0.0790 | 0.0074 |
| v2h:c3 | 1000 | 0.1010 | 0.066 | 0.294 | 0.0660 | 0.0263 | 0.0086 |
| v31:c1 | 1225 | 0.9290 | 0.907 | 1.000 | 0.9069 | 0.0190 | 0.0031 |
| v31:c2p (c2') | 1000 | 0.5355 | 0.435 | 0.887 | 0.4350 | 0.0879 | 0.0127 |
| v31:c2q (c2'') | 1000 | 0.6128 | 0.534 | 0.910 | 0.5340 | 0.0701 | 0.0087 |
| v31:c3 | 1000 | 0.1307 | 0.095 | 0.320 | 0.0950 | 0.0288 | 0.0069 |

v3.2 base = 0.3612.

## Políticas (Δ vs base; v3.2 y clases que vigila la regla)

| política | v3.2 Δ [IC95] | v31:c1 Δ | v2h:c2 Δ | v31:c2p Δ | v31:c2q Δ | v31:c3 Δ |
|---|---|---|---|---|---|---|
| reverse (control) | −0.0327 [−0.0355, −0.0301] | −0.0177 | −0.0836 | −0.0781 | −0.0634 | −0.0261 |
| oracle_200 (verdad a r2 si está en la lista) | +0.0456 [+0.0423, +0.0487] | +0.0244 | +0.0715 | +0.1255 | +0.1092 | +0.0768 |
| oracle_25 (ídem, solo si ya está en top 25) | +0.0281 [+0.0258, +0.0305] | +0.0163 | +0.0520 | +0.0775 | +0.0542 | +0.0403 |
| rr_formula@60 | −0.0010 [−0.0014, −0.0006] | +0.0000 | −0.0022 | −0.0029 | −0.0034 | −0.0005 |
| rr_gen@60 | −0.0023 [−0.0028, −0.0019] | −0.0013 | −0.0071 | −0.0089 | −0.0071 | +0.0049 |
| rr_gen_of@60 | −0.0089 [−0.0099, −0.0079] | −0.0066 | −0.0279 | −0.0264 | −0.0204 | +0.0109 |
| rr_coco@60 | −0.0030 [−0.0036, −0.0024] | −0.0012 | −0.0082 | −0.0093 | −0.0092 | +0.0022 |
| rr_combo@60 | −0.0030 [−0.0036, −0.0023] | −0.0012 | −0.0087 | −0.0081 | −0.0099 | +0.0023 |
| reserved@60 | −0.0085 [−0.0096, −0.0074] | −0.0061 | −0.0260 | −0.0256 | −0.0221 | +0.0102 |
| mmr λ=0.25 @60 | +0.0003 [+0.0001, +0.0005] | +0.0001 | +0.0001 | +0.0017 | +0.0012 | −0.0002 |
| mmr λ=0.5 @60 | +0.0007 [+0.0004, +0.0010] | +0.0002 | +0.0014 | +0.0026 | +0.0020 | −0.0000 |
| **mmr λ=1 @60** | **+0.0009 [+0.0005, +0.0014]** | +0.0002 | +0.0020 [+0.0003, +0.0038] | +0.0037 | +0.0032 | −0.0007 |
| mmr λ=1.5 @60 | +0.0010 [+0.0003, +0.0016] | −0.0007 | +0.0020 | +0.0045 | +0.0057 | −0.0015 |
| mmr λ=2 @60 | +0.0010 [+0.0002, +0.0017] | −0.0005 | +0.0013 | +0.0053 | +0.0071 | −0.0021 |
| mmr λ=3 @60 | +0.0005 [−0.0003, +0.0014] | −0.0005 | −0.0002 | +0.0049 | +0.0080 | −0.0040 |
| mmr λ=5 @60 | −0.0017 [−0.0030, −0.0005] | −0.0016 | −0.0056 | +0.0004 | +0.0067 | −0.0087 |

Los `_of` (familia del rango 1 al final de cada ronda) y el pool 200 son siempre peores que su versión base/@60
(detalle en el JSON); MMR @200 da lo mismo que @60.

## Lectura

La hipótesis "los rangos 2..25 valen más con hipótesis diversas que con los siguientes isómeros" **no se sostiene en el
arnés**: los rangos 2-5 aportan 0.07-0.09 del MRR en c2 (y el control invertido pierde −0.033 v3.2), así que el orden del
ranker por debajo del rango 1 sí lleva información, y toda política que fuerza familias (fórmula, generado/pool,
COCONUT, combinada, slots reservados) pierde en v3.2 con IC < 0. Lo único que gana es MMR suave sobre Tanimoto Morgan:
λ=1 (pool 60) da **+0.0009 [+0.0005, +0.0014]** en v3.2 sin dañar c1 (+0.0002) ni c2 popular (+0.0020), con la ganancia
en c2'/c2'' y una pequeña pérdida en c3 (−0.0007); con λ ≥ 1.5 ya cae c1 y con λ ≥ 3 el IC cruza 0. Es real pero
pequeño (≈1/4 del ruido del LB público por molécula) y elegido entre ~30 políticas, así que conviene tratarlo como
retoque barato de post-proceso, no como apuesta. Señal secundaria: diversificar por generado/pool o COCONUT sube c3
(+0.005 a +0.011) pero cuesta 3-4 veces más en c2; solo serviría si se aplica condicionado a "sin evidencia de
biblioteca" con un detector fiable. El techo realista está en el oráculo: llevar la verdad a r2 cuando ya está en el
top 25 vale +0.028 v3.2, lejos de lo que logra cualquier reordenamiento sin señal nueva.
