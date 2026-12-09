# Tier virtual, fase 3: reentrenamiento con filas del tier y puertas (2026-11-29)

**Veredicto.** Sí hay una configuración que cumple la regla de envío del arnés: algún c3 con IC > 0, y ni c1 ni v2h c2 con IC < 0. Es una **puerta simple**: el tier se aplica solo si:

- no hay ningún miembro de COCONUT en el top 5 de la lista;
- el líder gana a la siguiente identidad por menos de 1.5 z.

Se eligió en las semillas 0–2 y se confirma en las 3–4.

- **Sin reentrenar** (ranker de producción, mezcla libre): v3.2 **+0.0012 [+0.0005, +0.0019]**, c1 0, v2h c2 0, c3 +0.011–0.014 con IC > 0.
- **Con el ranker reentrenado:** +0.0013 [+0.0006, +0.0021].

**Sin puerta, ninguna política la cumple**, ni siquiera reentrenada: v2h c2 siempre queda con IC < 0.

**Advertencia importante sobre la puerta COCONUT.** En el arnés toda verdad de c2/c3 es de COCONUT (sesgo documentado en `casmi/validation.py`). Por eso "sin COCONUT en el top 5" casi nunca se activa en c2, y el costo en c2 sale cero por construcción. En el test real, una respuesta c2 que no sea de COCONUT sí se activaría.

La única señal honesta de ese caso es c2″ (verdades que solo están en PubChem):

- sin reentrenar: −0.0004 [−0.0008, −0.0001];
- reentrenado: −0.0001 [−0.0002, +0.0000];
- con márgenes, −0.0000.

Es pequeño, pero muestra que el costo no es nulo fuera del sesgo.

Jobs:

- 2251001: ranking más reentrenamiento, con modelos de pliegue cargados de `runs/vtier_fold_models_p1` y los reentrenados guardados en `runs/vtier_fold_models_p3/retrain_cap300`.
- 2251020 y 2251033: puertas. La primera pasada (sin la opción COCONUT en la búsqueda) quedó en `_to_delete/`.
- 2250998 y 2251019: tests.
- 2250999 y 2251002: humo.

Salidas:

- `reports/lessons/virtual_tier_retrain_2251001.json` (más `.parquet` por molécula y `_gates.parquet`);
- `reports/lessons/virtual_tier_gates_2251001.json` (bins y búsqueda con todas las políticas);
- `reports/lessons/virtual_tier_gates_locked_2251001.json` (búsqueda solo con lock1 y márgenes).

## A. Reentrenamiento

**Configuración.** Es la única que se preparó (`--retrain-cap 300`):

- cada pliegue entrena con las filas del export de los otros pliegues más hasta 300 filas del tier por molécula, las mejores por gen_score;
- las filas del tier son positivas donde son la verdad (c3) y negativas en el resto;
- mismos pliegues por identidad, 500 rondas, LTR_PARAMS;
- cada pliegue tiene ~7.9 M filas, frente a 6.15 M en producción.

**El orden NO-tier cambia y empeora.** Este es el ranker reentrenado sobre las filas del export solas, frente al OOF de producción:

| | v3.2 | c1 | v2h c2 | c2p | v31 c3 | v2h c3 |
|---|---|---|---|---|---|---|
| reentrenado, sin tier | −0.0030 [−0.0060, −0.0004] | −0.0053 [−0.018, +0.007] | −0.0066 [−0.016, +0.003] | −0.0099 [−0.020, +0.000] | −0.0002 | −0.0065 [−0.012, −0.002] |

Por eso las tablas de abajo **conservan el orden base de producción**. El modelo reentrenado solo decide dónde entran las
filas del tier (la variante "orden base reentrenado" está en el JSON como `retrain_cap300_rtbase`; resta ~0.003 en v3.2 en
todas las políticas).

**Cadena de c3** (ranker reentrenado; entre paréntesis, fase 2):

- **v31:** top 1 del tier 0.064 (0.056); top 25 **0.138 (0.126)**; top 100 0.165; rango mediano 10 (16).
- **v2h:** top 25 0.124 (0.121); rango mediano 22 (21.5).

Las verdades alcanzables siguen siendo 0.229 / 0.240.

**Políticas sin puerta** (Δ frente al orden base de producción, IC95 por cluster de identidad):

| ranker | política | v3.2 | c1 | v2h c2 | c2p | v31 c3 | v2h c3 |
|---|---|---|---|---|---|---|---|
| fase 2 | libre | −0.0041 [−0.0063, −0.0021] | −0.0084 [−0.0158, −0.0035] | −0.0255 [−0.0323, −0.0195] | −0.0225 | +0.0381 [+0.0265, +0.0498] | +0.0372 |
| reentrenado | libre | +0.0018 [+0.0003, +0.0032] | −0.0013 [−0.0024, −0.0004] | −0.0096 [−0.0132, −0.0066] | −0.0101 | +0.0447 [+0.0327, +0.0562] | +0.0376 |
| fase 2 | lock1 | −0.0017 [−0.0027, −0.0007] | −0.0042 [−0.0068, −0.0019] | −0.0117 [−0.0146, −0.0086] | −0.0140 | +0.0240 [+0.0171, +0.0311] | +0.0236 |
| reentrenado | lock1 | +0.0012 [+0.0003, +0.0021] | −0.0013 [−0.0024, −0.0004] | −0.0059 [−0.0081, −0.0041] | −0.0057 | +0.0284 [+0.0217, +0.0350] | +0.0264 |
| fase 2 | lock1 + margen 1.0 | +0.0011 [+0.0004, +0.0018] | −0.0015 [−0.0031, −0.0003] | −0.0028 [−0.0042, −0.0015] | −0.0029 | +0.0193 | +0.0167 |
| reentrenado | lock1 + margen 1.0 | +0.0019 [+0.0012, +0.0025] | −0.0001 [−0.0002, −0.0000] | −0.0013 [−0.0023, −0.0005] | −0.0013 | +0.0204 [+0.0149, +0.0261] | +0.0166 |
| fase 2 | margen 1.0 / 1.0 | +0.0015 [+0.0005, +0.0026] | −0.0015 [−0.0031, −0.0003] | −0.0045 [−0.0069, −0.0026] | −0.0034 | +0.0271 | +0.0219 |
| reentrenado | margen 1.0 / 1.0 | **+0.0030 [+0.0020, +0.0041]** | −0.0001 [−0.0002, −0.0000] | −0.0014 [−0.0026, −0.0005] | −0.0013 | +0.0313 [+0.0221, +0.0405] | +0.0218 |
| reentrenado | margen 1.0 / 0.5 | +0.0032 [+0.0021, +0.0043] | −0.0002 | −0.0027 | −0.0022 | +0.0355 | — |
| reentrenado | slots k16 m3 | +0.0005 [+0.0003, +0.0006] | −0.0001 [−0.0002, +0.0000] | −0.0002 [−0.0004, −0.0001] | −0.0004 | +0.0053 | — |
| ambos | oráculo | +0.0134 [+0.0120, +0.0149] | 0 | 0 | 0 | +0.122 | +0.131 |

**Respuesta a la pregunta clave.** Haber visto filas del tier como negativos reduce mucho el daño:

- **En c1:** de −0.0015 a −0.0001.
- **En v2h c2:** con margen, de −0.0045 a −0.0014; en mezcla libre, de −0.026 a −0.010.
- **En c3:** la ganancia se mantiene o crece (libre +0.045).

Aun así, ni la mezcla libre ni la de rango 1 bloqueado dejan de dañar v2h c2: su IC sigue completo por debajo de 0. Sin puerta, ninguna política cumple la regla.

## B. Puertas (solo información disponible en inferencia: ni verdad, ni clase, ni in_train)

Bins por molécula, con el número de moléculas de c3 que ganan y de c1 / v2h c2 / c2p que bajan.
"v3.2 si solo en el bin" significa que el tier se aplica solo en ese bin. Detalle completo en `virtual_tier_gates_2251001.json`.

**Mezcla libre, ranker de fase 2:**

| bin | n | c3 ganan | c1 bajan | c2 bajan | c2p bajan | v3.2 si solo en el bin |
|---|---|---|---|---|---|---|
| lib ninguno | 1,859 | 66 | 1 | 30 | 52 | −0.0018 |
| lib < 0.6 | 2,397 | 88 | 2 | 39 | 63 | +0.0003 [−0.0010, +0.0016] |
| lib 0.6–0.8 | 1,080 | 27 | 12 | 22 | 26 | −0.0012 |
| lib ≥ 0.8 | 3,114 | 31 | **46** | 29 | 29 | −0.0015 |
| z12 < 0.5 | 3,239 | 136 | 30 | 78 | 104 | −0.0032 |
| z12 ≥ 2 | 1,894 | 10 | 5 | 3 | 1 | +0.0002 |
| COCONUT en el top 5 | 6,181 | 174 | 61 | **120** | 167 | −0.0053 |
| **sin COCONUT en el top 5** | 2,269 | 38 | **0** | **0** | 3 | **+0.0012 [+0.0005, +0.0019]** |
| linaje (lib ≥ 0.8 o espectro negativo) | 5,331 | 114 | 59 | 71 | 68 | −0.0018 |
| complemento del linaje | 3,119 | 98 | 2 | 49 | 102 | −0.0024 |

**Margen 1.0 / 1.0, ranker reentrenado.** Todos los bins quedan en positivo, pero ninguno con c2 = 0 salvo
"sin COCONUT en el top 5":

| bin | v3.2 si solo en el bin | c2 bajan |
|---|---|---|
| linaje | +0.0021 [+0.0013, +0.0031] | 8 |
| complemento | +0.0009 [+0.0004, +0.0015] | 10 |
| lib < 0.6 | +0.0021 | 7 |
| sin COCONUT en el top 5 | +0.0010 | 0 |

**Dónde se concentra el daño:**

- en c1: listas con una coincidencia de librería fuerte (lib ≥ 0.8);
- en c2 y c2p: listas con COCONUT en el top 5 y líder poco destacado (z12 < 0.5).

El estrato del linaje público no es mejor que su complemento con nuestro ranker.

**Puerta elegida en las semillas 0–2 y confirmada en las 3–4.** La rejilla busca sobre lib_max < t, z12 < t y "sin COCONUT en el top 5" sí/no. El criterio es el máximo Δ v3.2 con Δ puntual de c1 y v2h c2 ≥ 0.

| ranker | política (puerta: sin COCONUT en el top 5 y z12 < 1.5; cobertura 20 %) | semillas | v3.2 | c1 | v2h c2 | c2p | c2″ | v31 c3 | v2h c3 | regla |
|---|---|---|---|---|---|---|---|---|---|---|
| fase 2 | libre | 0–2 | +0.0012 [+0.0003, +0.0023] | 0 | 0 | −0.0000 | −0.0004 | +0.0114 [+0.0032, +0.0206] | +0.0144 | sí |
| fase 2 | libre | **3–4** | **+0.0012 [+0.0002, +0.0024]** | 0 | 0 | −0.0001 | −0.0003 | +0.0109 [+0.0019, +0.0216] | +0.0126 | **sí** |
| fase 2 | libre | todas | +0.0012 [+0.0005, +0.0019] | 0 | 0 | −0.0000 | −0.0004 [−0.0008, −0.0001] | +0.0112 | +0.0137 | sí |
| reentrenado | libre | 3–4 | +0.0014 [+0.0003, +0.0027] | 0 | 0 | −0.0000 | −0.0001 | +0.0128 | +0.0087 | sí |
| reentrenado | libre | todas | +0.0013 [+0.0006, +0.0021] | 0 | 0 | −0.0000 | −0.0001 [−0.0002, +0.0000] | +0.0121 | +0.0120 | sí |
| fase 2 | margen 1.0 / 0.5 (solo lock1/márgenes) | 3–4 | +0.0012 [+0.0003, +0.0024] | 0 | 0 | 0 | −0.0001 | +0.0110 | +0.0082 | sí |
| reentrenado | margen 1.0 / 0.5 | 3–4 | +0.0011 [+0.0003, +0.0022] | 0 | 0 | −0.0000 | −0.0000 | +0.0101 | +0.0054 | sí |

Restringida a "rango 1 bloqueado + márgenes", la búsqueda elige margen 1.0 / 0.5 con la misma puerta. Rinde
algo menos que la mezcla libre, pero tiene c2″ ≈ 0.

## Veredicto contra la regla

**Cumple:** "tier solo si no hay COCONUT en el top 5 y z12 < 1.5", con cualquiera de los dos rankers.

- **Preferida:** la de **fase 2**, ranker de producción, sin modelo nuevo, con mezcla libre o margen 1.0 / 0.5:
  - v3.2: **+0.0012 [+0.0005, +0.0019]**;
  - c3: +0.011–0.014, con IC > 0;
  - c1 y v2h c2: exactamente 0.
- **Confirmada en las semillas 3–4:** +0.0012 [+0.0002, +0.0024].
- **El reentrenamiento** solo añade +0.0001 con la puerta, y obliga a llevar un ranker nuevo que empeora el orden no-tier.

**Sin puerta:** nada cumple.

**Límite de lo que el arnés puede medir.** La puerta funciona en buena parte por el sesgo de COCONUT del arnés (sección inicial).
La ganancia esperada en el LB es pequeña:

- v3.2 +0.001 (~0.11 × 0.011 en c3);
- en el test real, c3 son NP nuevos con menos recall del tier (fase 1).

## Qué necesitaría la inferencia (no implementado; no se tocó `casmi/gen_rank.py` ni `kaggle/inference/infer.py`)

1. **Un dataset de Kaggle con el tier.** Sale de `tier.parquet` con smiles, ik14, mono_mass, formula, in_pool y una columna nueva
   `gen_parent_tani`. Esa columna es el máximo Tanimoto a sus padres y se precalcula offline desde `routes_by_mass.parquet`
   y los fingerprints de `parents.parquet`, porque en inferencia no hay padres ocultos. Pesa ~0.7 GB.
   Se genera con un paso nuevo de `scripts/virtual_tier.py` y se registra en `data/external/SOURCES.md`: lo
   genera este repo desde COCONUT/LOTUS.
2. **En `pool_gen_frame`**, una fuente nueva de filas, reusando `scripts/virtual_tier_rows.py`:
   - ventana ±10 ppm del tier con `CandidateIndex`;
   - fuera las filas `in_pool` y las identidades de la lista (skeleton + identity);
   - `score_rows`, `fill_context`, `gen_depth = 1`, kind = 2, rank = −1, `rule_rank = 1000 + gen_rank`;
   - tope de 2,000 filas por gen_score.
3. **En `score_order`:**
   - (a) orden base con el ranker sobre las filas sin tier, como hoy;
   - (b) puerta: sin COCONUT entre las 5 primeras identidades de (a) y z12 < 1.5. Si no se activa, se devuelve (a);
   - (c) si se activa, se puntúa la unión con las features relativas recalculadas, más la cascada de fragmentos sobre la
     unión (`apply_frag` ya lo hace), y se mezcla con `merge_lists` (libre, o margen 1.0 / 0.5 en z).
4. **Costo.** Por molécula, ~0.3–1 s de Morgan/identidad, más ~40 llamadas a FragScorer, más un segundo `predict`, solo en el
   ~20 % de moléculas que activan la puerta.
5. **Antes de enviar.**
   - Paridad offline↔inferencia de las filas del tier y de la puerta, como `check_gen_parity`.
   - Medir el tiempo en el kernel.
   - Registrar la submission en `reports/lb_log.md`, según el CLAUDE.md.
   - Elegir las 2 submissions finales sigue siendo decisión del usuario.
