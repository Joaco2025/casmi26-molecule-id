# Arnés v3: ¿predice el LB?

Fecha: 2026-11-22.

- **Código:** `casmi/validation.py` (`build_holdout_v3`, `stratified_sample`, `CLASS_KEYS_V3`, `LB_WEIGHTS_V3`; `evaluate` añade `mrr_c2p` y `mrr_lb_est_v3` solo si hay clase 2′), `casmi/data.py` (`offset_libs`), `scripts/make_holdouts_v3.py`, `scripts/run_validation.py` (bootstrap por clase con c2p).
- **Jobs:**
  - bins: 2247385;
  - construcción: 2247387;
  - validación: regla 2247398, M1 2247399, M2 2247400;
  - tests: rojo 2247357, verde 2247374, suite completa 2247401 (318 tests verdes).
- **Holdouts:** `data/artifacts/holdout_v3_s0..4`, ya en forma honesta. Los v2/v2h no cambian.

## Qué es v3

| clase | definición | n por holdout |
|---|---|---|
| c1 | igual que v2: espectros `enveda-np-examples` (timsTOF); la estructura sigue en la librería por sus otras librerías | 245 |
| c2′ (cls 5) | producto natural (COCONUT ∩ train) con todos sus espectros ocultos y vecinos ≥ 0.85 ocultos; muestreo estratificado (percentil de pop en su ventana de 10 ppm × Tanimoto al vecino de librería) para imitar a **COCONUT sin espectros públicos** | 200 |
| c3 | igual que v2: sale del pool, vecinos ≥ 0.7 (y ≥ 0.85) ocultos | 200 |

- **Ajuste a la distribución objetivo** (5000 estructuras COCONUT ∩ ¬train): la mediana del percentil de pop de las verdades c2′ es 0.86–0.89 (objetivo 0.877; en v2, c2 daba 0.995). La mediana del Tanimoto es 0.53–0.55 (objetivo ~0.51).
- **Independencia de los rankers:** c2′ y c3 no reutilizan ninguna verdad de `holdout_v2_s*`, así que los LTR (entrenados con v2) quedan fuera de muestra en c2′/c3.
- **Encoder:** no se pudo exigir que c2′ quede fuera del entrenamiento del encoder. Los bins de Tanimoto bajo de `encoder_excl` tienen 0–14 candidatos (tabla en el log de 2247385). Por eso los features `enc_*` de M2 son **in-sample en c2′**: la diferencia M2 − M1 es una cota superior.
- **Espectros por molécula:** se muestrea 1 + Poisson(2.75) con tope 16. La media efectiva es 2.86 (máximo 10), porque las estructuras NP tienen pocos espectros elegibles. El oculto tiene ~3.75.
- **Corrección del electrón:** las consultas `enveda-np-examples` en modo + se corrigen en −0.549 mDa, como en el oculto. La librería no cambia.

## Resultados (media ± sd sobre 5 holdouts)

| configuración | pool | c1 | c2′ | R@25 c2′ | c3 | `mrr_lb_est_v3` | `mrr_lb_est` (v2) en v2 | LB público |
|---|---|---|---|---|---|---|---|---|
| fase1 `coconut=1,analog=0` | reducido | 0.928 | 0.131 ± 0.014 | 0.55 | 0 | **0.165** | 0.152 | **0.166** |
| fase1.5 `coconut=0,analog=10` | reducido | 0.922 | 0.307 ± 0.015 | 0.67 | 0 | **0.212** | 0.356 | **0.227** |
| regla `analog=100` | completo | 0.922 | 0.240 ± 0.015 | 0.45 | 0 | **0.194** | 0.365 | **0.250** |
| regla `analog=0` | completo | 0.912 | 0.073 ± 0.012 | 0.16 | 0 | 0.147 | 0.145 | — |
| M1 (LTR sin encoder) | completo | 0.949* | 0.351 ± 0.015 | 0.62 | 0 | 0.228* (0.224 con el c1 de la regla) | 0.402 | — |
| M2 (LTR + encoder) | completo | 0.950* | 0.364 ± 0.018 | 0.62 | 0 | 0.231* (0.227 con el c1 de la regla) | 0.411 | — |

\* El c1 de los LTR es in-sample: las 245 moléculas c1 son las mismas con las que se entrenaron.

Bootstrap por clúster: regla `analog=0` vs `analog=100` en c2′ da −0.168 [−0.192, −0.144]. Fase1.5 vs fase1 da +0.176 [+0.152, +0.202].

## ¿v3 predice el LB?

- **Nivel absoluto:**
  - v3 acierta fase1 (0.165 vs 0.166) y se queda corto en fase1.5 (−0.015) y en el pool completo (−0.056).
  - v2 sobreestimaba por +0.13 en fase1.5 y por +0.115 en el pool completo.
  - El error absoluto medio en los 3 puntos baja de ~0.08 (v2) a **0.024 (v3)**.
- **Cambios de ranker con el pool fijo** (el tipo de decisión que tomamos ahora):
  - fase1 → fase1.5 (análogos y coconut 1→0, pool reducido): v3 predice **+0.047**, el LB dio **+0.061**.
  - v2 predecía +0.204 (llegaba ~30 % al LB); con v3 llega ~**0.77–1.3×**. **v3 sigue bien la magnitud de los cambios de ranker.**
- **Cambio de pool** (reducido → completo con PubChem):
  - v3 predice **−0.018** y el LB dio **+0.023**: **v3 ordena mal este cambio.**
  - Causa: las verdades c2′ siempre están en COCONUT ∩ train, así que siguen en el pool reducido, y PubChem solo les añade competidores.
  - En el oculto, parte de las moléculas solo está en PubChem: con el pool reducido eran inalcanzables y el pool completo las vuelve alcanzables. v3 no tiene ese estrato.
- **Veredicto:**
  - v3 es útil para decidir rankers sobre el pool completo, que son los cambios de esta fase: magnitud y dirección correctas.
  - No sirve para decidir cambios de pool o de candidatos.
  - Sobre el pool completo infraestima el nivel en ~0.05. **Para proyectar, usar LB ≈ 0.250 + Δ`mrr_lb_est_v3`** frente a la regla.

## Lectura para los modelos de la Fase 2

- **c2′:** regla 0.240 → M1 0.351 (+0.111) → M2 0.364 (+0.124). En `mrr_lb_est_v3` con el c1 de la regla, son +0.030 (M1) y +0.033 (M2).
- **Proyección al LB:** ≈ **0.28** para el zip de la Fase 2. La proyección v2 del ledger era 0.263, y la mezcla del diagnóstico daba 0.280.
- **M2 − M1 = +0.012 en c2′** es una cota superior, porque el encoder vio las estructuras c2′.
- **El LTR gana sobre todo en recall:** R@25 en c2′ pasa de 0.45 a 0.62 gracias a la ventana K=500.

## Recomendaciones

1. **Decidir rankers con `mrr_lb_est_v3`** sobre `holdout_v3_s*`, con el bootstrap por clúster de c2p. Para proyectar, sumar Δ al 0.250 actual en vez de leer el nivel absoluto.
2. **v3.1: añadir un estrato "solo PubChem"** (verdades de train fuera de COCONUT, reponderadas al estrato PubChem-only sin espectros, con percentil de pop q50 0.37), que cuente como inalcanzable en los pools sin PubChem. Así se podrán evaluar cambios de pool o de candidatos (p. ej. generación de la clase 3).
3. **Encoder sin fuga en c2′:** reentrenar el encoder excluyendo también las identidades c2′/c3 de v3 (`scripts/encoder_exclusions.py --holdouts holdout_v3_s*`) antes de comparar M2 con M1 en v3.
4. **c1 de los LTR:** reportarlo con el valor de la regla o con un c1 fuera de muestra (las mismas 245 moléculas se usan en todas las semillas).

## v3.1: estrato "solo PubChem" (2026-11-22)

**Qué cambia respecto a v3:**

- Nuevos `data/artifacts/holdout_v31_s0..4` (job 2247485). v3 queda intacto: las clases c1, c3 y c2′ son idénticas a v3 porque el estrato nuevo usa su propio generador aleatorio.
- Clase nueva **c2′′ (cls 6)**: 200 por holdout. Son estructuras de train que están en PubChem pero **no en COCONUT**, con todos sus espectros y sus vecinos ≥ 0.85 ocultos.
  - Muestreo estratificado (percentil de pop × Tanimoto) hacia el estrato "PubChem-only sin espectros" (bins en el job 2247475).
  - Medianas logradas: percentil de pop 0.47 (objetivo 0.37; el bin [0, 0.5) es grueso) y Tanimoto 0.48 (objetivo ~0.43).
- **Pool reducido** (COCONUT ∪ train): `run_validation --reduced-pool` saca del pool las verdades c2′′ (`reduced_pool_variant`), porque en la realidad no están en COCONUT ∪ train. Así, con el pool reducido c2′′ = 0 por construcción.
- **Limitación:** las verdades c2′′ salen de train, que en esa zona es sobre todo química drug-like (`enveda-180`). El oculto son productos naturales, así que c2′′ aproxima el efecto de cobertura del pool, no la química.

**Resultados de la regla** (jobs 2247486 y 2247487; medias sobre 5 holdouts):

| configuración | pool | c1 | c2′ | c2′′ (R@25) | LB |
|---|---|---|---|---|---|
| fase1 `coconut=1,analog=0` | reducido | 0.928 | 0.131 | 0 (0) | 0.166 |
| fase1.5 `coconut=0,analog=10` | reducido | 0.922 | 0.307 | 0 (0) | 0.227 |
| regla `analog=100` | completo | 0.922 | 0.240 | **0.243 ± 0.023** (0.44) | 0.250 |

**Ajuste de `mrr_lb_est_v31`** (c3 = 0 en todas las configuraciones):

- 3 puntos y 3 pesos libres, así que el sistema queda exactamente determinado. Solución, redondeada: **0.13·c1 + 0.35·c2′ + 0.19·c2′′ + 0.33·c3**.
- Predicciones con los pesos redondeados: **0.167 / 0.227 / 0.250**. MAE 0.0004 y orden correcto (fase1 < fase1.5 < completo).
- El MAE ≈ 0 es por construcción: no hay grados de libertad para validarlo.
- **Control con un grado de libertad:** fijando c1 = 0.14 (la mezcla del diagnóstico) y ajustando c2′/c2′′ por mínimos cuadrados (0.30 / 0.20), las predicciones son 0.169 / 0.221 / 0.250. MAE **0.003**, también con el orden correcto.

**Dirección del cambio de pool reducido → completo: sí.**

- v3 predecía −0.018 (orden incorrecto). En v3.1, c2′′ pasa de 0 a 0.243 al añadir PubChem, y el pool completo queda por encima de fase1.5, como en el LB (+0.023).
- **No depende del ajuste:** con los pesos a priori del diagnóstico (0.14 / 0.27 / c2′′ 0.15), las predicciones son 0.212 (fase1.5) < 0.230 (completo).

**Uso:**

- **Para decidir rankers sobre el pool completo:** `mrr_lb_est_v31` en `holdout_v31_s*`, con bootstrap por clúster de c2p y c2q. Sigue valiendo proyectar como 0.250 + Δ frente a la regla.
- **Para decidir cambios de pool o de candidatos** (p. ej. generación para la clase 3), v3.1 sí sirve, pero con dos cautelas:
  - el peso de c3 (0.33) **no está identificado**, porque c3 = 0 en las tres submissions;
  - los pesos se recalibrarán cuando llegue un LB con c3 > 0.

**Exclusiones para el encoder / generador:** `data/artifacts/encoder_excl_v31.json` (job 2247499) cubre las verdades de v2, v3 y v3.1 (todas las clases) más los vecinos ≥ 0.85 de las verdades que no son c1: 17,178 identidades (5,911 verdades y 11,267 vecinos). Con esa exclusión, los modelos quedan fuera de muestra en v3.1.
