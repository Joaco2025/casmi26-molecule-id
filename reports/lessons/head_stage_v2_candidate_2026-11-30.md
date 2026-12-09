# Etapa de cabeza v2 (ICEBERG + GLACIER): medida y **detenida** (2026-11-30)

Sigue a `head_stage_candidate_2026-11-30.md` (v1, solo ICEBERG, ya entregada a la sesión de envíos). Pregunta: ¿añadir
GLACIER a los features del modelo de cabeza mejora a la v1 con el mismo protocolo? **Respuesta: no lo bastante. No se
construyó el candidato** (ni modelo final, ni assets, ni dataset GLACIER, ni carpeta de kernel). No se tocó Kaggle ni
`reports/lb_log.md`.

## 1. Protocolo

El de la v1, sin cambios (`scripts/head_stage_oof.py oof`, job **2251215**, `reports/lessons/head_stage_v2_oof_b.json`):

- filas de cabeza `runs/2251097/head` (8,450 moléculas, K = 10), pliegues de producción;
- la etapa va **después** de la fusión ICEBERG del 0.353, regla `reorder`;
- umbral = cuantil de la confianza fuera de fold en s0–2, confirmación en s3–4;
- error de masa saneado y sin banderas curadas.

Conjuntos comparados en el mismo job, contra la misma lista del 0.353:

- `ice_only`: la v1 (98 features). Reproduce exactamente la v1 entregada: umbral 1.4591 y s3–4 +0.0037.
- `ice_gla`: la v2. Son los 98 de la v1, en el mismo orden, más 7 de GLACIER: `gla` (crudo), `gla_cov` (cobertura),
  `gla_ncov`, `gla_z` y `gla_hrank` (z y rango dentro de la cabeza), `d_gla` y `d_gla_z`. Valen NaN si no hay espectro
  [M+H]+.

Se evaluaron tasas de cambio de líder de 0.5 % a 15 %. La regla de selección de s0–2 es la de `head_rerank.choose`:
máximo v3.2 puntual sin clase guardia negativa. Elige **r0.10** tanto para la v1 como para la v2.

## 2. Resultado: v2 frente a v1, pareado, s3–4 (IC95 por bootstrap de clústeres)

| comparación | Δ v3.2 s3–4 | s0–2 |
|---|---|---|
| v2 − v1, ambas al 2 % (tasa conservadora) | **+0.0005 [−0.0010, +0.0020]** | +0.0004 |
| v2 − v1, ambas al 10 % (la tasa que elige la regla) | +0.0033 [+0.0010, +0.0056] | +0.0030 |
| **v2 al 10 % − la v1 entregada (umbral 1.4591, 2 %)** | **+0.0036 [+0.0010, +0.0062]** | +0.0059 |

Frente a la lista del 0.353, en s3–4:

| | Δ v3.2 | cambios de líder | rw (líder correcto perdido) | wr (verdad subida al 1) |
|---|---|---|---|---|
| v1 entregada (2 %) | +0.0037 [+0.0021, +0.0055] | 84 / 3,380 | 2 | 30 |
| v2 al 2 % (umbral 1.7931) | +0.0041 [+0.0025, +0.0060] | 87 | 2 | 38 |
| v2 al 10 % (umbral 0.2591) | +0.0073 [+0.0045, +0.0101] | 360 (10.7 %) | 31 | 89 |

### v2 al 10 % frente a la v1 entregada, por clase (s3–4)

| clase | Δ [IC95] | v1: cambios / rw / wr | v2 al 10 %: cambios / rw / wr |
|---|---|---|---|
| v31:c1 | +0.0042 [−0.0023, +0.0118] | 2 / 0 / 1 | 14 / 2 / 6 |
| **v2h:c1** | **−0.0020 [−0.0071, +0.0029]** | 4 / 0 / 2 | 12 / **4** / 4 |
| **v2h:c2 popular** | **+0.0012 [−0.0099, +0.0113]** | 9 / 0 / 7 | 35 / 5 / 15 |
| v2h:c2b | +0.0076 [−0.0081, +0.0225] | 15 / 1 / 9 | 55 / 12 / 22 |
| v31:c2p (c2′) | +0.0089 [−0.0005, +0.0180] | 7 / 0 / 1 | 33 / 2 / 10 |
| v31:c2q (c2″) | +0.0231 [+0.0092, +0.0384] | 24 / 1 / 9 | 86 / 5 / 27 |
| v31:c3 | +0.0038 [+0.0004, +0.0084] | 9 / 0 / 1 | 50 / 0 / 3 |
| v2h:c3 | +0.0017 [−0.0027, +0.0064] | 14 / 0 / 0 | 75 / 1 / 2 |

### Separado por «la molécula tiene espectros [M+H]+» (s3–4, v2 al 10 % − v1 entregada)

| subconjunto | Δ v3.2 | c2 popular |
|---|---|---|
| con [M+H]+ | +0.0052 [+0.0021, +0.0080] | +0.0074 [−0.0067, +0.0198] |
| sin [M+H]+ (GLACIER no puede aportar) | −0.0031 [−0.0078, +0.0003] | **−0.0222 [−0.0503, −0.0033]** |

Al 2 % y en las moléculas sin [M+H]+, v2 − v1 = −0.0006 [−0.0025, +0.0010]: ahí los dos modelos casi coinciden.

## 3. Decisión: detenida

- **Al 2 % (el punto de la v1), GLACIER no aporta:** +0.0005 con IC que cruza 0. No cumple el criterio.
- **Al 10 %, el v3.2 sí pasa** (+0.0036 [+0.0010, +0.0062] frente a la v1 entregada), pero se descarta por la regla
  del encargo («si daña c1 / c2 popular, se para»):
  - v2h:c1 baja −0.0020 en el punto: 4 líderes correctos perdidos y 4 verdades subidas, frente a 0 y 2 de la v1;
  - c2 popular, la guardia con más peso, queda en +0.0012 [−0.0099, +0.0113], es decir, nada;
  - en las moléculas sin [M+H]+ (las que GLACIER no ve), c2 popular cae **−0.022 con IC < 0**. Ese daño viene de
    subir la tasa de cambio, no de GLACIER;
  - la ganancia se concentra en c2″, c2′ y c3 (verdades COCONUT), justo la parte del arnés que menos se parece al test.
- **El 10 % es el régimen que el LB ya castigó:** con el líder libre, ICEBERG dio 0.349 frente a 0.353. La v1 al 2 %
  ya cambia el 5.3 % de los líderes en el visible; al 10 % serían bastantes más.
- Por eso no se entrenó el modelo final, no se hicieron paridad, `--local` en el visible ni verify, y no se preparó
  ningún asset. **La v1 entregada sigue siendo el candidato de la etapa de cabeza.**

## 4. Cobertura de GLACIER en las filas de cabeza (fuera de fold)

GLACIER (pesos MassSpecGym) solo puntúa [M+H]+ con energía de colisión. Lo mismo vale para ICEBERG en la práctica.

| clase | moléculas con [M+H]+ | con [M+H]+ y CE | filas de cabeza con GLACIER | dentro de [M+H]+ con CE |
|---|---|---|---|---|
| v31:c1 | 79.6 % | 79.6 % | 79.6 % | 100 % |
| v2h:c1 | 81.0 % | 81.0 % | 81.0 % | 100 % |
| v2h:c2 popular | 79.5 % | 37.6 % | 37.4 % | 99.5 % |
| v2h:c2b | 93.6 % | 93.6 % | 93.6 % | 100 % |
| v31:c2p | 80.4 % | 22.5 % | 21.9 % | 96.9 % |
| v31:c2q | 90.0 % | 86.5 % | 86.5 % | 100 % |
| v31:c3 | 77.3 % | 34.1 % | 33.5 % | 98.2 % |
| v2h:c3 | 77.6 % | 32.2 % | 31.6 % | 98.1 % |

- No hay huecos de puntuación: todas las cabezas que GLACIER puede puntuar están puntuadas.
- Lo que falta son moléculas con [M+H]+ **sin energía de colisión** en el arnés. Están sobre todo en c2 y c3 y
  tampoco tienen ICEBERG.
- En el test oculto, si todos los espectros traen CE, la cobertura sería la de «[M+H]+»: un reparto distinto del de
  entrenamiento. Es otro riesgo de la v2.

## 5. Lo que quedó en código (inactivo) y lo que costaría retomarlo

Commit `0485f2b`, con los tests en verde. No cambia nada para la v1: sin `signals: ["ice", "gla"]` en `head.json`, el
camino es el de antes.

- **`casmi/head_stage.py`:**
  - features de GLACIER dentro de la cabeza (iguales a `head_rerank`, con test);
  - `head_rows(..., gla=)`, `glacier_frame` (solo las filas de cabeza);
  - `needs_glacier` y `fallback_config`;
  - `apply_stage(..., gla_scores=)`, que se niega a correr la v2 sin scores.
- **`kaggle/inference/infer.py`:**
  - etapa GLACIER sobre las filas de cabeza, en el intérprete py3.12 de ICEBERG: `glacier_score.py prepare`, luego el
    predictor de ms-pred en un solo T4 (`CUDA_VISIBLE_DEVICES=0`) y luego `score`;
  - con fallo o timeout, cae al modelo v1 (`head/v1/`) con `WARNING head stage: GLACIER unavailable (...)`;
  - `--glacier` en local y `glacier.json` en Kaggle.
- **`scripts/head_stage_oof.py`:**
  - el conjunto `ice_gla`;
  - el corte por [M+H]+ (con y sin CE);
  - la cobertura;
  - `--pair` (pareado v2 − v1);
  - la tasa que elige la regla en s0–2;
  - `train --fallback` (`signals` en `head.json`).
- **Sin hacer** (no hacía falta tras parar):
  - el dataset GLACIER;
  - la medición de tiempo en GPU. En CPU, los jobs 2250731–34 dan ≈ 0.075 s de pared por predicción con 64 procesos de
    featurización (≈ 4.8 s de CPU por predicción). En GPU nunca se ha corrido;
  - la comprobación de que el checkpoint carga con torch 2.4.0 / dgl 2.4.0 / pytorch-lightning 2.4.0. En yuca se usó
    torch 2.2.1 / dgl 2.1.0;
  - la línea con sha256 de `GLACIER/best.ckpt` en `data/external/SOURCES.md`, que hoy solo lo cubre la aprobación
    genérica E1.

## 6. Archivos y jobs

- Medida: job 2251215, `reports/lessons/head_stage_v2_oof_b.json`; rr por molécula en
  `runs/head_stage_oof/rr_v2_ice_gla_b.parquet`.
- La primera corrida (2251202) daba los mismos números, pero `mh_share` estaba mal calculado. Está en
  `../_to_delete/head_stage_v2_20261130/`.
- Tests:
  - 2251200: rojo, como debía;
  - 2251201, 2251209 y 2251227: iteraciones intermedias;
  - 2251275: verde en los tres archivos;
  - suite completa en worktree limpio de 0485f2b: job 2251279, **742 passed, 1 xfailed** (worktree
    `clean_wt_2251279`).
- Commits: `c338139` (medida) y `0485f2b` (plumbing inactivo).
