# FIORA OS como feature de la etapa de cabeza, fuera de fold (corte B, vía propia, 2026-12-02)

Pregunta: FIORA OS v1.0.0 pasó el corte A (`fiora_pairs_2026-12-02.md`). ¿Sus puntuaciones, como features de la
cabeza (`ice_only`, K = 10, regla `reorder`, 2 %) sobre ens4 + ICEBERG, mejoran a la cabeza de producción en el
arnés? Es la misma receta que el juez J512 en la cabeza (`judge_in_head_2026-12-01.md`). Solo medición: no se
integra nada, no hay kernel ni assets.

## Diseño (fijado antes de medir)

- **Filas:** las de cabeza del orden fuera de fold de ens4 (`runs/2251392/head`: 8,450 moléculas, 84,451 filas,
  K = 10). Son las mismas que usaron la cabeza sobre ens4 y el experimento J512. Lista base: ens4 + fusión ICEBERG.
- **FIORA** (`scripts/fiora_head.py score`): la puntuación es exactamente la de `fiora_pairs.py`. Se calcula la
  similitud de entropía del espectro FIORA, sumado sobre las energías, contra cada espectro de consulta con aducto
  [M+H]+/[M-H]-/[M]+/[M]- y energía de colisión, y se promedia sobre los espectros de la molécula. Se puntúan las
  10 filas de cabeza de cada molécula. Donde FIORA no cubre, el valor es NaN.
- **Features nuevas:** FIORA entra en la ranura del juez (`--judge-col fio_ent`). El conjunto `ice_fio` es
  `ice_only` más cuatro columnas:
  - `judge` (score FIORA);
  - `d_judge` (candidato − líder; para el líder, líder − puesto 2);
  - `judge_hrank` (rango FIORA dentro de la cabeza);
  - `judge_cov` (indicador de cobertura).
  Ningún otro conjunto ve esas columnas (test).
- **Comparación:** pareada por molécula, en el mismo run, contra `ice_only` a `reorder` 2 %. El umbral de cada
  modelo es el cuantil 0.98 de su confianza fuera de fold en s0–2. Bootstrap por identidad de la verdad, pesos v3.2.
- **Regla:** solo si en s0–2 el Δ v3.2 es ≥ +0.002, con límite inferior del IC > 0, y ni c1 (v2h, v3.1) ni v2h:c2
  popular empeoran con IC < 0, se lee **una vez** s3–4. Si no, s3–4 no se mira.
- **Ciego:** `head_stage_oof.py --report-seeds 0 1 2` hace el bootstrap y la impresión solo sobre s0–2. El rr de s3–4
  queda sellado en `runs/2252315/head_rr.parquet` y nadie lo leyó.

## Desviación del encargo

- **FIORA se calculó en todas las semillas (0–4), no solo en 0–2.**
  - La cabeza fuera de fold se entrena por folds sobre todas las semillas, igual que la de producción y la de J512.
  - Con FIORA solo en s0–2, las moléculas de s3–4 entrarían al entrenamiento sin la feature (NaN artificial), y eso
    cambiaría el experimento.
  - Calcularlo no es mirar: ningún número de s3–4 se imprimió ni se escribió en los JSON.

## Jobs

| job | qué |
|---|---|
| 2252309 | tests en **rojo**: `tests/test_fiora_head.py` no colecta (falta `fiora_head`). La colección interrumpió la suite, así que los 2 tests nuevos de `test_head_stage_oof.py` no se vieron fallar por separado |
| 2252310 | tests en verde (53: fiora_head, head_stage_oof, head_stage, fiora_pairs); commit 5d88d27 |
| 2252312 | humo `score` con 40 moléculas: 0 errores |
| 2252313 | `score` completo: 8,450 moléculas, 142 s de pared con 64 CPU → `runs/2252313/fiora_head/` |
| 2252315 | medición ciega s0–2: `fiora_head_oof_2252315.json`, `fiora_head_pair_s02_2252315.json`, `fiora_head_strata_s02_2252315.json` (en `reports/lessons/`) |

## Cobertura de FIORA en la cabeza

- **Moléculas:** 5,825 de 8,450 tienen algún espectro modelable por FIORA y 5,808 tienen al menos una fila puntuada
  (68.7 % de las filas, 0 errores).
- **Modo de esas moléculas:** positivo 3,194, ambos 1,838, negativo 793.
- **En s0–2:** el 69 % de las moléculas tiene FIORA y el 62 % tiene ICEBERG. Solo el 8.7 % tiene FIORA sin ICEBERG.

## Resultados (s0–2; `ice_fio` − `ice_only`, `reorder` 2 %)

- `ice_only` reproduce exactamente la cabeza sobre ens4 de 2251392 y 2251641: umbral 1.295, +0.0022 [+0.0008,
  +0.0036] frente a la lista fusionada en s0–2.
- Umbral de `ice_fio`: 1.403; frente a la lista fusionada da +0.0025 [+0.0010, +0.0040].

| clase | Δ s0–2 |
|---|---|
| **v3.2** | **+0.0003 [−0.0008, +0.0013]** |
| v2h:c1 | +0.0006 [−0.0002, +0.0015] |
| v31:c1 | +0.0001 [−0.0005, +0.0007] |
| **v2h:c2 popular** | −0.0004 [−0.0047, +0.0038] |
| v2h:c2b | +0.0064 [+0.0014, +0.0120] |
| v31:c2′ (c2p) | −0.0004 [−0.0045, +0.0030] |
| v31:c2″ (c2q) | +0.0090 [+0.0023, +0.0164] |
| v2h:c3 | +0.0006 [−0.0022, +0.0034] |
| v31:c3 | −0.0015 [−0.0052, +0.0014] |

La regla de `lead` da +0.0000 [−0.0007, +0.0007]. 241 de 5,070 moléculas cambian de rr.

### Por estrato (v3.2: aporte del estrato, sin renormalizar; s0–2)

| estrato | n | % mol. | Δ v3.2 |
|---|---|---|---|
| ICEBERG en la cabeza: sí | 3,126 | 62 % | −0.0015 [−0.0042, +0.0007] |
| ICEBERG en la cabeza: no | 1,944 | 38 % | **+0.0015 [+0.0004, +0.0029]** |
| FIORA puntúa alguna fila: sí | 3,496 | 69 % | +0.0000 [−0.0021, +0.0019] |
| FIORA: no | 1,574 | 31 % | +0.0001 [−0.0008, +0.0010] |
| sin ICEBERG y con FIORA | 439 | 8.7 % | **+0.0053 [+0.0024, +0.0087]** |
| modo positivo | 2,690 | 53 % | +0.0006 [−0.0010, +0.0022] |
| modo negativo | 432 | 8.5 % | +0.0020 [−0.0009, +0.0052] |
| ambos modos | 1,948 | 38 % | −0.0006 [−0.0021, +0.0008] |
| verdad con espectros `pluskal_ms2` | 2,136 | 42 % | −0.0016 [−0.0044, +0.0007] |
| verdad sin `pluskal_ms2` | 2,934 | 58 % | +0.0008 [−0.0004, +0.0020] |
| FIORA sí y verdad en `pluskal_ms2` | 1,901 | 37 % | −0.0016 [−0.0049, +0.0012] |
| FIORA sí y verdad fuera de `pluskal_ms2` | 1,595 | 31 % | +0.0017 [−0.0009, +0.0046] |

- `pluskal_ms2`: la identidad de la verdad tiene espectros de esa librería en `data/artifacts/library`, con la misma
  definición que `fiora_pairs.py source`.
- Comprobación: el 100 % de las verdades está en la librería por identidad. En c1 el 90 % tiene `pluskal_ms2`; en
  c2b, el 0 %.

## Veredicto según la regla: **NO PASA** (+0.0003 < +0.002 y el IC toca 0). s3–4 no se miró.

## Lectura

- **No hay ganancia neta.** c1 y c2 popular no se dañan, pero no hay nada que proteger.
- **El patrón es el mismo que con J512.**
  - FIORA suma donde ICEBERG no está (+0.0015 [+0.0004, +0.0029]). En el 8.7 % de moléculas con FIORA y sin ICEBERG
    da +0.0053 [+0.0024, +0.0087].
  - Donde ICEBERG está, le quita (−0.0015).
  - Por clase, suma en c2b/c2″ y resta en c3 de v3.1.
  - Con los pesos v3.2, el neto es ≈ 0.
- **Fuga (`pluskal_ms2`):** la ganancia **no** vive en las verdades que FIORA pudo ver al entrenar.
  - Con la verdad en `pluskal_ms2` el Δ es negativo (−0.0016).
  - Fuera de `pluskal_ms2` es +0.0008, o +0.0017 si FIORA puntúa (los dos IC cruzan 0).
  - La fuga no explica ni el corte A ni este resultado. Lo que falla es que FIORA, como feature, no complementa a
    ICEBERG en la cabeza.
- **El estrato «sin ICEBERG y con FIORA» es post hoc**, no una variante.
  - Una cabeza que use FIORA solo ahí sería un diseño nuevo, elegido mirando s0–2. No se abre aquí, como se acordó.
  - El +0.0053 ya es el aporte de ese estrato al v3.2 (sin renormalizar), así que es su techo en el arnés. Es post hoc
    y no está confirmado.
  - En el visible, el modo negativo sin ICEBERG es solo el 6.75 % de las moléculas
    (`negative_mode_judge_sizing_2026-12-01.md`).

## Coste de CPU en el kernel (paso 5)

- **Medido en el arnés:** 1.48 s de CPU por molécula cubierta (mediana 1.35; p95 2.98); 0.148 s por estructura;
  2.9 condiciones por molécula. Nodo amdcpu, 1 hilo por proceso.
- **Test visible** (`data/test.parquet`):
  - 400 moléculas, el 97.8 % modelables por FIORA, frente al 69 % del arnés.
  - Coste: 391 × 1.48 = 579 s de CPU → **~145 s de pared en 4 CPU**. Cabe en los ~700 s.
- **Test completo:** con las ~3,600 moléculas que asumió `fiora_pairs` y la misma cobertura del 97.8 %, serían
  ~5,200 s de CPU → **~1,300 s en 4 CPU: no cabe** en ~700 s.
  - Habría que recortar a menos de ~1,900 moléculas o a ~5 candidatos.
  - No se midió en la CPU de Kaggle, que puede ser más lenta.
- La estimación supone la misma cobertura que el visible; cuántas moléculas tiene el test oculto no se verificó aquí.

## Decisión

**Cerrada, no candidata.** Nada se integra.

- El código queda detrás de `--judge ... --judge-col fio_ent --sets ice_fio` (`scripts/head_stage_oof.py`) y de
  `scripts/fiora_head.py`.
- `--report-seeds` sirve para futuras mediciones ciegas.
- Puntuaciones FIORA de las filas de cabeza: `runs/2252313/fiora_head/`.
