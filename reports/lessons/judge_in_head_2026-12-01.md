# El juez de isómeros J512 como feature de la etapa de cabeza (vía propia, 2026-12-01)

Pregunta: ¿añadir la puntuación del juez neuronal propio (J512) a las features de la etapa de cabeza sobre ens4
mejora a la cabeza actual (`ice_only`, K = 10, `reorder`, 2 %)? Hipótesis a refutar: gana sobre todo en las
moléculas sin ICEBERG (modo negativo y aductos que ICEBERG no cubre), porque el juez cubre todos los modos.
Solo medición: no se construyó modelo, kernel ni assets.

## Diseño (fijado antes de mirar s3–4)

- Filas: las de cabeza del orden fuera de fold de ens4 (`runs/2251392/head`, 8,450 moléculas, 84,451 filas, K = 10),
  las mismas que midió la cabeza sobre ens4 (`head_ens4_oof_2251392.json`). Lista base: ens4 + fusión ICEBERG.
- Juez: J512 (`runs/2248089/judge/best`) sobre exactamente esas filas (`scripts/judge_score.py --rows`), media
  sobre los espectros utilizables de la molécula.
- Features nuevas (solo si la cabeza trae columna `judge`; `casmi/head_stage.py` las construye como las de ICEBERG):
  `judge` (cruda), `judge_cov`, `judge_ncov`, `judge_z` (z dentro de la cabeza), `judge_hrank` (rango dentro de la
  cabeza), `d_judge` y `d_judge_z` (candidato − líder; para el líder, líder − puesto 2).
- Dos variantes: `ice_judge` (ice_only + las 7) e `ice_judge_rank` (ice_only + las 5 sin escala: cov, ncov, z,
  hrank, d_judge_z). El resto de conjuntos nunca ve una columna del juez (test).
- K = 10, regla `reorder`, tasa 2 % (umbral = cuantil 0.98 de la confianza fuera de fold en s0–2 de cada modelo).
- **Selección en s0–2:** la variante con mayor Δ v3.2 frente a `ice_only` a `reorder` 2 %. Solo esa se lee en s3–4.
- **Regla de candidato:** s3–4 v3.2 IC95 > 0 y sin dañar c1 (v2h, v3.1) ni c2 popular.
- Estratos: moléculas con al menos una fila de cabeza con ICEBERG frente a sin ninguna (`--strata-ice`).
- Job de medición: `jobs/casmi_head_judge.slurm` (oof + `scripts/head_rr_pair.py` en s0–2, s3–4 y todas).

## Procedencia del juez: fuera de muestra

- J512 = `runs/2248089/judge/best` (job 2248089, d512L6, 8 épocas, mejor época 6, val_mrr 0.873), iniciado con
  `data/artifacts/encoder_augreg_v31_s1` (idéntico byte a byte a `runs/2247927/encoder/best`; su log dice
  `excl=data/artifacts/encoder_excl_v31.json`). Listas de entrenamiento: `runs/2248061/judge_data` (job 2248061,
  `excl=data/artifacts/encoder_excl_v31.json`, 17,178 identidades excluidas: verdades de holdout_v2/v3/v31 s0–4 y sus
  vecinos con Tanimoto ≥ 0.85; las de v2h son las mismas consultas que v2).
- Comprobado directamente (`scripts/judge_excl_check.py`, job 2251617, `judge_excl_check.json`): de las verdades
  de las 8 clases del arnés (v2h y v3.1, s0–4), **0 %** está en las listas de entrenamiento o de validación del
  juez y **100 %** está en la exclusión. No hubo que reentrenar.
- Matiz: los señuelos salen del pool por fórmula y pueden incluir una verdad del arnés como negativo; eso empuja
  en contra de la verdad, no a favor.

## Jobs

| job | qué |
|---|---|
| 2251615 | tests en rojo (4 fallos esperados: sin `merge_judge`, `ice_mask`, columnas del juez, y `ice_only` veía `d_judge`) |
| 2251637 | tests en verde (58), commit 93fac06 |
| 2251617 | procedencia: verdades del arnés frente a las listas del juez y la exclusión |
| 2251635 / 2251636 | J512 sobre las filas de cabeza de v3.1 (42,203) y v2h (42,248): 100 % finitas, 84 s / 78 s en 64 CPU |
| 2251641 | medición: `head_judge_oof_2251641.json`, `runs/2251641/head_rr.parquet`, `head_pair_judge_{full,rank}_{s02,s34,all}_2251641.json` |

## Resultados

Mismo run, mismas moléculas y misma lista base; `ice_only` reproduce exactamente la cabeza sobre ens4 de 2251392
(umbral 1.295; +0.0035 [+0.0020, +0.0052] en s3–4 frente a la lista fusionada). Umbrales al 2 %: `ice_judge`
1.947, `ice_judge_rank` 1.788.

**Selección en s0–2** (Δ v3.2 contra `ice_only`, `reorder` 2 %): `ice_judge` +0.0017 [+0.0003, +0.0032],
`ice_judge_rank` +0.0016 [+0.0002, +0.0029] → **elegida `ice_judge`**.

**Confirmación, `ice_judge` − `ice_only`** (`scripts/head_rr_pair.py`, bootstrap por identidad de la verdad):

| clase | s0–2 | **s3–4** | todas |
|---|---|---|---|
| **v3.2** | +0.0017 [+0.0002, +0.0031] | **−0.0002 [−0.0017, +0.0012]** | +0.0009 [−0.0001, +0.0020] |
| v2h:c1 | −0.0004 [−0.0020, +0.0009] | −0.0003 [−0.0012, +0.0002] | −0.0004 [−0.0014, +0.0005] |
| v31:c1 | −0.0003 [−0.0017, +0.0010] | −0.0004 [−0.0014, +0.0006] | −0.0003 [−0.0015, +0.0006] |
| v2h:c2 popular | +0.0012 [−0.0038, +0.0065] | −0.0017 [−0.0081, +0.0043] | +0.0001 [−0.0039, +0.0040] |
| v2h:c2b | +0.0053 [−0.0004, +0.0109] | +0.0093 [+0.0011, +0.0188] | +0.0069 [+0.0021, +0.0120] |
| v31:c2′ | +0.0081 [+0.0006, +0.0161] | +0.0037 [−0.0018, +0.0091] | +0.0063 [+0.0013, +0.0118] |
| v31:c2″ | +0.0122 [+0.0047, +0.0198] | +0.0023 [−0.0055, +0.0111] | +0.0082 [+0.0024, +0.0141] |
| v2h:c3 | +0.0010 [−0.0012, +0.0033] | +0.0040 [+0.0004, +0.0082] | +0.0022 [+0.0002, +0.0044] |
| v31:c3 | −0.0019 [−0.0048, +0.0008] | −0.0043 [−0.0086, −0.0004] | −0.0028 [−0.0055, −0.0006] |

`ice_judge_rank` (no elegida) da lo mismo: s3–4 −0.0000 [−0.0015, +0.0014], todas +0.0009 [−0.0000, +0.0019].

**Por estrato ICEBERG** (moléculas con alguna fila de cabeza con ICEBERG: 61.7 %; v2h:c2 40 %, c2′ 25 %, c3 34–36 %,
c1 83–84 %, c2b/c2″ 87–94 %), `ice_judge` − `ice_only`, v3.2:

| | s0–2 | s3–4 | todas |
|---|---|---|---|
| con ICEBERG | −0.0009 [−0.0034, +0.0012] | −0.0023 [−0.0052, +0.0002] | −0.0015 [−0.0032, +0.0003] |
| sin ICEBERG | +0.0029 [+0.0013, +0.0049] | +0.0009 [−0.0009, +0.0026] | +0.0021 [+0.0008, +0.0034] |

Cambios de líder a `reorder` 2 % (frente a la lista fusionada; rw = líder correcto perdido, wr = verdad subida):

| | s3–4 total | rw | wr | s3–4 sin ICEBERG | wr sin ICEBERG (todas) |
|---|---|---|---|---|---|
| `ice_only` | 76 | 6 | 25 | 4 | 0 de 8 |
| `ice_judge` | 65 | 2 | 21 | 15 | 6 de 36 |

## Lectura

- **No es candidato.** En la confirmación (s3–4) el juez no añade nada: −0.0002 [−0.0017, +0.0012]. La ganancia de
  s0–2 (+0.0017) no se repite; con todas las semillas +0.0009 con IC que toca 0, bajo el umbral de ruido de
  reentreno (~0.003 en v3.2). c1 y c2 popular no se dañan, pero tampoco hay nada que proteger.
- **La hipótesis queda a medias:** la dirección es la esperada (sin ICEBERG +0.0021 [+0.0008, +0.0034] con todas
  las semillas; con ICEBERG −0.0015), pero en s3–4 sin ICEBERG es +0.0009 con IC que cruza 0. Donde ayuda no es
  cambiando el líder (en s3–4 sus 15 cambios sin ICEBERG son todos de un error a otro error) sino reordenando los
  puestos 2–10. Donde hay ICEBERG, el juez le quita decisiones buenas a ICEBERG (wr 25 → 21 en s3–4) y daña c3 de
  v3.1 (−0.0028 [−0.0055, −0.0006] con todas).
- Lo mismo que el 11-23: el juez suma en c2′/c2″/c2b (+0.006 a +0.008 con todas) y quita en c3 v3.1; con los pesos
  v3.2 el neto es ≈ +0.001. La etapa de cabeza conservadora no cambia esa aritmética.
- Un «juez solo en moléculas sin ICEBERG» sería una ampliación del diseño hecha mirando s3–4: no se midió ni se
  abre aquí. Aun si diera +0.002, queda bajo el ruido y el visible tiene solo un 6.75 % de moléculas de ese tipo con
  modo negativo (`negative_mode_judge_sizing_2026-12-01.md`).

## Decisión

Cerrada, no candidato. Nada construido para el kernel. El código queda inactivo detrás de `--judge` en
`scripts/head_stage_oof.py` (columnas del juez en `casmi/head_stage.py` solo si la cabeza trae `judge`, que la
inferencia nunca da); los conjuntos existentes no cambian (test).

Coste, por si se retomara: J512 en CPU puntuó 10 candidatos × 4,225 moléculas en ~80 s con 64 núcleos
(≈ 1.2 s·núcleo por molécula, incluida la anotación de fragmentos). Para ~3,600 moléculas: ≈ 4,300 s·núcleo,
unos 18 min con los 4 CPU de Kaggle, menos en GPU; pesos de J512: 82 MB.
