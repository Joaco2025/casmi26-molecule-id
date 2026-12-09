# Candidato «ens4 + etapa de cabeza» (vía propia, 2026-11-30)

Junta los dos cambios medidos por separado sobre el kernel del 0.353: el ensamble de 4 encoders con el ranker
reentrenado (`ens4_encoder_candidate_2026-11-30.md`, sin score de tablero) y la etapa de cabeza
(`head_stage_candidate_2026-11-30.md`, **0.366** en el tablero, +0.013 sobre 0.353). **No se subió nada a Kaggle.**

## Qué es

- Ranker, encoders, ICEBERG y código: los del kernel `casmi26-gpu-infer-ens4` v1, que ya corrió limpio en Kaggle
  (job 2251361, 2,867 s). Mismo commit de código, `f59ef32`.
- Cabeza: `data/artifacts/head_v1_iceonly_ens4` (job 2251394). Misma receta que la del 0.366 (solo ICEBERG, K = 10,
  `reorder`, 2 % de cambios de líder), entrenada sobre el orden fuera de fold del ranker ens4 (`runs/2251392/head`).
  Umbral 1.2947 (el del 0.366 era 1.4591, sobre el orden de producción).

## Medición en el arnés

Todo fuera de fold, config P1, bolsa de 3 semillas, IC95 por bootstrap de clústeres.

**La cabeza sobre ens4** (job 2251392, `head_ens4_oof_2251392.json`), contra la lista ens4 + ICEBERG:

| | s0–2 | s3–4 | todas |
|---|---|---|---|
| v3.2 | +0.0022 | **+0.0035 [+0.0020, +0.0052]** | +0.0028 [+0.0017, +0.0039] |

Sobre producción la misma etapa daba +0.0037 en s3–4. La cobertura de ICEBERG de las filas de cabeza es 59.3 %
(producción 61.8 %), porque los scores son los calculados para el orden de producción: medición algo pesimista.

**El candidato completo contra el 0.366** (job 2251437, `scripts/head_rr_pair.py`): ens4 + ICEBERG + cabeza menos
gemelo honesto de producción + ICEBERG + cabeza (job 2251430, `head_prodhonest_oof_2251430.json`; ranker entrenado
como producción puntuando filas con el encoder fuera de muestra), mismas moléculas.

| clase | s3–4 Δ [IC95] | todas Δ [IC95] |
|---|---|---|
| **v3.2** | **+0.0064 [+0.0014, +0.0112]** | **+0.0052 [+0.0022, +0.0082]** |
| v2h:c1 | +0.0113 [+0.0018, +0.0227] | +0.0094 [−0.0003, +0.0201] |
| v31:c1 | +0.0040 [−0.0086, +0.0164] | +0.0027 [−0.0086, +0.0136] |
| v2h:c2 (popular) | +0.0175 [+0.0006, +0.0348] | +0.0085 [−0.0017, +0.0186] |
| v2h:c2b | +0.0347 [+0.0132, +0.0565] | +0.0394 [+0.0272, +0.0520] |
| v31:c2′ | −0.0059 [−0.0263, +0.0142] | −0.0026 [−0.0152, +0.0098] |
| v31:c2″ | +0.0528 [+0.0242, +0.0817] | +0.0482 [+0.0312, +0.0672] |
| v2h:c3 | −0.0013 [−0.0127, +0.0102] | −0.0029 [−0.0108, +0.0042] |
| v31:c3 | +0.0037 [−0.0089, +0.0165] | +0.0070 [−0.0004, +0.0146] |

- Regla de envío en el arnés: v3.2 con IC inferior > 0; c1 y c2 popular no empeoran.
- c2′, la clase que más se parece al test según las particiones del tablero, sigue plana, igual que con ens4 solo.
- Reportes: `head_pair_ens4head_vs_head_{s34,all}_2251437.json`.

## Aviso: en el test visible sigue por debajo

`scripts/rank1_changes.py visible` (job 2251444, `rank1_changes_ens4head_visible.json`):

| | MRR@25 visible | hit@1 |
|---|---|---|
| kernel del 0.366 (`runs/2251228/kernel_output`) | 0.1126 | 0.0125 |
| kernel ens4 sin cabeza (`runs/2251361/kernel_output`) | 0.0750 | 0.0125 |
| **este candidato** (local, 2251432) | **0.0775** | 0.0125 |
| Δ candidato − 0.366 | **−0.035 [−0.044, −0.026]** | 0 (1 acierto perdido, 1 ganado) |

Es el mismo aviso que ens4 solo: el visible son 400 copias de filas enveda-180 de train y no representa al test
oculto (`visible_exact_match_2026-11-29.md`), pero el signo es contrario al arnés. La cabeza recupera +0.0025 sobre
ens4 en el visible. El 0.366 también subió en el visible respecto al 0.353 (0.108 → 0.1125) y subió en el tablero.

## Construcción y verificación

- **Assets:** `kaggle/assets/v2026-11-30-gpu-fase3g-ice-ens4-head` (job 2251428, worktree limpio `stage_wt_2251428`
  en `f59ef32`, suite 785 passed, 1 xfailed). `diff -rq` contra `v2026-11-30-gpu-fase3g-ice-ens4`: solo se añade
  `head/` (idéntico a `data/artifacts/head_v1_iceonly_ens4`) y cambia `dataset-metadata.json`, que **ya lleva el id
  nuevo `jqnx25/casmi26-gpu-assets-ens4-head`** (dataset nuevo, create).
- **Kernel:** `kaggle/inference_gpu_ens4_head` (`jqnx25/casmi26-gpu-infer-ens4-head`, nuevo). `infer.py` idéntico al
  de `kaggle/inference_gpu_ens4`. Instrucciones y qué revisar en el log, en su `README.md`.
- **Inferencia local** (job 2251432, `jobs/casmi_infer_head_local.slurm`, `REF=f59ef32`, ICEBERG en 30 CPU):
  - `submission valid` ×3, 0 WARNING;
  - `submission_test_ranker.csv` **idéntico byte a byte** al `submission_ranker.csv` del kernel ens4 en Kaggle;
  - ICEBERG: `molecules=371 changed=371 changed_top1=0 mismatch=0 no_scores=29` (igual que en Kaggle); la lista tras
    ICEBERG difiere de la de Kaggle solo por el ruido CPU/GPU ya conocido (MRR visible 0.0749 frente a 0.0750);
  - cabeza: `K=10 rule=reorder threshold=1.2947 signals=ice molecules=400 leader_changes=20 lists_changed=399
    mismatch=0 prefixed=0 no_features=0 with_ice=371`, 1.2 s. El 0.366 cambiaba 21 líderes en el visible.
  - Tiempo: ranker 712 s, ICEBERG 1,186 s (CPU), total 1,899 s. En Kaggle se espera ≈ 2,870 s.
- **verify_candidate** (job 2251445, `reports/verify/v2026-11-30-gpu-fase3g-ice-ens4-head.md`): tests,
  model_parity, local_inference, prior_parity, timing (1,899 × 9 = 17,091 s; tope 25,920) y not_repeated en ✅.
  - `code_parity` ❌ **a propósito**: `code/` es el commit `f59ef32`, el mismo que ya corrió en Kaggle como ens4 v1
    (allí estaba en ✅). El repo tiene después cambios en `casmi/gen_rank.py` y `casmi/select.py` (interruptor de
    modo único, apagado por defecto) y en tres scripts de análisis; no forman parte del candidato.
  - `motive` ❌ solo porque la mejor del `lb_log` es la vía rápida (0.511); la Δ está medida contra el 0.366.
  - `registered` y `reserve` ❌: son de la sesión de envíos. `kernel_log` ⏳.

## Expectativa

En el arnés, +0.005 a +0.006 en v3.2 sobre el 0.366, con c2′ plano y el visible en contra. La cabeza llegó al tablero
a unas 3 veces su Δ de arnés; ens4 no tiene score. Rango honesto en el tablero: de −0.005 a +0.010 sobre 0.366, con
ruido sd ≈ 0.02 por envío. Enviarlo es decisión del usuario.
