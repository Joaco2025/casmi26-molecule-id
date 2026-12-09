# Candidato «ensamble de 4 encoders» (vía propia, 2026-11-30)

Es el kernel del 0.353 (ranker fase3g + ICEBERG) con dos cambios: el encoder único de producción (d256L4, val_cos
0.631) se sustituye por el ensamble `encoder_augreg_v31_s1..s4` (d512L6, val_cos 0.692, entrenados el 11-23 con código
de este repo), y el ranker final se reentrena con la misma receta sobre exports que llevan las features de ese
ensamble. No entra ningún recurso externo nuevo.

## De dónde sale

- Al cerrar DreaMS, cada encoder ordenando solo (`scripts/single_feature_mrr.py`) mostró que el encoder propio doblaba
  a DreaMS en v3.1 y lo igualaba en v2h. Causa: el export v3.1 de producción (`runs/2248346/topn`) usa
  `runs/2247525/enc_pred`, de un encoder entrenado solo con las exclusiones de v2, que **vio** las verdades
  c2′/c2″/c3 de v3.1 (`reports/fase3_ltr_gen.md`).
- El ensamble se descartó el 11-23 como «no concluyente» porque se comparó contra esa base con fuga.

## Medición (fuera de fold, config P1, 3 semillas en bolsa; job 2251291)

Referencia «producción honesta» (P): ranker entrenado como producción (v2h + export v3.1 con fuga) puntuando filas
cuyo encoder está fuera de muestra (gemelo del d256L4 entrenado con `encoder_excl_v31.json`, job 2251288).

| clase | producción honesta | arnés que se citaba | ensamble vs P [IC95] | mismo encoder, ranker reentrenado honesto vs P |
|---|---|---|---|---|
| v2h:c1 | 0.930 | 0.925 | **+0.012 [+0.003, +0.021]** | −0.001 [−0.005, +0.002] |
| v2h:c2 (popular) | 0.683 | 0.680 | +0.005 [−0.006, +0.015] | −0.000 [−0.008, +0.007] |
| v2h:c2b | 0.791 | 0.790 | **+0.043 [+0.031, +0.055]** | +0.004 [−0.004, +0.010] |
| v2h:c3 | 0.102 | 0.100 | −0.001 [−0.007, +0.006] | −0.002 [−0.007, +0.003] |
| v31:c1 | 0.927 | 0.926 | +0.005 [−0.009, +0.018] | −0.004 [−0.010, +0.003] |
| v31:c2′ | 0.519 | 0.531 | −0.005 [−0.017, +0.007] | −0.002 [−0.010, +0.006] |
| v31:c2″ | 0.542 | 0.616 | **+0.050 [+0.032, +0.067]** | +0.005 [−0.003, +0.013] |
| v31:c3 | 0.090 | 0.130 | +0.006 [−0.001, +0.013] | +0.004 [−0.001, +0.008] |

- Ponderado v3.2 ≈ **+0.005**. c2′, la clase que más se parece al test según las particiones del tablero, no se mueve.
- Regla de envío en el arnés: hay clases con IC inferior > 0 y ni c1 ni c2 popular tienen IC < 0.
- Las ganancias de c2b y c2″ (+0.04/+0.05) están por encima del ruido de semilla del reentreno (~0.015 por clase).
- Reportes: `enc_swap_{P,D1,D}_2251291.json`, `enc_honest_{C,A,B}_2251285.json`. Exports: v2h 2251286, v3.1 2251282
  (ensamble), 2251290 (gemelo), 2251283 (control con fuga; reproduce la referencia de producción dentro del ruido).

## Aviso: el test visible empeora

`scripts/rank1_changes.py visible` (job 2251338, `rank1_changes_ens4_visible.json`), inferencia local sin ICEBERG:

| | MRR@25 visible | hit@1 |
|---|---|---|
| producción (2251337) | 0.081 | 0.010 |
| candidato (2251336) | 0.047 | 0.013 |
| Δ | **−0.034 [−0.040, −0.028]** | +0.003 [0, +0.008] |

El visible son 400 copias byte a byte de filas enveda-180 de train, donde todos los modelos degradan la coincidencia
exacta de librería (`visible_exact_match_2026-11-29.md`); no representa al test oculto, pero es el mismo signo que
retuvo al candidato de fusión de gemelos. Los líderes casi no cambian (0 aciertos perdidos, 1 ganado); lo que baja es
la posición de la verdad dentro de los puestos 3–25. Queda a criterio de quien decide el envío.

## Construcción y verificación

- **Modelo:** `data/artifacts/ltr_gen_sel_v5_ens4_r500_pfxnone` (job 2251325; `train_ltr_from_exports.py --topn
  v2h=runs/2251286/topn v31=runs/2251282/topn --like data/artifacts/ltr_gen_sel_v1_pop_top100 --rounds 500 --prior
  '{"prefix": "none"}'`). Primera etapa, selección, generación y `ltr_enc` de respaldo: los de producción.
- **Código:** `infer.encoder_dirs` (assets `encoder/<miembro>/encoder.pt`; `predict_encoder.py` promedia) y
  `ENCODER_DIRS` en `scripts/stage_kaggle_assets.sh`. Commit `f59ef32`.
- **Assets:** `kaggle/assets/v2026-11-30-gpu-fase3g-ice-ens4` (job 2251335, worktree limpio `stage_wt_2251335`, suite
  completa 785 passed, 1 xfailed). Frente a fase3g cambian `encoder/` (4 miembros, ~350 MB), `ltr_gen/` y `code/`.
  **Su `dataset-metadata.json` apunta a `jqnx25/casmi26-gpu-assets` (el del 0.353): hay que cambiar el id a
  `jqnx25/casmi26-gpu-assets-ens4` antes de crear el dataset.**
- **Kernel:** `kaggle/inference_gpu_ens4` (`jqnx25/casmi26-gpu-infer-ens4`, `infer.py` copiado del commit `f59ef32`).
- **Tiempo local (4 CPU, 400 visibles):** 724 s frente a 591 s de producción (+22 %; el encoder corre en CPU).
  Proyección × 9 = 6,516 s; tope 25,920 s.
- **verify_candidate** (job 2251340, `reports/verify/v2026-11-30-gpu-fase3g-ice-ens4.md`): tests, code_parity,
  model_parity, local_inference (`submission valid`, 0 WARNING), prior_parity, timing y not_repeated en ✅.
  En ❌: `motive` solo porque la mejor del `lb_log` es ahora la vía rápida (0.511) y la Δ está medida contra el 0.353
  de la vía propia; `registered` y `reserve` (4 envíos hoy), que son de la sesión de envíos. `kernel_log` ⏳.

## Qué revisar en el log del kernel

- `ranker=ltr_gen lightgbm=... encoder=on`, `prior: {'prefix': 'none'}`, sin `WARNING fallback` del encoder.
- La etapa ICEBERG igual que en el 0.353.

## Kernel en Kaggle (sesión de envíos, job 2251361)

`jqnx25/casmi26-gpu-infer-ens4` v1 con el dataset nuevo `jqnx25/casmi26-gpu-assets-ens4`: `ranker=ltr_gen
lightgbm=4.6.0 encoder=on`, `prior: {'prefix': 'none'}`, sin `WARNING fallback`, `enc_probs.parquet` en la salida,
ICEBERG `molecules=371 changed=371 changed_top1=0 mismatch=0 no_scores=29`, `submission valid` ×2. Ranker 2,158 s
(el 0.353: 2,365 s), total 2,867 s: los 4 miembros caben de sobra y no hace falta la variante de 2. Salida en
`runs/2251361/kernel_output/`. En cola head → net → ens4; no se envía sin el OK del usuario.

## Expectativa

+0.005 en v3.2 con c2′ plano: en el tablero, de 0 a +0.005 sobre 0.353. No se ha subido nada a Kaggle.
