# Kernel GPU: ensamble de 4 encoders + etapa de cabeza (`jqnx25/casmi26-gpu-infer-ens4-head`)

Es el kernel `casmi26-gpu-infer-ens4` (ranker reentrenado sobre el ensamble `encoder_augreg_v31_s1..s4` + ICEBERG con
el rank 1 bloqueado) más la etapa de cabeza que dio 0.366 sobre el 0.353 (`casmi26-gpu-infer-head`), con el modelo de
cabeza reentrenado sobre el orden del ranker ens4 (`data/artifacts/head_v1_iceonly_ens4`, umbral 1.2947, 2 % de cambios
de líder fuera de fold). Detalle y números: `reports/lessons/ens4_head_candidate_2026-11-30.md`.

## Datasets

| dataset | estado | qué trae |
|---|---|---|
| `jqnx25/casmi26-gpu-assets-ens4-head` | **nuevo, hay que crearlo** desde `kaggle/assets/v2026-11-30-gpu-fase3g-ice-ens4-head` (su `dataset-metadata.json` ya lleva este id) | los assets de `casmi26-gpu-assets-ens4` idénticos (mismo commit `f59ef32` en `code/`) + `head/` |
| `jqnx25/casmi26-iceberg-msg`, `jqnx25/casmi26-py312-cu124-wheels`, `metric/rdkit-2026-3-3-wheel`, la competencia | sin cambios | |

`infer.py` de esta carpeta es una copia de `kaggle/inference/infer.py` del commit `f59ef32`, idéntica a la de
`kaggle/inference_gpu_ens4`.

## Qué revisar en el log

- `ranker=ltr_gen lightgbm=... encoder=on`, `prior: {'prefix': 'none'}`, ningún `WARNING fallback` del encoder.
- `iceberg stage: on top=50 lam=0.5 lock_first=True` y `iceberg stage: device=cuda ... changed_top1=0 mismatch=0`.
- `head stage: on K=10 rule=reorder threshold=1.2947 features=98 ...` y después
  `head stage: K=10 rule=reorder threshold=1.2947 molecules=... leader_changes=... mismatch=0 no_features=0`.
- `submission valid` **tres veces** (ranker, ICEBERG, cabeza).
- Ningún `WARNING head stage ...` ni `WARNING iceberg stage ...`: con cualquiera de los dos la submission en disco es la
  de la etapa anterior (válida, pero no es este candidato).
- Tiempo ≈ el del kernel ens4 (2,867 s en el visible) + unos segundos.
