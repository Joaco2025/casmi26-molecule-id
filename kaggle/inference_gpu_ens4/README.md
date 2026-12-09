# Kernel GPU con el ensamble de 4 encoders (`jqnx25/casmi26-gpu-infer-ens4`)

Es el kernel del 0.353 (`casmi26-gpu-infer`) con el encoder de producción sustituido por el ensamble
`encoder_augreg_v31_s1..s4` y el ranker final reentrenado sobre sus features
(`data/artifacts/ltr_gen_sel_v5_ens4_r500_pfxnone`). Detalle, números y avisos:
`reports/lessons/ens4_encoder_candidate_2026-11-30.md`.

## Datasets

| dataset | estado | qué trae |
|---|---|---|
| `jqnx25/casmi26-gpu-assets-ens4` | **nuevo, hay que crearlo** desde `kaggle/assets/v2026-11-30-gpu-fase3g-ice-ens4` (cambiando antes el `id` de su `dataset-metadata.json`, que apunta al del 0.353) | assets del 0.353 con `encoder/<4 miembros>/`, `ltr_gen/` nuevo y `code/` del commit `f59ef32` |
| `jqnx25/casmi26-iceberg-msg`, `jqnx25/casmi26-py312-cu124-wheels`, `metric/rdkit-2026-3-3-wheel`, la competencia | sin cambios | |

`casmi26-gpu-assets` (el del 0.353) no se toca. `infer.py` de esta carpeta es una copia de `kaggle/inference/infer.py`
del commit `f59ef32`.

## Qué revisar en el log

- `ranker=ltr_gen lightgbm=... encoder=on`, `prior: {'prefix': 'none'}`, ningún `WARNING fallback` del encoder.
- Etapa ICEBERG como en el 0.353.
