# Kernel GPU con ICEBERG + etapa de cabeza (`jqnx25/casmi26-gpu-infer-head`)

Es el kernel del 0.353 (`casmi26-gpu-infer`, ranker fase3g + ICEBERG con el rank 1 bloqueado) más una etapa nueva
**después** de ICEBERG: un LightGBM pequeño (`casmi/head_stage.py`) mira las 10 primeras identidades del ranker con sus
features de producción, los huecos de score y los scores ICEBERG, y

- reordena esas 10 (el líder queda fijo salvo confianza > umbral),
- cambia el líder solo si la confianza supera 1.4591 (≈ 2 % de las moléculas fuera de fold),
- deja debajo, en su orden, el resto de la lista fusionada del 0.353.

Detalle, números y traspaso: `reports/lessons/head_stage_candidate_2026-11-30.md`.

## Datasets

| dataset | estado | qué trae |
|---|---|---|
| `jqnx25/casmi26-gpu-assets-head` | **nuevo, hay que crearlo** desde `kaggle/assets/v2026-11-30-gpu-fase3g-ice-head` | los assets del 0.353 idénticos (ltr_gen, library, analogs, ltr, ltr_enc, encoder, pylib, candidates) + `code/` del commit del staging + `head/` (modelo de cabeza) |
| `jqnx25/casmi26-iceberg-msg` | sin cambios | el del 0.353 |
| `jqnx25/casmi26-py312-cu124-wheels` | sin cambios | |
| `metric/rdkit-2026-3-3-wheel` y la competencia | sin cambios | |

`casmi26-gpu-assets` (el del 0.353) **no se toca**. `infer.py` de esta carpeta es una copia (no un enlace) del
`kaggle/inference/infer.py` del mismo commit que `code/` de los assets.

## Qué revisar en el log

- `ranker=ltr_gen lightgbm=... encoder=on`, `prior: {'prefix': 'none'}`.
- `iceberg stage: on top=50 lam=0.5 lock_first=True`.
- `head stage: on K=10 rule=reorder threshold=1.4591 features=98 dump_columns=56`.
- `iceberg stage: device=cuda ... changed_top1=0 mismatch=0`.
- `head stage: K=10 rule=reorder threshold=1.4591 molecules=... leader_changes=... mismatch=0 no_features=0`.
  En el visible (yuca, CPU): `molecules=400 leader_changes=21 lists_changed=396 mismatch=0`, 1.3 s.
- `submission valid` **tres veces** (ranker, ICEBERG, cabeza).
- Ningún `WARNING head stage ...` ni `WARNING iceberg stage ...`. Con cualquiera de los dos, la submission en disco es la
  de la etapa anterior: válida, pero no es este candidato.

Esperado: público 0.353 + 0 a +0.005 (ruido sd ≈ 0.02 por envío).
