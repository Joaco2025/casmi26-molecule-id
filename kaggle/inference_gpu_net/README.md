# Kernel GPU con ICEBERG + etapa de cabeza + red test-test (`jqnx25/casmi26-gpu-infer-net`)

Es el kernel de la etapa de cabeza (`casmi26-gpu-infer-head`, ver `kaggle/inference_gpu_head/README.md`) más **una sola
etapa nueva, la última**: la red molecular test-test del linaje público (N-1c + D-L1) como post-proceso
(`casmi/net_stage.py`). Reordena los puestos 2–25 de cada lista; **el rank 1 no cambia nunca**, ni el conjunto de
candidatos. Detalle y números: `reports/lessons/net_stage_2026-11-30.md`.

`infer.py` es la copia del de `kaggle/inference_gpu_head/` más el interruptor `NET_STAGE`, `net_assets`,
`run_net_stage` y el bloque de la etapa al final (test `tests/test_infer_net.py`: el diff solo añade líneas).

## Datasets

| dataset | estado | qué trae |
|---|---|---|
| `jqnx25/casmi26-gpu-assets-head` | sin cambios (el de la etapa de cabeza) | código `casmi/` (sin `net_stage.py`), librería, pool, modelos, `head/` |
| `jqnx25/casmi26-net-stage` | **nuevo, hay que crearlo** desde `kaggle/assets/v2026-11-30-net-stage/` | `net_stage.py` (copia de `casmi/net_stage.py` del commit del staging) + `net.json` |
| `jqnx25/casmi26-iceberg-msg`, `jqnx25/casmi26-py312-cu124-wheels`, `metric/rdkit-2026-3-3-wheel`, la competencia | sin cambios | |

Como el código de `casmi26-gpu-assets-head` no trae `casmi.net_stage`, `net_assets` carga `net_stage.py` desde el
dataset que tiene `net.json` (importa `casmi.chem`, `casmi.fingerprints` y `casmi.spectra`, idénticos en esos assets).
Ningún dataset de los kernels ya enviados se toca.

## Qué revisar en el log

- Todo lo del kernel de cabeza (`submission valid` tres veces, sin `WARNING head stage` ni `WARNING iceberg stage`).
- `net stage: on lam=0.35 steps=2 anchors=True mass=True tau=0.6 min_matched=6 budget_s=1800 module=.../net_stage.py`.
- `net stage: lam=0.35 ... molecules=... edges=... lists_changed=... leader_changes=0 ... seconds=...` y después
  un cuarto `submission valid` y `wrote ... (net stage)`.
- `submission_pre_net.csv` en `/kaggle/working` = la submission del kernel de cabeza (paridad).
- Ningún `WARNING net stage ...`. Con uno, la submission en disco es la del kernel de cabeza.
