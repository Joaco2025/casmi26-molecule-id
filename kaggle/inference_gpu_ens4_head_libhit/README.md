# Kernel de DIAGNÓSTICO «con hit de librería» (`jqnx25/casmi26-gpu-infer-libhit`)

Es el kernel de producción `casmi26-gpu-infer-ens4-head` (tablero 0.375, envío 59192183) con **una sola línea
cambiada** en `infer.py`: `PRIOR_OVERRIDE = {'answer_if': 'lib_hit'}`. Con eso `casmi.gen_rank._answered` conserva la
lista de las moléculas que tienen un hit de librería por encima de tau (`first` no vacío, antes de cualquier compuerta
de prefijo) y pone la respuesta de relleno `C` (metano, nunca es una verdad: el pool empieza en 150 Da) a las demás.
Es la condición complementaria exacta del diagnóstico «grupo débil» (`kaggle/inference_gpu_weak`,
`answer_if: no_lib_hit`): la misma función y la misma definición de hit.

Las moléculas de relleno no se vuelcan (`_dump_head` las salta), así que ICEBERG y la cabeza solo trabajan sobre las
respondidas y su orden queda igual al de producción. El tablero de este kernel es exactamente lo que aportan al 0.375
las moléculas con hit de librería. **Es 1 submission de diagnóstico; no es candidato.**

## Datasets

Las mismas fuentes que producción (no hay dataset nuevo): `jqnx25/casmi26-gpu-assets-ens4-head`,
`jqnx25/casmi26-iceberg-msg`, `jqnx25/casmi26-py312-cu124-wheels`, `metric/rdkit-2026-3-3-wheel` y la competencia.

## Qué revisar en el log

- `prior: {'prefix': 'none', 'answer_if': 'lib_hit'}` en la línea de `candidate selection`.
- `ranker=ltr_gen ... encoder=on`, ningún `WARNING fallback`.
- `iceberg stage: device=cuda ... changed_top1=0 mismatch=0` y `head stage: ... mismatch=0 no_features=0`.
- `submission valid` tres veces (ranker, ICEBERG, cabeza) y ningún `WARNING iceberg stage` / `WARNING head stage`.
- Tiempo por debajo del de producción (menos moléculas pasan por ICEBERG).

Verificación local y lectura pre-registrada: `reports/lessons/libhit_diagnostic_2026-12-02.md`.
