# Kernel GPU del 0.353 + overlay de MULTIPLEX (`jqnx25/casmi26-gpu-infer-mx`)

Es el kernel del 0.353 (`kaggle/inference_gpu`, léase su README) con **una sola diferencia**: se le adjunta el dataset
`jqnx25/casmi26-multiplex-overlay`. Con él se activa la última etapa del kernel, `casmi.overlay_stage`, que en el
dataset viaja como `overlay_stage.py`. `infer.py` es el mismo archivo (enlace a `kaggle/inference/infer.py`), y sin ese
dataset la etapa queda apagada.

## Qué hace la etapa

Para cada molécula busca en la librería GNPS MULTIPLEX-SYNTHESIS (479,163 espectros, 139,110 estructuras; CC0;
`SOURCES.md` E4b) con la misma ventana de masa que la librería propia. El mejor hit se coloca según esta regla:

- **Rank 1:** coseno ≥ 0.80, al menos 4 picos emparejados y ninguna estructura de la librería propia con coseno ≥ 0.90.
- **Rank 2:** mismas condiciones, pero coseno entre 0.72 y 0.80.

La configuración está en `overlay.json`. La regla es la del linaje público (+0.013 en su LB). Si la etapa falla, se
queda la submission anterior.

## Daño medido en el arnés

Job 2250772, `reports/lessons/gnps_e180x_diag_2026-11-28.md`: en 8,450 preguntas se activa 21 veces, acierta 15 y rompe
4 rank 1 correctos (la peor clase pierde 0.001). El beneficio no se puede medir en el arnés, porque sus verdades salen de
train.

## Corrida en Kaggle (job 2250787, kernel v1), 400 visibles

| fase | segundos |
|---|---|
| ranker | 1,818 |
| ICEBERG | 710 |
| overlay | 158 |
| **total** | **2,690** |

Revisiones del log:

- `submission valid` **tres veces**: tras el ranker, tras ICEBERG y tras el overlay.
- `iceberg stage: ... changed_top1=0 mismatch=0`.
- `overlay stage: module=dataset library=479,163 ... molecules=400 with_ext_hit=121 rank1=0 rank2=0 changed=0`.

**Paridad:**

- `submission.csv` es **idéntico byte a byte** a la salida del kernel del 0.353 (job 2250670) y a
  `submission_pre_overlay.csv`.
- En el visible el overlay no se activa en ninguna molécula, y eso es lo esperado. El visible son copias de enveda-180
  que la librería propia reconoce con coseno ≥ 0.90.
- La prueba local de `jobs/kaggle_overlay_dataset.slurm` (job 2250783) dio las mismas estadísticas: 121 moléculas con
  hit, 0 cambios.

## Qué decide este diagnóstico

Fuera de la etapa de overlay, la submission es idéntica al 0.353: todo cambio en el público viene de moléculas donde la
etapa se activó. Si el oculto tiene moléculas con espectro en MULTIPLEX, cada una que acierte en el rank 1 vale ~+0.008
en el público.

| resultado en el público | lectura |
|---|---|
| ≥ 0.357 | hay moléculas tipo MULTIPLEX en el test: el overlay se adopta |
| 0.353 | no se activó en la parte pública (o se compensó): neutro, con riesgo bajo de mantenerlo |
| ≤ 0.349 | promociones equivocadas: no se adopta |

**Sin enviar.** Lo envía la sesión de envíos, previa anotación en `reports/lb_log.md`.
