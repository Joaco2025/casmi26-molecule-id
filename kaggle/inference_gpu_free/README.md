# Kernel GPU con ICEBERG y el líder libre (`jqnx25/casmi26-gpu-infer-free`)

Es el kernel del 0.353 (`kaggle/inference_gpu`, léase su README) con **un solo cambio**: en la etapa ICEBERG, el lugar 1 ya no está bloqueado (`lock_first: false`, top 50, λ 0.5). `infer.py`, los assets y los checkpoints son idénticos; solo cambia el `iceberg.json`, que viene en el dataset nuevo `jqnx25/casmi26-iceberg-free` (job 2250714, mismos sha256 de los checkpoints que `casmi26-iceberg-msg`). Así el kernel y el dataset del 0.353 no se tocan.

## Kernel v1 en Kaggle (job 2250715), 400 visibles

- **Tiempo:** ranker 1,923 s + ICEBERG 744 s = **2,667 s**.
- **Revisiones:**
  - `submission valid` dos veces;
  - ICEBERG en los dos T4;
  - `iceberg stage: ... lock_first=False ... changed_top1=65 mismatch=0 no_scores=29`.
- Aquí `changed_top1` **no** tiene que ser 0: es justo lo que cambia. Ese 17.5 % (65 de 371) es más que la tasa fuera de fold, que va de 0.02 a 0.15 según la clase (job 2250717). Puede ser porque el test visible tiene más moléculas difíciles o porque ICEBERG MSG es más ruidoso en timsTOF.

## Qué se espera

Libre contra fijo (la del 0.353), pareado fuera de fold (`scripts/iceberg_lead_audit.py`, job 2250713):

| clase | Δ |
|---|---|
| v3.2 | **+0.0023 [+0.0009, +0.0038]** |
| c1 (v31 / v2h) | +0.0020 / +0.0041 |
| c2 popular | +0.0031 [−0.0030, +0.0089] |

- **Líderes:** en c1 se bajan 4 líderes correctos y se suben 19 respuestas correctas al 1, sobre 2,450 moléculas.
- **LB esperado:** ≈ 0.353 + 0.002, muy por debajo del ruido del leaderboard.

## Resultado

Enviado el 2026-11-28 (submission 59061000, kernel v2, job 2250719: 2,793 s, `submission valid` dos veces, `changed_top1=65`): **0.349**, −0.004 frente al 0.353 con el líder fijo, cuando se esperaba +0.002.

- Con ~125 moléculas en el público (ruido ≈ ±0.004 por molécula que cambia), la diferencia no distingue las dos hipótesis: no confirma la ganancia del arnés ni prueba que ICEBERG meta ruido en timsTOF.
- El mejor público sigue siendo el 0.353 (líder fijo). Las dos quedan como candidatas a final; elegir es decisión del usuario.
- No se insiste en el líder libre con los checkpoints MSG. Si el afinado timsTOF pasa su corte, se prueba primero con el líder fijo (`casmi26-iceberg-tims`) y solo después, si gana, se vuelve a medir soltar el lugar 1.
