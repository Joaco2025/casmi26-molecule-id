# Ensamble de 8 encoders: no mejora al de 4 (2026-12-01)

Pregunta: el ensamble de 4 encoders subió el tablero +0.009 (0.366 → 0.375). ¿Doblar a 8 miembros da otro paso?
**Respuesta: no.** No se construyó ni se subió nada; producción sigue con ens4 + cabeza.

## Qué se hizo

- **Miembros nuevos:** semillas 5–8 con la receta de s1–s4 (d512L6, 50 épocas, aumentos, exclusiones
  `encoder_excl_v31.json`), jobs 2251504–2251507, ~4.3 h cada uno en una MI210. `best` val_cos: 0.661, 0.662,
  0.662, 0.661. Pesos en `~/casmi26/runs/225150{4..7}/encoder/best`.
- **Predicciones con los 8** (media, `predict_encoder.py`): job 2251524, `data/artifacts/enc_pred_2251524/{v2h,v31}`.
- **Exports del arnés** con esas features: v2h `runs/2251525/topn`, v3.1 `runs/2251526/topn`
  (`jobs/casmi_export_v31_encpred.slurm`, igual que los de ens4: 2251286 y 2251282).
- **Ranker fuera de fold** (`scripts/ltr_union_cv.py`, config P1, 500 rondas, bolsa de 3; job 2251527), pareado por
  molécula contra la misma medición de ens4 (`enc_swap_D_2251291.json`). Salida:
  `enc_swap_ens8_vs_ens4_2026-12-01.json`; scores en `runs/ens8_oof_2026-12-01/oof_ens8.parquet`.

## Resultado (MRR sin prefijo, ens8 − ens4, IC95, las 5 semillas)

| clase | ens8 | Δ vs ens4 |
|---|---|---|
| v2h:c1 | 0.931 | **−0.010 [−0.020, −0.002]** |
| v2h:c2 (popular) | 0.685 | −0.003 [−0.014, +0.007] |
| v2h:c2b | 0.832 | −0.002 [−0.009, +0.005] |
| v2h:c3 | 0.100 | −0.002 [−0.007, +0.003] |
| v31:c1 | 0.923 | −0.008 [−0.020, +0.002] |
| v31:c2′ | 0.514 | −0.000 [−0.010, +0.010] |
| v31:c2″ | 0.595 | +0.003 [−0.007, +0.014] |
| v31:c3 | 0.100 | +0.004 [−0.000, +0.009] |

Ponderado v3.2 (pesos de `head_rr_pair.py`): ≈ **−0.001**.

## Lectura

- Ninguna clase gana con IC > 0 y la clase 1 pierde (v2h con IC < 0). No cumple la regla de envío, así que no se
  repitió en las semillas de confirmación ni con la etapa de cabeza.
- Es una sola pareja de reentrenos del ranker; el ruido de reentreno por clase (~0.015 en las clases chicas, ~0.003
  ponderado) cubre casi todas las diferencias. Lo que se puede afirmar es que no hay una ganancia visible, no que
  8 sea peor que 4.
- El promedio de encoders con la misma receta ya está saturado con 4: los miembros nuevos son igual de buenos por
  separado (val_cos 0.66) y no aportan diversidad. Además el kernel tardaría más (el encoder corre en CPU).
- **Decisión:** cerrado. Para sacar más del encoder haría falta un modelo distinto (otra arquitectura, otros datos
  u otro objetivo), no más semillas.
