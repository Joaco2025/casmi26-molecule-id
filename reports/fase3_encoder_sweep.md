# Fase 3 — sweep del encoder espectro→Morgan (2026-11-22)

## Cambios de código (scripts/train_encoder.py, tests/test_encoder.py)
- Flags de tamaño: `--d-model --n-layers --n-heads --d-ff --dropout --weight-decay`. Los defaults coinciden con `EncoderConfig()`, y el `encoder.json` de producción sigue cargando (hay test).
- Aumentación solo en entrenamiento (la validación nunca se aumenta): `--prec-jitter-mda`, `--prec-jitter-ppm`, `--mz-jitter-ppm`, `--mz-jitter-mda`, `--peak-dropout` (siempre conserva ≥1 pico, el base peak), `--intensity-noise` (log-normal, renormaliza a máx 1). Con todo en 0 no consume RNG, así que el entrenamiento default es idéntico al anterior.
- `--select-by {val_bce,val_cos,val_tani@0.5}` (default val_bce) y `--save-last`. `encoder.json/meta` registra `aug`, `select_by` y `train`.
- **No** se entrena con el precursor medido: `library/meta.parquet` no trae `precursor_mz` (solo `struct_mass` + aducto). El jitter cubre ese hueco.
- Tests: 38 verdes (jobs 2247240 y 2247465). Hubo RED en el primer bloque (job 2247239, 11 fallos). En el segundo (select-by) el RED no se demostró por un problema de comillas en `TESTS`.

## Corridas (1 MI210 cada una, batch 512, lr 3e-4, cap 16)
Aug = `--prec-jitter-mda 5 --mz-jitter-ppm 10 --peak-dropout 0.1 --intensity-noise 0.1`.
Las d512L8 y d768L8 (2247244–47) las canceló el coordinador antes de arrancar (tope de 4 GPUs del grupo, prioridad para el generador de clase 3).

| run (job) | config | épocas | s/época | mejor época (criterio) | val_bce | val_cos | val_tani@0.5 |
|---|---|---|---|---|---|---|---|
| producción (2247101) | d256 L4 | 20 | 108 | 18 (bce) | 0.0577 | 0.631 | 0.373 |
| semillas 60 ep (2247236/7/8) | d256 L4 | 60 | ~100 | 46/35/52 (bce) | 0.0565±0.0001 | 0.643 | 0.395 |
| d512L6 (2247242) | d512 L6 h8 ff2048 | 80 | 300 | 7 (bce) | **0.0556** | 0.651 | 0.412 |
| — última época | | | | 79 | 0.0656 | 0.653 | 0.452 |
| d512L6aug (2247243) | + aug | 80 | 310 | 10 (bce) | **0.0556** | 0.650 | 0.411 |
| — última época | | | | 79 | 0.0605 | 0.656 | 0.445 |
| **d512L6augreg (2247467)** | + aug, dropout 0.2, wd 0.05 | 50 | 320 | 49 (cos) | 0.0568 | **0.662** | 0.443 |

Baseline (frecuencia media por bit): bce 0.0798, cos 0.468, tani 0.176.

Observaciones:
- d512 sobreajusta: val_bce toca fondo en la época 7–10 y luego sube por sobreconfianza, mientras val_cos y val_tani siguen subiendo. Elegir por val_bce descarta el modelo que mejor rankea, por eso existe `--select-by`. Las corridas 2247242/43 solo guardaron `best` por bce, así que sus modelos tardíos (tani 0.45) no se conservaron.
- Con aug y regularización la brecha train/val baja (train_bce 0.038 contra 0.023 sin aug) y queda el mejor val_cos de todo el sweep, con bce aún por debajo de producción.

## Robustez al precursor medido (job 2247853, 5,000 espectros val sin cap, CPU)
| modelo | limpio cos / tani | gauss 5 mDa | gauss 20 ppm | shift +10 mDa |
|---|---|---|---|---|
| producción d256L4 | 0.621 / 0.362 | 0.610 / 0.347 | 0.606 / 0.343 | 0.586 / 0.318 |
| d512L6 (sin aug) | 0.640 / 0.399 | 0.622 / 0.374 | 0.616 / 0.367 | 0.584 / 0.329 |
| d512L6aug | 0.640 / 0.401 | 0.639 / 0.400 | 0.638 / 0.399 | 0.637 / 0.397 |
| **d512L6augreg** | **0.654 / 0.436** | 0.653 / 0.435 | 0.652 / 0.433 | **0.651 / 0.432** |

Sin aug, el encoder depende del precursor teórico exacto: con un error de 10 mDa pierde 0.035–0.056 de cos, y el d512 sin aug queda por debajo de producción. Con jitter es prácticamente invariante (≤0.004). En el test oculto (timsTOF, precursor medido) la ganancia esperada frente a producción es mayor que la de val limpio: +0.065 cos y +0.11 tani con un shift de 10 mDa.

## Inferencia CPU (job 2247254, AMD EPYC 9354, 4 hilos, `predict_probs`, batch 256)
| modelo | parámetros | s / 1,000 espectros |
|---|---|---|
| d256 L4 | 5.6 M | 2.1 |
| d512 L6 | 21.7 M | 10.4 |
| d512 L8 | 28.0 M | 13.5 |
| d768 L8 | 59.8 M | 27.8 |
Con unos pocos miles de espectros en test, incluso d768 ocupa minutos: el presupuesto de 9 h no es la restricción. El peso de d512L6 es de 87 MB.

## Artefacto
`data/artifacts/encoder_d512L6augreg/` (`encoder.json`, `encoder.pt`, `history.json`) es una copia de `runs/2247467/encoder/best` (época 49, igual a `last`). Carga con `load_encoder` sin cambios de código. **No** sustituye a `data/artifacts/encoder`: hay que reentrenar el LTR (las features del encoder cambian) y validar con el arnés (Clases 1–3) antes de adoptarlo.

## Siguientes pasos sugeridos
1. Re-extraer las features del encoder con d512L6augreg y medir MRR en el arnés.
2. Si gana: 2–3 semillas de d512L6augreg (~4.5 h cada una) para hacer ensemble, y probar d512L8augreg con `--select-by val_cos --save-last`.
3. Medir la sensibilidad a σ del jitter (2 o 10 mDa) y a dropout 0.3.

## Semillas con exclusiones v3.1 y ensemble (2026-11-23)
- Las semillas se entrenan con `EXCL=data/artifacts/encoder_excl_v31.json`, que cubre las truths de holdout_v2/v3/v31 con Tanimoto ≥0.85. Las de v2h quedan cubiertas porque sus queries son las mismas que v2. Configuración: d512L6augreg, 50 épocas, `--select-by val_cos --save-last`.
- `jobs/casmi_train_encoder.slurm` admite `EXCL`, que debe existir; se reutiliza y nunca se regenera.
- `scripts/predict_encoder.py --model A B ...` hace el ensemble promediando las probabilidades por espectro. Con un solo modelo el resultado es idéntico al de antes.
- s0 (2247467) se entrenó con las exclusiones v2: está **dentro de muestra para v31** y no se usa en enc_pred.

Val común (split val con exclusiones v31, cap 16, muestra fija; 75,747 espectros, 12,617 identidades; job 2247934):

| modelo | val_bce | val_cos | val_tani@0.5 |
|---|---|---|---|
| s0 (excl v2) | 0.0566 | 0.6618 | 0.4420 |
| s1 (2247927, época 47) | 0.0566 | 0.6622 | 0.4432 |
| s2 (2247928, época 46) | 0.0566 | 0.6620 | 0.4422 |
| **ensemble s1+s2** | **0.0515** | **0.6820** | **0.4558** |
| ensemble s0+s1+s2 | 0.0498 | 0.6892 | 0.4595 |

El ensemble aporta +0.020 de cos con 2 semillas y +0.027 con 3, así que se lanzaron s3 y s4 (jobs 2248030 y 2248031).

Artefactos:
- `data/artifacts/encoder_augreg_v31_s1/` y `encoder_augreg_v31_s2/` (87 MB cada uno).
- `data/artifacts/enc_pred_2248032/{v2,v2h,v31}/s{0..4}.parquet`: ensemble s1+s2, mismo formato por archivo que enc_pred_2247113, 845 moléculas por holdout, 46 MB.

### Semillas 3 y 4 (2248030/31) y ensemble de 4 (job 2248045, mismo val)
| modelo | val_bce | val_cos | val_tani@0.5 |
|---|---|---|---|
| s3 | 0.0566 | 0.6617 | 0.4421 |
| s4 | 0.0562 | 0.6612 | 0.4396 |
| ensemble s1+s2+s3 | 0.0498 | 0.6891 | 0.4593 |
| **ensemble s1..s4** | **0.0490** | **0.6924** | **0.4604** |
| ensemble s0..s4 (s0 dentro de muestra para v31) | 0.0484 | 0.6949 | 0.4617 |

Frente a producción d256L4 (0.0577 / 0.631 / 0.373), el ensemble s1..s4 mejora +0.061 en cos y +0.088 en tani, y además es robusto al precursor medido.

**enc_pred recomendado: `data/artifacts/enc_pred_2248046/{v2,v2h,v31}/s{0..4}.parquet`**, el ensemble s1..s4, todo fuera de muestra para v2, v2h y v31.

Modelos: `data/artifacts/encoder_augreg_v31_s{1,2,3,4}/`, 87 MB cada uno, 348 MB en total.

Inferencia en Kaggle: cuesta unos 4×10.4 = 42 s por 1,000 espectros con 4 hilos. Es despreciable frente a 9 h, pero el paquete sube unos 350 MB.
