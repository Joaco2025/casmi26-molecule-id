# Curva de aprendizaje de la etapa de cabeza sobre ens4 (vía propia, 2026-12-01)

Pregunta: ¿la etapa de cabeza (`casmi/head_stage.py`, conjunto `ice_only`, K = 10, regla `reorder`, tasa 2 %) está
limitada por datos? Hoy se entrena con las 8,450 moléculas del arnés fuera de fold (≈ 84,500 filas; 5,911
identidades de verdad distintas). Solo medición: nada construido para el kernel.

## Diseño (fijado antes de correr)

- Filas, folds, lista base y modelo: los de la cabeza sobre ens4 (`runs/2251392/head`, `runs/2251291/oof_D.parquet`,
  ICEBERG de producción), igual que `judge_in_head_2026-12-01.md`.
- En cada fold, la cabeza se entrena con una fracción f ∈ {0.25, 0.5, 0.75, 1.0} de las **identidades de verdad** de
  los folds de entrenamiento y puntúa el fold retenido completo. Submuestreo por identidad (todas las copias de una
  verdad, en v2h/v3.1 y en las 5 semillas, entran o salen juntas): un uniforme por identidad con semilla de
  submuestreo 1, 2, 3; se conserva si < f. Dentro de una semilla los subconjuntos están anidados (0.25 ⊂ 0.5 ⊂ 0.75).
- Misma tasa del 2 %: umbral = cuantil 0.98 de la confianza fuera de fold en s0–2 de cada modelo (recalculado).
- Lectura: Δ v3.2 frente a la lista sin cabeza (fusionada ens4 + ICEBERG) por fracción, y pareado de la lista media
  de las 3 semillas (rr medio por molécula) frente a f = 1.0 con `scripts/head_rr_pair.py` (bootstrap por identidad
  de la verdad, IC95).
- **Criterio fijado:** si f = 0.5 pierde ≥ 0.002 frente a f = 1.0 (todas las semillas del arnés) → limitada por
  datos, vale ampliar; si pierde < 0.001 → nada que ganar, se cierra.
- Código: `scripts/head_stage_oof.py oof --train-frac … --frac-seed …` (por defecto 1.0: sin cambios);
  job `jobs/casmi_head_learning_curve.slurm`.

## Comprobación: f = 1.0 es la cabeza actual

Columna `rr:ice_only|reorder_r0.020` idéntica molécula a molécula (8,450/8,450, `np.array_equal`) a la de job 2251641;
umbral 1.295 y Δ frente a la lista fusionada +0.0028 [+0.0017, +0.0039] (todas), iguales.

## Resultados (job 2251647)

Δ v3.2 de la cabeza frente a la lista sin cabeza, `reorder` 2 %; media ± desviación entre las 3 semillas de submuestreo:

| f | identidades | s0–2 | s3–4 | todas |
|---|---|---|---|---|
| 0.25 | ~1,500 | +0.0011 ± 0.0006 | +0.0017 ± 0.0002 | +0.0014 ± 0.0005 |
| 0.50 | ~2,950 | +0.0017 ± 0.0005 | +0.0025 ± 0.0006 | +0.0020 ± 0.0005 |
| 0.75 | ~4,410 | +0.0024 ± 0.0002 | +0.0031 ± 0.0002 | +0.0027 ± 0.0002 |
| 1.00 | 5,911 | +0.0022 | +0.0035 | +0.0028 |

(Identidades: distintas conservadas en todo el arnés; cada fold entrena con ~4/5.)

Pareado, lista media de las 3 semillas − f = 1.0 (`head_rr_pair.py`):

| | s0–2 | s3–4 | **todas** |
|---|---|---|---|
| f = 0.5 − 1.0 | −0.0005 [−0.0012, +0.0001] | −0.0011 [−0.0020, −0.0002] | **−0.0007 [−0.0013, −0.0002]** |
| f = 0.75 − 1.0 | +0.0002 [−0.0005, +0.0008] | −0.0004 [−0.0012, +0.0004] | **−0.0001 [−0.0005, +0.0004]** |

Por semilla (todas, `--pair` interno): f = 0.5 −0.0005 / −0.0014 / −0.0004; f = 0.75 +0.0001 / −0.0002 / −0.0001;
f = 0.25 −0.0009 / −0.0018 / −0.0015. Por clase (f = 0.5 − 1.0, todas) solo v2h:c2 popular sale del ruido
(−0.0026 [−0.0049, −0.0004]); c1 ±0.0004.

## Lectura

- **Según el criterio fijado: cerrada.** Con la mitad de las identidades la cabeza pierde 0.0007, bajo el 0.001.
  La pérdida es real (IC < 0) pero pequeña, y la curva está plana arriba: 0.75 → 1.0 añade +0.0001 (IC centrado en 0).
- Extrapolar (el paso de 0.5 a 1.0 vale ~0.0007 y el de 0.75 a 1.0 ~0.0001) deja para duplicar los datos algo del
  orden de +0.0005 o menos, bajo el ruido de reentreno (~0.003 en v3.2). Ampliar el entrenamiento de la cabeza (más
  semillas del arnés, más identidades) no es una palanca; el techo de la cabeza lo ponen las señales (ICEBERG y las
  columnas del ranker), no la cantidad de filas.
- La varianza entre semillas de submuestreo cae de ±0.0005 (f ≤ 0.5) a ±0.0002 (f = 0.75): con todos los datos la
  cabeza es estable; el umbral también (1.21–1.40 con f = 0.5; 1.25–1.30 con f ≥ 0.75).

## Jobs y desviaciones

| job | qué |
|---|---|
| 2251643 | tests de `tests/test_head_stage_oof.py`: 14 pasan. **Desviación:** pensado como corrida en rojo, pero el job empezó a recolectar después de que la implementación ya estaba escrita, así que no quedó evidencia del rojo |
| 2251647 | tests (32 pasan) + medición: `head_lcurve_oof_2251647.json`, `runs/2251647/head_rr.parquet`, `head_pair_lcurve_f{050,075}_{s02,s34,all}_2251647.json` (65 s en 32 CPU) |
