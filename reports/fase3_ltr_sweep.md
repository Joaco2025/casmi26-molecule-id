# Fase 3 — barrido del LTR, features de red test-test y ablación de `pop`

Fecha 2026-11-22. Dataset `data/artifacts/ltr_data_enc_2247113` (features de M2, leído in situ), variante de entrenamiento honest, OOF agrupado por identidad de la verdad y bootstrap por clúster (identidad, 2000 réplicas), igual que `scripts/train_ltr.py`. Código: commits 6575d52, e429323 y 31a5f62 (`train_ltr.py --params/--fold-unit molecules/--net`, `casmi/netfeat.py`, `scripts/ltr_sweep_net.py`, `scripts/ltr_sweep_summary.py`, `jobs/casmi_ltr_sweep*.slurm`). Resumen final: job 2247473, `reports/fase3_sweep/summary_2247473.json`. Los reportes por corrida (`reports/fase3_sweep/ltr_oof_<tag>[_rr].json`, 4.5 MB) no se versionan.

## Metodología

- **Folds por molécula** (`--fold-unit molecules`): `group_kfold` sobre moléculas agrupadas por identidad. Así cada molécula cae en el mismo fold en todas las corridas, sea cual sea K, y la comparación es pareada. La base **sw00** es M2 con estos folds: honest lb 0.4090, frente a 0.4105 con los folds por filas de la Fase 2. Esa diferencia de **~0.0015 sale solo de reasignar folds**: es la escala de ruido de este barrido.
- **Selección anidada:** se elige con el `mrr_lb_est` honest de los folds 0–3 (exigiendo c1 ≥ c1 de sw00 − 0.005 en esos mismos folds). El fold 4 (~20 % de las identidades) es el held-out, y la selección nunca mira su métrica. Fuga indirecta débil: las filas del fold 4 sí entrenaron los modelos que puntuaron los folds 0–3 (etiquetas, no puntuaciones).
- **c2 reponderado (`c2_rw`)**, a pedido del coordinador (`reports/diagnose_test_vs_harness.md`, b100c73). Las moléculas c2 con la verdad en el pool se post-estratifican por percentil de pop en la ventana × Tanimoto al vecino de librería hacia el estrato "COCONUT sin espectros". Se usan los mismos bins que `diagnose_test_vs_harness.reweight`, convertidos en pesos por molécula; las entradas son `report_molecules_job2247329.parquet` y `prior_samples_job2247301.parquet`. `lb_v3 = 0.14·c1 + 0.27·c2_rw` (c3 = 0 en el arnés). El IC de Δc2_rw es un bootstrap por clúster ponderado.
- **Recursos:** 30 configuraciones en paralelo (16 CPU c/u). Por el tope de CPU del grupo p082, el coordinador canceló 10: las 7 de K = 1000 (sw02, 12, 15, 18, 21, 24, 27) y sw25, sw26, sw28. **Quedan descartadas: no hay datos de K = 1000.** Cada corrida tarda ~23 min, de los cuales el entrenamiento OOF son ~40–90 s; el resto es el cálculo de rr (un solo hilo, `identity()`). Las corridas posteriores se lanzaron con 4 CPU.

## 1. Barrido de hiperparámetros (20 configuraciones; base sw00 = M2)

Columnas: c1/c2/c2b/lb son honest sobre todos los folds; "lb std" es la variante std; Δ son pareados contra sw00 con IC 95 % por clúster; "lb sel" son los folds 0–3; "Δlb ho" es el fold 4. Abreviaturas de parámetros: trunc = `lambdarank_truncation_level`, nl = `num_leaves`, mdl = `min_data_in_leaf`, lr = `learning_rate`, ff = `feature_fraction`, obj = `objective`. El resto de valores son los de M2 (K 500, nl 31, mdl 50, lr 0.05, trunc 30, ff 0.8). Ordenado por lb sel.

| tag | K | params | c1 | c2 | c2b | lb | lb std | lb sel | Δlb honest [IC] | Δlb std [IC] | Δc2b honest [IC] | Δlb ho (fold 4) [IC] | c2_rw honest | Δc2_rw honest [IC] | Δc2_rw std [IC] | c2_rw ho |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sw08 | 500 | trunc=60 | 0.9156 | 0.5999 | 0.5872 | 0.4107 | 0.4095 | 0.4065 | 0.0017 [-0.0009, 0.0045] | 0.0014 [-0.0015, 0.0043] | 0.0048 [-0.0008, 0.0106] | 0.0024 [-0.0022, 0.0075] | 0.552 | 0.0227 [0.005, 0.0434] | 0.0323 [0.0119, 0.0576] | 0.5633 |
| sw09 | 500 | ff=0.6 | 0.917 | 0.6011 | 0.5859 | 0.4104 | 0.4092 | 0.4063 | 0.0014 [-0.0016, 0.0042] | 0.0011 [-0.002, 0.004] | 0.0035 [-0.0027, 0.0102] | 0.0017 [-0.0017, 0.0057] | 0.5393 | 0.01 [-0.0047, 0.028] | 0.0124 [-0.0034, 0.0312] | 0.5068 |
| sw06 | 500 | mdl=200 | 0.9146 | 0.596 | 0.5867 | 0.4104 | 0.4092 | 0.4057 | 0.0014 [-0.0013, 0.0041] | 0.0011 [-0.0017, 0.0039] | 0.0043 [-0.0016, 0.0107] | 0.0034 [-0.002, 0.0095] | 0.5388 | 0.0096 [-0.0043, 0.0255] | 0.0161 [0.005, 0.031] | 0.5641 |
| sw22 | 500 | nl=127 mdl=20 lr=0.02 trunc=30 ff=0.6 | 0.9203 | 0.5866 | 0.5816 | 0.409 | 0.4084 | 0.4051 | -0 [-0.0028, 0.0028] | 0.0003 [-0.0025, 0.0032] | -0.0008 [-0.0068, 0.0052] | -0.0007 [-0.0051, 0.0043] | 0.5221 | -0.0072 [-0.0226, 0.0088] | 0.0059 [-0.0132, 0.0266] | 0.4546 |
| sw00 | 500 | (M2) | 0.9182 | 0.5885 | 0.5824 | 0.409 | 0.4081 | 0.4049 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0.5292 | 0 [0, 0] | 0 [0, 0] | 0.51 |
| sw16 | 500 | nl=63 mdl=50 lr=0.05 trunc=60 ff=0.8 | 0.9171 | 0.593 | 0.5832 | 0.4092 | 0.4084 | 0.4046 | 0.0002 [-0.0027, 0.0031] | 0.0002 [-0.0028, 0.0032] | 0.0008 [-0.0059, 0.0073] | 0.002 [-0.002, 0.0067] | 0.5385 | 0.0093 [-0.008, 0.0289] | 0.0174 [-0.0028, 0.04] | 0.4778 |
| sw14 | 500 | nl=127 mdl=200 lr=0.05 trunc=60 ff=0.6 | 0.9197 | 0.5892 | 0.5829 | 0.4095 | 0.409 | 0.4043 | 0.0005 [-0.0026, 0.0034] | 0.0009 [-0.0021, 0.0038] | 0.0005 [-0.0059, 0.007] | 0.0048 [-0.0014, 0.0113] | 0.5418 | 0.0126 [-0.0044, 0.0312] | 0.0262 [0.0056, 0.0511] | 0.5172 |
| sw05 | 500 | mdl=20 | 0.9137 | 0.5982 | 0.5835 | 0.4088 | 0.4077 | 0.4042 | -0.0002 [-0.0029, 0.0024] | -0.0004 [-0.0031, 0.0022] | 0.0011 [-0.0045, 0.007] | 0.0017 [-0.0035, 0.0073] | 0.5485 | 0.0193 [0.0022, 0.0396] | 0.0214 [0.0036, 0.0431] | 0.5692 |
| sw20 | 200 | nl=31 mdl=50 lr=0.05 trunc=60 ff=0.6 | 0.9169 | 0.5929 | 0.5795 | 0.4075 | 0.4068 | 0.4038 | -0.0015 [-0.0046, 0.0016] | -0.0014 [-0.0045, 0.0017] | -0.0028 [-0.0096, 0.0038] | -0.003 [-0.0094, 0.0026] | 0.5199 | -0.0093 [-0.0354, 0.0149] | -0.006 [-0.0329, 0.0183] | 0.5002 |
| sw01 | 200 |  | 0.9153 | 0.5934 | 0.58 | 0.4075 | 0.4065 | 0.4037 | -0.0015 [-0.0045, 0.0015] | -0.0017 [-0.0046, 0.0014] | -0.0024 [-0.009, 0.0044] | -0.0025 [-0.0082, 0.0032] | 0.5223 | -0.0069 [-0.0347, 0.0177] | -0.0064 [-0.0346, 0.0202] | 0.5111 |
| sw19 | 500 | nl=31 mdl=20 lr=0.02 trunc=60 ff=0.6 | 0.9179 | 0.5895 | 0.5803 | 0.408 | 0.4074 | 0.4035 | -0.001 [-0.0033, 0.0014] | -0.0007 [-0.0032, 0.0017] | -0.0021 [-0.0074, 0.0031] | 0.0007 [-0.004, 0.0054] | 0.5357 | 0.0065 [-0.0075, 0.0247] | 0.0078 [-0.009, 0.027] | 0.5495 |
| sw04 | 500 | nl=127 | 0.9172 | 0.5838 | 0.581 | 0.4082 | 0.4075 | 0.403 | -0.0008 [-0.0037, 0.0021] | -0.0006 [-0.0037, 0.0023] | -0.0014 [-0.0078, 0.0048] | 0.0034 [-0.0017, 0.0087] | 0.5167 | -0.0126 [-0.0364, 0.011] | -0.0033 [-0.0294, 0.0241] | 0.4692 |
| sw03 | 500 | nl=63 | 0.9136 | 0.5961 | 0.5824 | 0.4083 | 0.4072 | 0.403 | -0.0007 [-0.0039, 0.0023] | -0.0009 [-0.0041, 0.0021] | -0 [-0.0062, 0.0062] | 0.0037 [-0.0015, 0.01] | 0.5367 | 0.0075 [-0.0086, 0.0261] | 0.0145 [-0.0034, 0.0347] | 0.523 |
| sw29 | 200 | nl=63 mdl=200 lr=0.05 trunc=30 ff=0.6 | 0.9177 | 0.5783 | 0.5786 | 0.4072 | 0.4065 | 0.4029 | -0.0018 [-0.0047, 0.0013] | -0.0016 [-0.0046, 0.0015] | -0.0038 [-0.0109, 0.0028] | -0.0011 [-0.0048, 0.0032] | 0.4986 | -0.0306 [-0.0563, -0.0094] | -0.0225 [-0.0497, 0.0016] | 0.44 |
| sw17 | 200 | nl=127 mdl=200 lr=0.02 trunc=30 ff=0.8 | 0.9151 | 0.5879 | 0.5779 | 0.4065 | 0.4058 | 0.4028 | -0.0025 [-0.0059, 0.0009] | -0.0023 [-0.0058, 0.001] | -0.0045 [-0.012, 0.0028] | -0.004 [-0.0088, 0.0003] | 0.5066 | -0.0227 [-0.052, 0.003] | -0.0144 [-0.0459, 0.0148] | 0.4845 |
| sw11 | 500 | nl=63 mdl=200 lr=0.02 trunc=60 ff=0.6 | 0.9199 | 0.5845 | 0.5791 | 0.4078 | 0.4068 | 0.4025 | -0.0012 [-0.0039, 0.0015] | -0.0013 [-0.0041, 0.0014] | -0.0033 [-0.0089, 0.0022] | 0.0033 [-0.0006, 0.0079] | 0.5325 | 0.0032 [-0.011, 0.0213] | 0.0155 [-0.0031, 0.0371] | 0.5081 |
| sw07 | 500 | lr=0.02 | 0.916 | 0.5789 | 0.5798 | 0.4075 | 0.4066 | 0.4023 | -0.0015 [-0.0051, 0.0017] | -0.0015 [-0.0049, 0.0018] | -0.0026 [-0.0092, 0.0039] | 0.0026 [-0.002, 0.0078] | 0.5271 | -0.0021 [-0.0248, 0.0202] | 0.0023 [-0.0204, 0.0262] | 0.5525 |
| sw13 | 200 | nl=63 mdl=20 lr=0.02 trunc=60 ff=0.8 | 0.9151 | 0.5906 | 0.5758 | 0.4055 | 0.4047 | 0.4011 | -0.0035 [-0.0064, -0.0005] | -0.0034 [-0.0063, -0.0003] | -0.0066 [-0.0134, -0.0002] | -0.0024 [-0.0059, 0.0011] | 0.5093 | -0.0199 [-0.0502, 0.0062] | -0.0188 [-0.0489, 0.0079] | 0.4801 |
| sw23 | 500 | obj=rank_xendcg nl=63 mdl=200 lr=0.02 ff=0.6 | 0.9183 | 0.5128 | 0.5427 | 0.3911 | 0.3913 | 0.3866 | -0.0178 [-0.0226, -0.0131] | -0.0169 [-0.0216, -0.0121] | -0.0397 [-0.0494, -0.0295] | -0.016 [-0.0253, -0.0066] | 0.4146 | -0.1146 [-0.1616, -0.0743] | -0.0882 [-0.1347, -0.0469] | 0.4257 |
| sw10 | 500 | obj=rank_xendcg | 0.9187 | 0.5188 | 0.5348 | 0.3877 | 0.3877 | 0.3827 | -0.0213 [-0.0264, -0.0164] | -0.0205 [-0.0255, -0.0154] | -0.0476 [-0.0579, -0.0369] | -0.018 [-0.0276, -0.0084] | 0.4272 | -0.1021 [-0.1448, -0.0644] | -0.0772 [-0.1199, -0.0391] | 0.4459 |

Lectura:
- **Todo el barrido de lambdarank cabe en ±0.002 de lb**, que es la escala del ruido (~0.0015, ver Metodología). Ninguna configuración supera a M2 en lb o c2b honest con IC lo > 0. Ni K = 200 ni los árboles más grandes ni lr 0.02 ayudan. K = 200 empeora levemente (sw13: Δlb −0.0035, IC < 0).
- **`rank_xendcg` es claramente peor** (Δlb −0.018/−0.021, Δc2b ≈ −0.04/−0.05, Δc2_rw ≈ −0.10, todos con IC < 0).
- **`lambdarank_truncation_level=60` (sw08) es el único cambio con señal consistente.** Es la mejor por lb sel; en el fold held-out da Δlb +0.0024 [−0.0022, +0.0075] y Δc2b +0.0073 [−0.0016, +0.0188]. Sobre todos los folds, Δc2_rw es **+0.023 [+0.005, +0.043] honest y +0.032 [+0.012, +0.058] std** (c2_rw held-out 0.563 frente a 0.510).
- **Optimismo de selección, visible:** elegir por `lb_v3` de los folds 0–3 escoge **sw16**, pero en el fold 4 su c2_rw cae a 0.478 frente a 0.510 de la base (lb_v3 held-out 0.258 frente a 0.267). sw08 aguanta en el held-out (c2_rw 0.563, lb_v3 0.280). Con ~170 moléculas c2 por fold, `c2_rw` por fold es muy ruidoso. Por eso la selección final usa lb anidado y exige que c2_rw no empeore.

## 2. Features de red test-test (`casmi/netfeat.py`) y ablación de `pop`

**Red:** dos moléculas del mismo conjunto de consulta (un holdout por semilla, que simula un test) son vecinas si el mejor par de espectros del mismo modo tiene coseno modificado ≥ 0.6 con ≥ 4 picos emparejados. Se usa `casmi.spectra._modified_cosine` sobre `clean_peaks`. Por candidato:
- `net_n`, `net_mcos_max`;
- `net_t1_max` / `net_t3_max`: Tanimoto máximo al top-1 / top-3 del orden de la regla de cada vecino (`first` + frame, como `assemble`);
- `net_vote` = Σ mcos·T(top-1);
- `net_conf_t1` = máx lib_cos del vecino × T(top-1);
- `net_t1_max_rel`, `net_vote_rel`.

No usa etiquetas. La API para la inferencia es `query_set_features(queries, {mid: (first, frame)})`, la misma función que construye el dataset (`scripts/ltr_sweep_net.py`, job 2247373). **No** está conectada a `infer.py`.

Estadísticas por semilla (845 moléculas, ~2270 espectros):
- moléculas con al menos un vecino: 434–453 (52 %); 1.7–1.9 vecinos de media;
- pares vecinos con la misma identidad de verdad: **0**, así que el control `--drop-same-ident` no hizo falta;
- el top-1 de algún vecino es la verdad de la consulta en **solo 3–7 moléculas por semilla (< 1 %)**: hay poca señal directa.

**Tiempo de ejecución** (8 CPU): la red cuesta 0.5–1.7 s por conjunto de 845 moléculas. Las features más el corte de frames del dataset cuestan **150–265 s por 1000 moléculas**, dominados por `identity()` (canonicalización con tautómeros) del top-3 de cada vecino; la caché de `identity` lo acelera semilla a semilla. Para el test oculto (~400 moléculas) son ~1–2 min dentro del presupuesto de 9 h. La inferencia ya calcula esas identidades en `assemble`, así que se podrían reutilizar.

Ablaciones: sin pop = `-pop,-log_nsid,-log_npmid,-pop_rel`; "npr" quita además `rule_score` y `rule_rank`, que contienen pop (`rule_score = pop + 2·lib + 100·analog`). Todas con K 500 y Δ contra sw00.

| tag | config | c1 | c2 | c2b | lb | lb std | Δlb honest [IC] | Δc2b honest [IC] | c2_rw honest | Δc2_rw honest [IC] | c2_rw std | Δc2_rw std [IC] | lb_v3 honest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sw00 | M2 | 0.9182 | 0.5885 | 0.5824 | 0.409 | 0.4081 | 0 [0, 0] | 0 [0, 0] | 0.5292 | 0 [0, 0] | 0.5142 | 0 [0, 0] | 0.2715 |
| sw00net | M2 + net | 0.9111 | 0.5926 | 0.5797 | 0.4067 | 0.4059 | -0.0023 [-0.0053, 0.0005] | -0.0027 [-0.0083, 0.003] | 0.5499 | 0.0207 [0.0055, 0.0407] | 0.5355 | 0.0213 [0.0059, 0.0414] | 0.276 |
| sw00np | M2 sin pop | 0.9101 | 0.5711 | 0.5511 | 0.3936 | 0.3927 | -0.0154 [-0.0201, -0.011] | -0.0313 [-0.0405, -0.022] | 0.5379 | 0.0086 [-0.0177, 0.0361] | 0.5324 | 0.0183 [-0.0089, 0.0459] | 0.2726 |
| sw08 | trunc 60 | 0.9156 | 0.5999 | 0.5872 | 0.4107 | 0.4095 | 0.0017 [-0.0009, 0.0045] | 0.0048 [-0.0008, 0.0106] | 0.552 | 0.0227 [0.005, 0.0434] | 0.5464 | 0.0323 [0.0119, 0.0576] | 0.2772 |
| sw08net | trunc 60 + net | 0.9132 | 0.5954 | 0.5847 | 0.4092 | 0.4085 | 0.0002 [-0.0027, 0.003] | 0.0023 [-0.0034, 0.008] | 0.5471 | 0.0179 [-0.0008, 0.0401] | 0.5293 | 0.0151 [-0.0065, 0.0398] | 0.2756 |
| sw08np | trunc 60 sin pop | 0.9094 | 0.5706 | 0.5548 | 0.3952 | 0.3939 | -0.0138 [-0.0186, -0.0094] | -0.0275 [-0.0368, -0.0182] | 0.5424 | 0.0131 [-0.0165, 0.0432] | 0.5371 | 0.0229 [-0.0058, 0.0526] | 0.2737 |
| sw08npnet | trunc 60 sin pop + net | 0.9056 | 0.5739 | 0.5551 | 0.3947 | 0.3936 | -0.0143 [-0.0193, -0.0099] | -0.0273 [-0.0373, -0.0182] | 0.5358 | 0.0065 [-0.0185, 0.0318] | 0.5332 | 0.019 [-0.0069, 0.0448] | 0.2714 |
| sw08npr | trunc 60 sin pop ni regla | 0.905 | 0.5196 | 0.5472 | 0.391 | 0.3903 | -0.018 [-0.023, -0.0133] | -0.0352 [-0.0453, -0.0257] | 0.5455 | 0.0162 [-0.0094, 0.0422] | 0.5459 | 0.0318 [0.0034, 0.0615] | 0.274 |

Lectura:
- **M2 + net:** Δlb −0.0023 [−0.0053, +0.0005] y c1 baja 0.007 (0.918 → 0.911). En cambio **Δc2_rw es +0.021 [+0.006, +0.041] honest y +0.021 [+0.006, +0.041] std**: la red ayuda algo en las verdades c2 poco populares y daña la clase 1. Sobre sw08 no suma (sw08net: Δc2_rw +0.018, IC incluye 0; lb 0.4092 < 0.4107). **Veredicto: la red no mejora el criterio de decisión (lb/c2b); no se adopta.** Si se retoma, probarla como feature condicionada (solo sin match de librería, `lib_cos` bajo) o con el orden LTR de los vecinos en lugar del de la regla.
- **Sin pop:** el lb honest cae 0.014–0.015 (c2b −0.03, c2 −0.017, c1 −0.008), pero **c2_rw no baja** (honest +0.009/+0.013, std +0.018/+0.023; IC incluye 0). Lo que se pierde está en el c2/c2b "popular" del arnés; en el estrato que se parece a la clase 2 real, los modelos sin pop aguantan igual o un poco mejor. Sin pop ni regla (sw08npr): c2 cae a 0.520, pero c2_rw se mantiene (honest 0.546) y std sube +0.032 [+0.003, +0.062]. El modelo depende menos de pop y más de `nb_tani_max`, `analog_rel` y `enc_cos_rel` (ranking de gain).
- **`in_coconut` sigue en el top-3 de gain en todas las variantes sin pop.** Es el atajo del arnés (pregunta abierta b de la Fase 2), y se debe vigilar junto con pop.

## 3. Recomendación

1. **No se guarda modelo nuevo.** Ninguna configuración supera a M2 con IC lo > 0 en c2b ni en `mrr_lb_est` honest (criterio del brief). La mejor, sw08 (trunc 60), da Δlb +0.0017 [−0.0009, +0.0045] y Δc2b +0.0048 [−0.0008, +0.0106]. `data/artifacts/ltr_<tag>/` no se creó.
2. **Candidato para la próxima iteración: `lambdarank_truncation_level=60`.** Es neutro en lb (IC alrededor de 0), +0.023/+0.032 en c2_rw con IC > 0 en ambas variantes, y se sostiene en el fold held-out. Si el coordinador adopta `lb_v3`/c2_rw como criterio (el diagnóstico apunta a eso), sw08 es el reemplazo natural de M2: `TAG=... PARAMS=lambdarank_truncation_level=60 FINAL=data/artifacts/ltr_<tag> sbatch -c 4 jobs/casmi_ltr_sweep.slurm`.
3. **El techo de hiperparámetros está agotado** (±0.002). Las ganancias tendrán que venir de señales nuevas (encoder, isómeros, clase 3), no de LightGBM. `rank_xendcg` queda descartado.
4. **Pop:** dado el diagnóstico, conviene un modelo sin pop (sw08np o sw08npr) como segunda opción final o como control. Pierde 0.015 de `mrr_lb_est` local (que sobrepondera c2b popular) sin perder nada en c2_rw. Antes de decidir, falta un holdout c2' "sin espectros" (diagnóstico §6.2), porque c2_rw con ~1000 moléculas c2 tiene IC de ±0.02–0.03.
5. **Red test-test:** el código queda listo y probado (`query_set_features`, 150–265 s por 1000 moléculas), pero no se conecta a `infer.py`: no mejora el criterio y daña c1.

## Jobs

- Tests: RED 2247249 y 2247328; GREEN 2247262, 2247332 y 2247358; suite completa 2247267 (284 passed). El RED de los tests de reponderación (2247356) no recolectó tests por un error de comillas en `TESTS`.
- Barrido: 2247268–2247297 (10 cancelados por el coordinador, ver Metodología).
- Red: 2247373 (`runs/2247373/net`, 41 MB). El 2247266 lo cancelé yo para acelerar `top_fps`.
- Ablaciones y red en el LTR: 2247381–2247383 y 2247392–2247394.
- Resúmenes: 2247376 (barrido) y 2247473 (final).
