# Juez de isómeros afinado con negativos duros (vía propia, 2026-12-01)

Pregunta: ¿afinar J512 con listas de señuelos duros (los que de verdad confunden) le enseña a separar la verdad de su
isómero líder en el tramo «verdad en 2–25»? Fase barata (< 6 h de cómputo) con cortes fijados antes de mirar nada.
Solo medición: nada de kernel, assets ni producción.

## Diseño y cortes (fijados ANTES de ver ningún resultado)

- **Listas duras** (~40k identidades de entrenamiento al azar, mismas exclusiones que J512,
  `data/artifacts/encoder_excl_v31.json`): verdad + hasta 24 señuelos de la ventana de masa (10 ppm):
  1. 12 isómeros de la misma fórmula con mayor Tanimoto Morgan a la verdad (sobre hasta 2,000 filas de la fórmula);
  2. 8 señuelos de un pool al azar de la ventana (48 filas, misma fórmula primero) que J512 puntúa más alto (por
     encima de la verdad o lo más cerca por debajo);
  3. 4 del resto del pool al azar (para no olvidar lo fácil).
  Pasos: `build_judge_data.py --hard-tani 12 --n-cand 61` (CPU, anota fragmentos) → `mine_judge_lists.py` (GPU,
  puntúa con J512 y se queda con 25).
- **Afinado:** desde los pesos de J512 (`--init-judge`), 3 épocas, lr 3e-5, warmup 200, 1 MI210. Se usa `best`
  (val_mrr sobre las listas duras de validación).
- **Corte A (pares):** pares verdad-contra-líder del tramo «verdad en 2–25» de las listas fuera de fold de ens4
  (`runs/2251291/oof_D.parquet`, definición de `base_model_sizing.py`), clases v31:c2p y v2h:c2, semillas 0–2. Pasa si
  el juez nuevo prefiere la verdad (puntuación estrictamente mayor) en **≥ 55 % de los pares de las dos clases
  juntas**. Se reporta también por clase, por cobertura ICEBERG (ambas SMILES con puntuación ICEBERG) y J512 original
  e ICEBERG en los mismos pares como referencia.
- **Corte B (cabeza):** `ice_judge` con el juez nuevo frente a `ice_only`, `reorder` 2 %, K = 10, mismas filas que
  `judge_in_head_2026-12-01.md`: pasa si Δ v3.2 ≥ +0.002 en s0–2.
- **s3–4 solo se lee si pasan A y B.** Si falla cualquiera: se cierra y no se abren variantes.

## Lo que se construyó

- Matiz previo: las listas de J512 (`runs/2248061/judge_data`) **no eran al azar puro**: `select_decoys` ya tomaba la
  mitad (11 de 23) de los señuelos de la misma fórmula más cercanos por Tanimoto, pero sobre una muestra al azar de
  300 filas de la fórmula. Lo nuevo aquí es: Tanimoto sobre hasta 2,000 filas (los más cercanos de verdad), señuelos
  minados por el propio J512 y la proporción (12 + 8 de 24 duros).
- Código (commit 4914136; tests 26 en verde, job 2251663; rojo en 2251645): `casmi/judge_data.py`
  (`select_decoys_tiered`, `mine_select`, códigos `TIER_*`), `scripts/build_judge_data.py --hard-tani` (por defecto
  0 = listas de siempre; con N guarda además `tier` y `same`), `scripts/mine_judge_lists.py`,
  `scripts/train_judge.py --init-judge` (`casmi/judge.py:init_from_judge`), `scripts/judge_pairs.py` (corte A).
- Listas duras: job 2251665 (CPU 64, 44 min): 40,000 identidades pedidas al azar fuera de la exclusión → **39,757
  listas** (37,781 train, 1,976 val), 40 shards, 345 MB. Minado: job 2251739 (MI210, 11 min) → 1 shard de 450 MB.
- **Composición real** de las listas finales (25 = verdad + 24): 11.9 Tanimoto, 8.0 minados, 4.1 al azar; 23.6
  señuelos de la misma fórmula (98.3 %). Señuelos con J512 ≥ verdad: Tanimoto 5.5 %, minados 3.0 %, al azar 0.2 %.
- **Exclusiones** (`judge_excl_check.py`, job 2251740, `judge_hard_excl_check.json`): de las verdades de las 8 clases
  del arnés (v2h y v3.1, s0–4) **0 %** está en las listas duras (ni train ni val) y 100 % en la exclusión.
- J512 en las listas duras de validación: MRR 0.775, top-1 0.643 (en sus propias listas de validación era 0.873);
  línea base de fragmentos sin entrenar: 0.593 (0.742 en las originales). Las listas son más duras, como se quería.

## Incidente de GPU (2026-12-01/02)

- El afinado en MI210 se colgó en la inicialización de HIP: job 2251742 (amdgpu-hpc-01) estuvo **6 h 32 min** sin
  pasar del primer `echo` (2 s de CPU) antes de que lo viera y cancelara; 2251745 (hpc-02) igual. El diagnóstico
  `jobs/casmi_judge_gpu_smoke.slurm` (jobs 2251747 en hpc-01, 2251749 en hpc-03) muestra que hasta `import torch`
  seguido de salir del intérprete se cuelga (timeout 124); en CPU torch funciona (jobs 2251748/2251750). El minado de
  las 23:40 en hpc-01 sí funcionó: algo cambió en los nodos GPU después.
- **amdgpu-hpc-01 y -02 quedaron `drained` («Kill task failed»)** por los procesos colgados; hpc-03 tuvo un
  NODE_FAIL. Hay que avisar a los administradores. No se reintentó más en GPU.
- El afinado se hizo en CPU (`jobs/casmi_train_judge_cpu.slurm`, 64 núcleos, fp32) con **2 épocas** (el diseño decía
  2–3) para caber en el presupuesto.

## Afinado (JHN = `runs/2251752/judge/best`)

Job 2251752 (CPU 64, fp32), `--init-judge runs/2248089/judge/best --lr 3e-5 --warmup 200 --dropout 0.2`, 2 épocas
pedidas (1,576 pasos). A 23 s por paso, la época 0 tardó 5.0 h y la 1 no cabía en el límite de 8 h: **se canceló
tras la época 0** (788 pasos, 37,781 listas vistas una vez; la LR iba por la mitad del coseno). Desviación del diseño:
1 época en lugar de 2–3.

| | val MRR | val top-1 | train CE |
|---|---|---|---|
| J512 en las listas duras de validación (job 2251739) | 0.7750 | 0.643 | — |
| JHN tras la época 0 | **0.7752** | 0.641 | 1.174 (paso 200: 1.169; 400: 1.171; 600: 1.172) |

**El afinado no aprendió nada medible:** val idéntico a J512 y CE de entrenamiento plano toda la época.

## Corte A (pares verdad-contra-líder, s0–2) — NO PASA

`scripts/judge_pairs.py` (jobs 2251666 pares, 2251789/2251790 puntuaciones, 2251794 medición;
`judge_hard_pairs_s02.json`). 388 pares (v31:c2p 217, v2h:c2 171), 31 % con ICEBERG en ambas SMILES. Proporción en
que el juez puntúa la verdad estrictamente por encima del líder; IC95 bootstrap por par.

| clase | cobertura ICEBERG | n | J512 | **JHN** | ICEBERG (ref.) |
|---|---|---|---|---|---|
| **las dos (corte)** | todas | 388 | 0.508 [0.459, 0.557] | **0.513 [0.466, 0.564]** | 0.683 (n 120) |
| las dos | sí | 120 | 0.517 | 0.517 | 0.683 [0.600, 0.767] |
| las dos | no | 268 | 0.504 | 0.511 | — |
| v31:c2p | todas | 217 | 0.530 | 0.516 | 0.667 (n 57) |
| v31:c2p | sí / no | 57 / 160 | 0.509 / 0.537 | 0.491 / 0.525 | 0.667 / — |
| v2h:c2 | todas | 171 | 0.480 | 0.509 | 0.698 (n 63) |
| v2h:c2 | sí / no | 63 / 108 | 0.524 / 0.454 | 0.540 / 0.491 | 0.698 / — |

JHN 0.513 < 0.55 (el IC ni siquiera alcanza 0.55 por arriba en el conjunto). Los dos jueces son una moneda en los
pares que importan; ICEBERG sigue en 0.68 donde cubre.

## Corte B (cabeza, s0–2) — NO PASA

Job 2251807 (`jobs/casmi_head_judge.slurm` con `JCOL=JHN`; puntuaciones de las filas de cabeza: jobs 2251791 v3.1,
2251792 v2h, 100 % finitas). `ice_only` reproduce la cabeza de 2251641 (umbral 1.295). `ice_judge` − `ice_only`,
`reorder` 2 %, s0–2, v3.2: **+0.0019 [+0.0006, +0.0033]** < +0.002 (J512 en el mismo diseño, 2251641: +0.0017
[+0.0002, +0.0031]; `ice_judge_rank` con JHN +0.0015). Por clase en s0–2: c2″ +0.015, c2′ +0.007, c2b +0.006, c2
popular +0.002 (IC cruza 0), c1 ≈ 0, c3 −0.001/−0.002: el mismo patrón que J512.

## s3–4

No se leyó, porque fallan A y B. Aviso: el log de 2251807 imprime en la misma tabla líneas s3–4 de cada conjunto
contra la lista sin cabeza y las vi al buscar el umbral; no se usaron ni se transcriben (los archivos
`head_pair_judge_*_s34_2251807.json` quedan sin abrir).

## Lectura

- Los negativos duros no cambian el juez: con 1 época sobre 37.8k listas duras la pérdida de entrenamiento no baja y
  el val no se mueve; en los pares reales (verdad contra líder isómero) JHN = J512 ≈ 0.51.
- No parece un problema de dificultad de las listas: J512 ya veía la mitad de señuelos por Tanimoto, y en las listas
  duras sólo el 3–5.5 % de los señuelos duros le gana a la verdad (top-1 0.64): las listas de entrenamiento siguen
  sin parecerse a los pares del arnés, donde la verdad está detrás del líder por construcción. La señal que separa
  esos pares (espectro simulado: ICEBERG 0.68) no está en las entradas del juez (anotación de fragmentos +
  huella Morgan).
- Lo no medido: 2–3 épocas (se hizo 1, por el cuelgue de las GPU y el coste en CPU); otras lr. Con CE plano y val
  idéntico no hay indicio de que más épocas cambien la conclusión, pero no está probado.

## Decisión

**Cerrada.** Fallan A (0.513 < 0.55) y B (+0.0019 < +0.002). No se abren variantes. Nada de kernel ni assets. El
código nuevo queda detrás de opciones (`--hard-tani`, `--init-judge`) y no cambia el comportamiento por defecto.

## Jobs

| job | qué |
|---|---|
| 2251645 / 2251663 | tests en rojo / en verde (26) |
| 2251665 | listas escalonadas (CPU, 44 min) |
| 2251740 | exclusiones de las listas duras |
| 2251739 | minado con J512 (MI210, 11 min) |
| 2251742, 2251745 | afinado en MI210: colgados en la inicialización de HIP (6 h 32 min y 7 min), cancelados |
| 2251747, 2251749 | diagnóstico GPU: `import torch` se cuelga al salir (hpc-01, hpc-03) |
| 2251752 | afinado en CPU (época 0, 5.0 h; cancelado antes de la época 1) |
| 2251666, 2251748/2251750, 2251789/2251790, 2251794 | corte A |
| 2251791/2251792, 2251807 | corte B |
