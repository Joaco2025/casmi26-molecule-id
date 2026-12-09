# Candidato «gemelos de identidad M2»: fusión de evidencia en la inferencia real (2026-11-29)

Sigue a `identity_audit_2026-11-29.md` (job 2250992). Allí se midió, fuera de fold, que dar a cada identidad de la
métrica el máximo de la evidencia de sus gemelos tautoméricos antes del ranker mejora c2 popular. Aquí esa fusión
entra en la tubería de inferencia, detrás de un interruptor por modelo, y se construye el modelo candidato.
**Nada se subió a Kaggle.**

## Qué cambió

- **`casmi/twins.py` (nuevo).**
  - `merge_twins` es la definición de la auditoría, copiada tal cual. Un test comprueba que da lo mismo que
    `scripts/identity_audit.py` sobre tablas aleatorias con NaN y máscaras.
  - Cada fila de un grupo (misma identidad de la métrica) toma el máximo del grupo de `lib_cos`, `lib_matched`,
    `in_pool`, `pop`, `log_nsid`, `log_npmid` e `in_coconut`.
  - Las columnas derivadas se recalculan después de la fusión, igual que en los exports del entrenamiento:
    `pop_rel` y `lib_cos_rel` se desplazan con el mismo delta, y `rule_score` con `pop + 2·lib_cos`. Una fila cuyo
    valor viejo era NaN (generada, sin `pop`) toma el valor nuevo y deja sus derivadas como estaban.
  - `merge_molecule(df, cfg)` hace la fusión para una molécula. Modo `M2`: todas las filas, generadas incluidas.
    Modo `M1`: solo filas no generadas.
  - `read_twins_config(dir)` lee `twins.json`. Si el archivo falta, no se puede leer o trae un modo desconocido,
    devuelve `None` y no hay fusión.
- **Prefiltro barato y exacto (`skeleton_key`, `twin_identities`).**
  - La identidad de la métrica (canonización tautomérica) es cara. Con identidad en las ~1,000 filas de cada
    molécula, la inferencia tardaba **+33 %**.
  - Dos SMILES con la misma identidad tienen el mismo esqueleto de átomos pesados: la canonización solo mueve H y
    órdenes de enlace, y el estereo se quita. El esqueleto se calcula con enlaces simples y sin aromaticidad, carga,
    isótopo, H ni estereo.
  - Por eso la identidad solo se calcula para las filas cuyo esqueleto se repite en la lista. Un test comprueba que el
    resultado es igual al de calcularla en todas; la submission visible sale idéntica byte a byte (ver Tiempo).
  - `{"prefilter": false}` en `twins.json` vuelve al cálculo completo.
- **`casmi/gen_rank.py`.**
  - `score_order` aplica la fusión después de la etapa de fragmentos. Así el top 100 de la primera etapa
    (`topn_ranker`), que decide qué filas reciben fragmentos, se elige sobre las filas sin fusionar, como en los
    exports con que se entrenó; solo el ranker final ve la evidencia fusionada.
  - Si la fusión falla, se registra un WARNING y se puntúan las filas sin fusionar.
  - `load_gen_model` lee `twins.json`.
- **`kaggle/inference/infer.py`** (es el mismo archivo que `kaggle/inference_gpu/infer.py`, por enlace simbólico).
  - `attach_frag` lee `twins.json`.
  - El log añade `; twins merge: M2` (o `off`) a la línea `candidate selection: ...; prior: {...}`.
- **Sin `twins.json` el comportamiento no cambia**, con test. Con el modelo de producción, dos corridas dieron
  submissions idénticas (2251017 y 2251044).
- **Herramientas nuevas:**
  - `scripts/check_twins_parity.py` + `jobs/casmi_twins_parity.slurm`: paridad.
  - `jobs/kaggle_gpu_assets_clean.slurm`: preparación de los assets desde un worktree limpio (ver Avisos).
  - Variable `INFER` en `jobs/casmi_infer_timing_gen.slurm`.

## Paridad: inferencia real contra los exports fusionados de la auditoría

`check_twins_parity.py` corre la función real (`rank_molecule_gen` → `score_order` con la fusión). Captura la tabla
que puntúa el ranker final y la compara, feature por feature (las 56 del modelo), con
`runs/2250992/merged/M2_{v2h,v31}`, emparejando filas por `(smiles, rule_rank)`. También compara la tabla previa a
la fusión con los exports originales.

La muestra: por familia, 150 moléculas a las que la fusión les cambió algo en el export y 50 al azar, 400 en total.

| job | identidad | moléculas con las mismas filas | valores distintos (fusionado contra export fusionado) | sin fusionar contra original |
|---|---|---|---|---|
| 2251031 | todas las filas | 355 / 400 (344,281 filas) | **0** | 0 |
| 2251045 | con prefiltro (lo que se entrega) | 356 / 400 (345,281 filas) | **0** | 0 |

- **Cuánto actúa la fusión:** cambió algo en 300 de las 400 moléculas, que son justo las 300 elegidas por tener
  gemelos.
- **Las 44–45 moléculas con otras filas:** la generación de candidatos tiene un tope de 5 s por molécula, así que
  produjo otros generados que en el export. Sus únicas diferencias están en las features de fragmentos (`fs_*`): el
  top 100 cambia cuando cambian los generados.
- **Esas diferencias no vienen de la fusión:** los conteos son idénticos fusionando y sin fusionar
  (`merged_other_rows == unmerged_other_rows`), y en las columnas que se fusionan hay 0 diferencias. Ya existían en la
  tubería y dependen de la máquina.
- **Errores:** ninguno.
- **Archivos:** `reports/lessons/twins_parity_2251045.json` / `.csv`, y `_2251031`.

## Modelo final

- **Directorio:** `data/artifacts/ltr_gen_sel_v4_mix_r500_pfxnone_twinsM2`.
- **Entrenamiento:** `scripts/train_ltr_from_exports.py` (job 2251011), igual que producción (job 2248856):
  - datos: `--topn v2h=runs/2250992/merged/M2_v2h v31=runs/2250992/merged/M2_v31`;
  - mismas 8 clases, 500 rondas, semilla 0;
  - mismas 7,688,136 filas y 8,450 moléculas que producción; 56 features; 500 árboles.
- **`--like`:** se usó `ltr_gen_sel_v1_pop_top100`, el mismo que usó producción, y no el directorio de producción.
  `link_companions` habría enlazado el `train_from_exports.json` de producción y el script lo habría reescrito a
  través del enlace duro.
- **Diferencias con `ltr_gen_sel_v2_mix_r500_pfxnone`:**
  - `model.txt`: nuevo.
  - `features.json`: igual salvo `commit`.
  - `train_from_exports.json`: solo cambian las rutas `topn`.
  - **`twins.json` (nuevo)**: `{"merge": "M2", ...}`.
- **Idénticos byte a byte:** `prior.json` (`{"prefix": "none"}`), `select.json`, `frag.json`, `gen.json` y
  `topn_ranker/*` (features, model, gen, select).

## Fuera de fold (ya medido en la auditoría; mismo código que el modelo final)

Fuente: `runs/2250992/ltr_M2.json`, de `scripts/ltr_union_cv.py`. Son 500 rondas, con pliegues por identidad de la
verdad, pareado contra la base `ltr_base.json`: misma configuración sin fusión, que reproduce la referencia con Δ = 0.

| clase | n | MRR M2 | Δ [IC95] |
|---|---|---|---|
| v2h:c1 | 1,225 | 0.9366 | +0.0068 [−0.0002, +0.0148] |
| **v2h:c2 (popular)** | 1,000 | 0.6928 | **+0.0122 [+0.0027, +0.0226]** |
| v2h:c2b | 1,000 | 0.7913 | +0.0019 [−0.0055, +0.0097] |
| v2h:c3 | 1,000 | 0.1024 | +0.0014 [−0.0034, +0.0065] |
| v31:c1 | 1,225 | 0.9304 | +0.0014 [−0.0080, +0.0106] |
| v31:c2′ (c2p) | 1,000 | 0.5426 | +0.0071 [−0.0057, +0.0189] |
| v31:c2″ (c2q) | 1,000 | 0.6124 | −0.0004 [−0.0090, +0.0074] |
| v31:c3 | 1,000 | 0.1337 | +0.0030 [−0.0018, +0.0078] |

- **Ponderado v3.2:** ≈ +0.004.
- **Regla de envío:** c2 popular tiene IC > 0; ni c1 ni c2 popular tienen IC < 0.
- **Prefiltro:** como da la misma fusión que la identidad completa (test, paridad y submission idéntica), no hace
  falta volver a medir su efecto fuera de fold.

## Tiempo

`infer.py --local` sobre los 400 del test visible, con 4 CPU, en el mismo nodo (amdcpu-hpc-09) y a la vez que producción.

| corrida | segundos | frente a producción |
|---|---|---|
| producción (2251017 / 2251044) | 609 / 602 | — |
| twinsM2, identidad en todas las filas (2251016) | 809 | **+33 %**: pasa el tope del +25 % |
| **twinsM2 con prefiltro (2251043)** | **630** | **+4.7 %** |
| twinsM2 con prefiltro, código del worktree limpio de los assets (2251064) | 620 | +3 % (submission idéntica a la de 2251043) |

- **Prefiltro frente a identidad completa:** la submission de 2251043 es idéntica byte a byte a la de 2251016.
- **Logs:** `twins merge: M2`, `prior: {'prefix': 'none'}`, `submission valid`, 0 WARNING.
- **Proyección a Kaggle:** el ranker del 0.353 tardó 2,365 s en las visibles del kernel GPU (v3). Con +5 % serían
  ≈ 2,480 s, más los ~770 s de ICEBERG.
- **Test oculto:** el ranker cabe con margen. La regla de `verify_candidate`, yuca × 9, da ≈ 5,700 s para 400
  moléculas.
- **Rank 1 frente a producción:** cambia en 79 de 400 moléculas del visible, comparando cadenas SMILES; parte puede
  ser el mismo compuesto escrito como otro tautómero. No es una medida de calidad: el reentrenamiento cambia los
  casi-empates.

## Verificación (`scripts/verify_candidate.py`, sin log del kernel)

Job 2251070, reporte `reports/verify/v2026-11-30-gpu-fase3g-ice-twinsM2.md`. Corrió con `--repo` en el worktree
limpio, para que la paridad de código se compare con el commit de los assets y no con el working tree compartido.

- **Veredicto: NO LISTO**, por una sola razón: `registered` está en ❌ porque falta la fila en `lb_log`, y esta
  sesión no puede escribir ahí. `kernel_log` sigue ⏳.
- **El resto está en ✅:**
  - tests: 661 passed;
  - code_parity y model_parity: 12 archivos;
  - local_inference: `submission valid`, 400 filas, 0 WARNING;
  - prior_parity;
  - timing: 620 s × 9 = 5,580 s, con tope de 25,920 s;
  - motive: frente a `v2026-11-27-gpu-fase3g-ice` (0.353), v2h:c2 +0.012 [+0.003, +0.023], y las guardas c1 sin IC < 0;
  - not_repeated y reserve.
- **Para pasar a LISTO PARA ENVIAR:** la sesión de envíos anota la fila en `lb_log`, corre el kernel y vuelve a pasar
  verify con `--kernel-log`.

## Traspaso a la sesión de envíos

> **Retenido (2026-11-30):** no enviar. En el test visible el MRR baja con IC < 0; ver «Cambios de rank 1». El
> traspaso de abajo queda solo como referencia.

- **Assets:** `kaggle/assets/v2026-11-30-gpu-fase3g-ice-twinsM2`.
  - Preparados por `jobs/kaggle_gpu_assets_clean.slurm` (job 2251061) desde un worktree limpio en el commit
    `1168657`. Ahí corrió la suite completa: **661 passed, 1 xfailed**.
  - Su `dataset-metadata.json` apunta a `jqnx25/casmi26-gpu-assets`. Frente al 0.353 solo cambian `ltr_gen/` (tabla
    del modelo) y `code/`. `library`, `analogs`, `ltr`, `ltr_enc`, `encoder`, `pylib` y `candidates.parquet` son
    idénticos a fase3g.
  - Si se quiere conservar intacto el dataset del 0.353, conviene subir este como dataset nuevo (otro `id`), no como
    versión.
- **Modelo:** `data/artifacts/ltr_gen_sel_v4_mix_r500_pfxnone_twinsM2`, idéntico a `assets/ltr_gen`.
- **Kernel:** `kaggle/inference_gpu` (`jqnx25/casmi26-gpu-infer`).
  - **Hay que volver a empujarlo:** su `infer.py` cambió, porque ahora lee `twins.json` y lo imprime.
  - **Con el `infer.py` viejo el interruptor queda apagado sin aviso**, y el modelo puntuaría evidencia sin fusionar.
- **Datasets:**
  - Se versiona o crea solo `casmi26-gpu-assets` (o el nuevo).
  - `casmi26-iceberg-msg` y `casmi26-py312-cu124-wheels` no cambian.
- **Qué revisar en el log del kernel:**
  - `ranker=ltr_gen`;
  - `candidate selection: (500, 800, True); judge stage: off; prior: {'prefix': 'none'}; twins merge: M2`;
  - `frag=top100`;
  - `submission valid` dos veces (ranker e ICEBERG), `changed_top1=0` y sin `WARNING fallback`;
  - ningún `twins merge failed`;
  - tiempo del ranker ≈ 0.353 + 5 % (≈ 2,400–2,500 s en las visibles).
- **Score público esperado:** ≈ 0.353 + 0.004 = **0.357**. El ruido del LB tiene sd ≈ 0.02 por Δ pareada, así que el
  resultado no confirma ni refuta la ganancia; es una corrección de datos con c2 popular IC > 0 fuera de fold.
- **No se anotó nada en `reports/lb_log.md`.**

## Cambios de rank 1 (revisión pedida por el coordinador, 2026-11-30)

**Conclusión: con la regla del coordinador, este candidato no se envía.** En el test visible el MRR baja con IC < 0.

- **De dónde viene la caída:** del reentrenamiento del ranker sobre los exports fusionados, no de la fusión en la
  inferencia.
- **Por qué no se puede descartar como ruido:** la caída del modelo M2 (−0.022 y −0.034 en dos semillas) es mayor que
  el ruido entre semillas del entrenamiento de producción (−0.016), así que no se puede atribuir solo al azar.

### Cómo se midió

- **Herramienta:** `scripts/rank1_changes.py`, en worktrees limpios con `jobs/casmi_clean_py.slurm`.
- **Comparación por identidad de la métrica** (`casmi.metric.identity`), no por cadena SMILES.
- **Verdades del visible:** `runs/diagnose_test_vs_harness/visible_test_labels.parquet`. Las 400 moléculas visibles
  son copias byte a byte de filas de enveda-180 (`diagnose_test_vs_harness.py describe`). La verdad solo sirve para
  puntuar los archivos; no entra en ningún ranker.
- **Corridas:** todas con el mismo código (commit 1168657), en el mismo nodo (amdcpu-hpc-09) y a 4 CPU.
  - P0 = 2251075 (idéntica byte a byte a 2251044) y N1 = 2251078 (idéntica byte a byte a 2251064).
  - Las diagnósticas usan directorios nuevos hechos con enlaces duros: `ltr_gen_sel_v2_mix_r500_pfxnone_diagtwinsM2`
    (producción + `twins.json`) y `ltr_gen_sel_v4_mix_r500_pfxnone_twinsM2_diagoff` (el modelo nuevo sin `twins.json`).
- **Reportes:** `reports/lessons/rank1_visible_2251075-78_v2.json` y `rank1_visible_seed1_2251095-96.json`.

### Tabla 2×2 en el visible (400 moléculas), contra producción P0

| corrida | modelo | fusión en inferencia | rank 1 distinto (identidad) | top 25 distinto (conjunto) | MRR@25 | Δ MRR [IC95] | hit@1 | verdad fuera del top 25 |
|---|---|---|---|---|---|---|---|---|
| P0 2251075 | producción (semilla 0) | no | — | — | 0.0807 | — | 0.010 | 134 |
| P1 2251076 | producción | **sí** | **1** | 3 | 0.0784 | −0.0023 [−0.0061, −0.0001] | 0.0075 | 136 |
| N0 2251077 | M2 (semilla 0) | no | 77 | 396 | 0.0607 | −0.0199 [−0.0247, −0.0153] | 0.010 | 192 |
| **N1 2251078** | **M2 (candidato)** | **sí** | **78** | 396 | **0.0588** | **−0.0218 [−0.0279, −0.0165]** | 0.0075 | 193 |
| control 2251095 | producción reentrenada, semilla 1 | no | 54 | 383 | 0.0652 | −0.0155 [−0.0202, −0.0113] | 0.010 | 163 |
| control 2251096 | M2, semilla 1 | sí | 79 | 398 | 0.0467 | −0.0339 [−0.0406, −0.0280] | 0.0075 | 233 |

### Lectura del 79

- **No es escritura de tautómeros.** Por identidad cambian 78 líderes, casi igual que los 79 por cadena SMILES.
- **La fusión en la inferencia casi no mueve nada.** Con producción y la fusión encendida (P1) cambia 1 líder de 400:
  un acierto que pasa a fallo, en una molécula con gemelos en la cabeza.
- **Casi todo el movimiento es del modelo reentrenado.** N0 (modelo nuevo, fusión apagada) cambia 77 líderes. De los
  78 de N1:
  - 67 no tienen ningún gemelo entre sus 60 primeras filas (volcado de `gen_rank.DUMP_DIR`);
  - 11 sí tienen gemelos, pero solo en 1 el líder viejo o el nuevo pertenece a un grupo de gemelos.
- **Movimiento del líder de producción en la lista nueva:** |Δ rango| medio 0.35. Está en la misma posición en 322 de
  400, baja 1 puesto en 49 y sale del top 25 en 1.
- **Desglose de los líderes que cambian (N1 contra P0):** 77 fallo → fallo, 1 acierto → fallo, 0 fallo → acierto.
  Visto así, los cambios de rank 1 no cuestan aciertos: en el visible casi nunca hay acierto en rank 1 (hit@1 = 0.01).

### Lo que sí preocupa: la verdad sale del top 25

- **El tamaño del efecto:** con el modelo M2, en 58–59 moléculas más la verdad sale del top 25 (134 → 192–193).
- **Comparado con el ruido:** solo reentrenar producción con otra semilla ya mueve 54 líderes y saca 29 verdades
  (−0.016). Pero las dos semillas M2 quedan por debajo de las dos sin fusión: 0.059 / 0.047 frente a 0.081 / 0.065.
  Son ≈ −0.02 de efecto M2, por encima de la dispersión entre semillas (≈ 0.015).
- **Resultado:** en el visible el MRR baja con IC < 0 (−0.022 [−0.028, −0.017]).

### Matiz, sin cambiar la decisión

- **El visible no se parece al test oculto:** es un placeholder de química sintética tipo drug-like de enveda-180
  (`reports/diagnose_test_vs_harness.md`). Su MRR es muy bajo para todos los modelos (0.05–0.08, hit@1 1 %).
- **Esa bajada no aparece en c2″ fuera de fold** (c2″ = c2q, la clase del arnés más parecida: estructuras sintéticas
  de enveda-180): −0.0004 [−0.009, +0.007].
- **Hipótesis sin comprobar:** el entrenamiento fusionado vuelve más raras las verdades «solo de librería sin
  gemelo», y el modelo aprende a castigarlas.

### Arnés v3.1 semilla 0 por la función real (jobs 2251079 / 2251080; en muestra para los dos modelos)

| clase | n | rank 1 distinto | top 25 distinto | MRR producción | MRR M2 |
|---|---|---|---|---|---|
| c1 | 245 | 0 % | 100 % | 1.000 | 1.000 |
| c2′ | 200 | 14 % | 98 % | 0.736 | 0.763 |
| c2″ | 200 | 13 % | 99.5 % | 0.662 | 0.678 |
| c3 | 200 | 22 % | 100 % | 0.250 | 0.253 |

Los MRR son en muestra, porque ambos modelos vieron estas moléculas: solo miden cuánto se mueven las listas, no cuál
es mejor. Que cambie el 13–22 % de los líderes fuera de c1 y casi todos los top 25 (cola de casi-empates) confirma que
reentrenar mueve mucho las listas, más de lo que haría una fusión que toca ~0.5 % de los valores.

### Qué haría falta para rescatar la idea

1. Reentrenar varias semillas de M2 y de la base, y medir el promedio fuera de fold y en el visible.
2. Entender por qué el visible pierde verdades del top 25: rasgos de las verdades perdidas, por ejemplo si son filas
   solo de librería.
3. O usar la fusión solo en la inferencia con el modelo de producción (P1): mueve 1 líder, pero en el visible da
   −0.002 [−0.006, −0.000], y fuera de fold no está medida sin reentrenar.

Nada de esto está hecho.

## Avisos y desvíos del plan

- **El primer staging se descartó.**
  - Con `jobs/kaggle_gpu_assets.slurm` (2251023, 2251058), el script copia el working tree compartido. Otra sesión
    tenía a medio editar `casmi/generate.py`: la suite del working tree falló al colectar (`NameError: _ESTER_O`,
    2251059).
  - Esos dos directorios se movieron a `../_to_delete/assets_v2026-11-2{9,30}-…`.
  - Por eso existe `kaggle_gpu_assets_clean.slurm`. El worktree `$ROOT/stage_wt_2251061` queda en disco; se quita con
    `git worktree remove` cuando ya no haga falta.
- **Delta de verify:** se mide contra la configuración base del ranker del 0.353 sin ICEBERG. La etapa ICEBERG va
  encima y no cambia.
- **Primer intento de paridad (2251013):** falló por un fallo del script (`rule_rank` es clave y feature a la vez).
  Se corrigió con test.
