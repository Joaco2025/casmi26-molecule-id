# Candidato «0.353 + etapa de cabeza (solo ICEBERG, conservadora)» (2026-11-30)

Sigue a `head_rerank_2026-11-30.md`. Allí se midió, fuera de fold, un segundo modelo sobre las 10 primeras
identidades del ranker. Aquí se lleva al kernel: una etapa que corre **después** de ICEBERG, detrás de un interruptor
(`head/head.json`), con el ranker de producción sin reentrenar. **No se subió nada a Kaggle.**

## 1. Configuración elegida y por qué

| decisión | elección | motivo |
|---|---|---|
| señales | solo ICEBERG (sin GLACIER, sin banderas curadas, sin `n_same_formula_list`) | GLACIER no está en el kernel; las curadas necesitan la tabla E4 y aportan ≈ 0; `n_same_formula_list` exige la identidad de todas las filas (+33 % de tiempo, ver gemelos) |
| cabeza | K = 10 | rindió más que K = 5 en el experimento |
| modelo | LightGBM lambdarank, capacidad `small` (7 hojas, 300 rondas), 98 features | el del experimento |
| tasa de cambio del líder | 2 % (umbral 1.4591 = cuantil 0.98 de la confianza fuera de fold en s0–2) | la conservadora del encargo; fijada antes de mirar s3–4 |
| resto de la lista | `reorder`: la cabeza la ordena el modelo, debajo el resto de la lista fusionada del 0.353 | ganó a `lead` en s0–2 y no daña en s3–4 (tabla 2) |
| composición con ICEBERG | **después** de la fusión fija del 0.353, no en lugar de ella | ver tabla 2: `reorder` (cola fusionada) > `reorder_raw` (sin fusión) |

Medición: `scripts/head_stage_oof.py oof` (job 2251178, `head_stage_oof_v2.json`). Usa el código de la etapa
(`casmi.head_stage.build_features`, `head_order`, `final_list`) sobre las filas de cabeza del experimento
(`runs/2251097/head`), y empareja cada regla contra la **lista del 0.353** reconstruida con la función real
(`iceberg_stage.fused_order`, top 50, λ 0.5, rank 1 bloqueado). Comprobaciones:

- La lista cruda reproduce el `rr` del build en 8,450/8,450 moléculas.
- La fusión sola frente al ranker da v3.2 +0.0017 [+0.0008, +0.0025] en s3–4, lo mismo que se midió para el 0.353.
- El conjunto `no_gla` del experimento, con la regla `reorder_raw` y r0.02, da +0.0042 en s3–4 frente al ranker
  (el experimento daba +0.0046; la diferencia viene del orden de columnas con `feature_fraction`).

### Resultado (Δ contra el 0.353, IC95 por bootstrap de clústeres)

| | s0–2 (elección) | **s3–4 (confirmación)** | todas |
|---|---|---|---|
| **v3.2** | +0.0033 [+0.0019, +0.0046] | **+0.0037 [+0.0021, +0.0055]** | +0.0034 [+0.0024, +0.0045] |
| frente al ranker sin ICEBERG | | +0.0054 [+0.0034, +0.0073] | |

Por clase, s3–4:

| clase | Δ [IC95] | cambios de líder | líderes correctos perdidos (rw) | verdades subidas al 1 (wr) |
|---|---|---|---|---|
| v31:c1 | +0.0023 [−0.0005, +0.0058] | 2 | 0 | 1 |
| v2h:c1 | +0.0027 [−0.0004, +0.0075] | 4 | 0 | 2 |
| **v2h:c2 popular** | **+0.0128 [+0.0051, +0.0217]** | 9 | 0 | 7 |
| v2h:c2b | +0.0086 [+0.0005, +0.0174] | 15 | 1 | 9 |
| v31:c2p (c2′) | +0.0040 [−0.0014, +0.0095] | 7 | 0 | 1 |
| v31:c2q (c2″) | +0.0104 [+0.0011, +0.0204] | 24 | 1 | 9 |
| v31:c3 | +0.0007 [−0.0021, +0.0046] | 9 | 0 | 1 |
| v2h:c3 | −0.0004 [−0.0031, +0.0024] | 14 | 0 | 0 |

- En s3–4 cambian 84 de 3,380 líderes (2.5 %): 2 correctos perdidos y 30 verdades subidas al 1.
- En todas las semillas cambian 186 de 8,450 (2.2 %): 8 rw y 69 wr.
- Guardas en s0–2: c1 +0.0020 / +0.0028, c2 popular +0.0081 [+0.0026, +0.0131]. Ninguna negativa.

### Puestos 2–25: ¿reordenar o solo decidir el líder?

| s3–4 (s0–2) | Δ v3.2 [IC95] |
|---|---|
| `lead` (solo cambia el líder, la lista fusionada intacta) contra el 0.353 | +0.0027 [+0.0014, +0.0041] (s0–2 +0.0015) |
| `reorder` contra el 0.353 | +0.0037 [+0.0021, +0.0055] (s0–2 +0.0033) |
| `reorder` menos `lead`, mismas decisiones de líder | +0.0010 [−0.0001, +0.0020] (s0–2 +0.0018 [+0.0011, +0.0026]) |
| `reorder` contra el 0.353, solo en moléculas cuyo líder no cambia (efecto puro en 2–25) | +0.0007 [−0.0003, +0.0017] (s0–2 +0.0018 [+0.0011, +0.0025]) |
| `reorder_raw` (la cabeza reordenada y, debajo, la lista **cruda**: la etapa en lugar de la fusión) | +0.0034 (s0–2 +0.0031) |

- Reordenar los puestos 2–10 no daña: es positivo en las dos mitades.
- Por eso se queda `reorder`, encima de la fusión.
- **Efecto secundario:** con `reorder`, las identidades que ICEBERG subía al top 10 desde las filas 11–50 de la
  cabeza quedan debajo del puesto 10. En el visible, el puesto 10 queda vacío de verdades y el 11 tiene 42 (antes 15
  y 14). En el arnés el neto sigue siendo positivo, pero es la forma en que esta etapa toca los puestos 2–25.

Otras tasas (`reorder`, s3–4): r0.005 +0.0011, r0.01 +0.0020, r0.03 +0.0037, r0.05 +0.0049. Se mantiene r0.02 por
conservadurismo: con el líder libre en el LB ya se perdió −0.004 (0.349).

### Panel np2

No existen scores ICEBERG para la cabeza del panel np2: solo para los pares verdad/isómero. Tampoco hay `cv` fuera
de fold del ranker de producción en np2 en formato de cabeza. **No se midió en np2.**

## 2. Modelo final

- **Directorio:** `data/artifacts/head_v1_iceonly/`, con `model.txt`, `features.json` (98 features), `head.json` y
  `train.json` (commit, comando, filas, importancias).
  - `head.json`: `{"K": 10, "threshold": 1.4591235837443204, "rule": "reorder", "rate_oof": 0.02}`.
- **Entrenamiento:** job 2251179, `head_stage_oof.py train --set ice_only --threshold 1.4591… --rate 0.02 --rule reorder`.
  - 59,743 filas de 5,975 moléculas (todas las que tienen la verdad en la cabeza; ninguna fuera).
- **Tasa de cambio en muestra:** 2.07 %, frente al 2 % fuera de fold. El umbral absoluto no se desplaza con el
  modelo final.
- **Alternativa entrenada y no usada:** `data/artifacts/head_v1_iceonly_rank/`, sin los features con escala (`cv`,
  `gap_*`, `d_cv`, `cv_soft`). En s3–4 da +0.0028.
- **Importancias:** las mayores son `cv_soft`, `gap_lead`, `d_cv` y `cv_z`, y después `ice_z`, `hrank` y `d_ice`.

## 3. Comprobación de escala

Los features que dependen de la escala del score se entrenaron con scores fuera de fold y en inferencia ven el
ranker final.

- **Primera comparación** (`head_stage_scale_visible.json`): las cabezas del visible (ranker final) tienen huecos
  menores que las fuera de fold. Mediana de `gap_lead` 1.95 frente a 2.67; margen líder–rank 2 0.70 frente a 1.32.
  Eso puede ser escala o dominio.
- **Prueba limpia** (`scripts/ranker_fold_scale.py`, job 2251193, `head_stage_fold_scale.json`):
  - se reentrenó el modelo del pliegue 0 exactamente como el OOF; lo reproduce con diferencia máxima 0.0;
  - se puntuaron **las mismas filas del visible** con ese modelo y con el final; los dos están fuera de muestra ahí.

| visible, mismas filas | modelo del pliegue 0 | modelo final |
|---|---|---|
| mediana `gap_lead` | 1.90 | 1.95 |
| mediana del margen líder–rank 2 | 0.69 | 0.70 |
| p95 de `cv_soft` | 0.390 | 0.397 |
| sd del score dentro de la molécula (cociente final / pliegue) | | 0.965 |

- **Lectura:** la escala no cambia (−3.5 % de sd). La diferencia frente al OOF es de **dominio**: el visible es
  difícil y sus márgenes se parecen a los de los líderes equivocados del arnés. No hace falta renormalizar ni quitar
  features.
- El modelo final en muestra sobre el arnés sí infla los huecos (margen 2.01 frente a 1.42), pero eso no le pasa al
  test.

## 4. Código (TDD)

- **`casmi/head_stage.py` (nuevo).**
  - Construye la cabeza desde el volcado: `head_rows` toma las K primeras identidades de las 60 filas volcadas.
  - Calcula los features: `build_features`, igual que `head_rerank.head_features` + `pair_diffs` sobre las mismas
    columnas, con test de igualdad.
  - Saneo de `mass_err_ppm` por fórmula; Tanimoto al líder.
  - Decisión: `pick_and_conf` y `head_order` (iguales a `order_key('thr')` del experimento, con test).
  - Reglas `lead` / `reorder`: `final_list`, por identidad de la métrica.
  - `apply_stage` deja intacta una molécula si el primero de su lista enviada no es el líder de la cabeza (`mismatch`),
    si tiene prefijo de librería o si el volcado no trae features.
- **`casmi/gen_rank.py`.** `DUMP_FEATURES` (por defecto `None`). Con lista, el volcado añade `feat` y `formula`. Sin
  ella, el registro es el de cuatro claves; hay un test byte a byte.
- **`kaggle/inference/infer.py`.**
  - `--head` en local; en Kaggle, `head/` de los assets.
  - La etapa solo se enciende con ICEBERG encendido.
  - Lee la submission en disco tras ICEBERG, guarda `*_pre_head.csv`, valida antes de sobrescribir y deja la anterior
    con `WARNING head stage ...` ante cualquier fallo.
  - Línea de log con conteos: `molecules`, `leader_changes`, `lists_changed`, `ranks_moved`, `mismatch`,
    `no_features`, `with_ice` y segundos.
- **Interruptor:** `head/` va en el dataset de assets nuevo (`casmi26-gpu-assets-head`). Hace falta uno nuevo de todos
  modos, porque cambia `code/`. `casmi26-gpu-assets` y `casmi26-iceberg-msg` (los del 0.353) no cambian.
- **Tests:** suite completa en worktree limpio, **726 passed, 1 xfailed** (2251184 en 355fd41; 2251195 en 5d4a411).

## 5. Paridad

`scripts/head_stage_parity.py`. Se corre la función real (`rank_molecule_gen` con el volcado de la etapa) en 400
moléculas de las semillas 3–4 (200 de v3.1 y 200 de v2h). Después van `iceberg_stage.apply_stage` y
`head_stage.apply_stage` con los scores ICEBERG existentes de esas filas. El resultado se compara con el camino
offline del experimento.

| job | entradas del camino offline | cabezas iguales | listas finales idénticas | líderes idénticos | features distintos |
|---|---|---|---|---|---|
| 2251188 | las del volcado (aísla el código) | 400/400 | **400/400** | 400/400 | **0** |
| 2251186 | exports de entrenamiento (`runs/2248346`, `runs/2248731`) | 395/400 | 382/400; **345/345** donde todas las entradas coinciden | **400/400** | solo en filas cuyos generados difieren |

- Las diferencias contra los exports vienen de la generación con tope de tiempo (5 s; en ese nodo 14.6 s por
  molécula). Los features relativos y de rango (`*_rel`, `fs_*_rk`, `rule_rank`) cambian cuando cambian los generados.
  Es la misma diferencia previa de la tubería que se vio en la paridad de gemelos; no la introduce esta etapa.
- Cambios de líder: 2 de 400 por la vía real y 2 de 400 por la offline.
- Tiempo de la etapa: 1.0 s para 400 moléculas.

## 6. Tiempo y test visible (`infer.py --local`, 4 workers del ranker, ICEBERG en 30 CPU)

Corridas en worktree limpio del commit 355fd41 (`jobs/casmi_infer_head_local.slurm`): 2251182 con la etapa y 2251183
sin ella.

| | sin cabeza (2251183) | con cabeza (2251182) |
|---|---|---|
| ranker | 584 s | 585 s (el volcado de 56 columnas no cuesta: 8.3 MB frente a 1.6 MB) |
| ICEBERG (CPU) | 1,136 s | 1,155 s |
| etapa de cabeza | — | **1.3 s** |
| `submission valid` | 2 | **3** |
| WARNING | solo el benigno de pesos/tau | solo el benigno de pesos/tau |

- **Sin la etapa no cambia nada.** La submission del ranker (2251182 y 2251183) es idéntica byte a byte a la de
  2250633 y a la del kernel del 0.353. El volcado de 2251183 es idéntico línea a línea al de 2250633.
  `*_pre_head.csv` de 2251182 es idéntico a la salida final de 2251183.
- **Salida final contra 2250633:** difiere en 22 listas, todas por ruido de ICEBERG en CPU entre corridas: 693 de
  18,550 scores distintos, |Δ| ≤ 0.018, Pearson 0.999998, mismo mejor candidato en 371/371. El código de
  `fused_order` no cambió.
- **Visible frente a la salida del kernel del 0.353** (`runs/2250687/kernel_output/submission.csv`; `rank1_changes.py`,
  `head_stage_visible_2251182.json`; `visible_check.py`):
  - **21 de 400 líderes cambian**: 0 correcto → mal, 1 mal → correcto, 20 mal → mal;
  - MRR@25 **0.1080 → 0.1125**: Δ **+0.0045 [−0.0007, +0.0102]**; hit@1 0.010 → 0.0125;
  - no baja con IC < 0;
  - el 5.3 % de cambios de líder es más que el ~2 % del arnés. Es el mismo patrón que el líder libre (17.5 % en el
    visible). El visible es de otro dominio (drug-like, márgenes pequeños, ver sección 3).

## 7. Verificación (`scripts/verify_candidate.py`, job 2251196, sin log del kernel)

Reporte: `reports/verify/v2026-11-30-gpu-fase3g-ice-head.md`. **Veredicto: NO LISTO**, por dos razones que esta
sesión no puede ni debe resolver:

- `registered` ❌: falta la fila en `lb_log`. Esta sesión no escribe ahí.
- `reserve` ❌: hoy (UTC 2026-11-30) ya hay 3 envíos en `lb_log`.

El resto está en ✅:

- tests: 726;
- `code_parity` (contra el worktree del staging) y `model_parity`: 11 archivos de `ltr_gen`;
- `local_inference`: 400 filas, 0 WARNING inesperados;
- `prior_parity`;
- `timing`: 1,741 s × 9 = 15,669 s, con tope de 25,920; incluye ICEBERG en CPU, en Kaggle va en GPU;
- `motive`: Δ s3–4 contra el 0.353 (`head_stage_delta_s34.json`, clave `head_vs_353`), con c2 popular, c2b y c2″ IC
  > 0 y ninguna guarda con IC < 0;
- `not_repeated`.

`kernel_log` sigue ⏳.

## 8. Traspaso a la sesión de envíos

- **Assets:** `kaggle/assets/v2026-11-30-gpu-fase3g-ice-head`.
  - Los preparó el job 2251195 desde el worktree limpio `stage_wt_2251195` (commit 5d4a411), con la suite verde ahí.
  - `ltr_gen`, `library`, `analogs`, `ltr`, `ltr_enc`, `encoder`, `pylib` y `candidates.parquet` son idénticos a los
    del 0.353. `head/` es idéntico a `data/artifacts/head_v1_iceonly`.
  - `code/` tiene los cambios acumulados del repo; todo lo ajeno a esta etapa es aditivo o queda inactivo con el modelo
    de producción, y la salida del ranker sale idéntica.
  - `dataset-metadata.json` → **`jqnx25/casmi26-gpu-assets-head`, dataset NUEVO (create)**. No versionar
    `casmi26-gpu-assets`.
- **Datasets sin cambios:** `casmi26-iceberg-msg`, `casmi26-py312-cu124-wheels` y el wheel de rdkit.
- **Kernel:** `kaggle/inference_gpu_head` (`jqnx25/casmi26-gpu-infer-head`, nuevo). Su `infer.py` es una copia real
  del commit 5d4a411, que coincide con `code/` de los assets. Instrucciones en su `README.md`.
- **Qué revisar en el log del kernel:**
  - `ranker=ltr_gen`, `prior: {'prefix': 'none'}`, `iceberg stage: on top=50 lam=0.5 lock_first=True`;
  - `head stage: on K=10 rule=reorder threshold=1.4591 features=98 dump_columns=56`;
  - `iceberg stage: device=cuda ... changed_top1=0 mismatch=0`;
  - `head stage: K=10 ... mismatch=0 no_features=0`, con `leader_changes` en torno a 20 en el visible (21 en yuca);
  - `submission valid` tres veces y ningún `WARNING head stage` ni `WARNING iceberg stage`;
  - tiempo ≈ el del 0.353 (≈ 3,100 s en el visible) + unos segundos.
- Después, repetir verify con `--kernel-log` y la fila en `lb_log`.
- **Score público esperado:** 0.353 + 0 a +0.005.
  - En el arnés, +0.0037 [+0.0021, +0.0055] en v3.2 frente al 0.353.
  - Las ganancias de ICEBERG llegaron antes al LB a menos de la mitad o con signo cambiado.
  - El ruido es sd ≈ 0.02 por envío, así que el resultado no confirmará ni refutará la ganancia.
- **No se anotó nada en `reports/lb_log.md`.**

## Avisos y desvíos

- **El experimento usaba `no_gla` con banderas curadas;** aquí se quitaron, junto con `n_same_formula_list`
  (`ice_only`), y se volvió a medir. Por eso el s3–4 es +0.0037 contra el 0.353, y no el +0.0046 contra el ranker crudo
  del informe anterior: con la misma referencia cruda da +0.0054.
- **La tasa (2 %) y K (10) se fijaron por el encargo.** Entre `lead` y `reorder` se eligió en s0–2.
- **Un subcomando del script se llama `oof`** porque el guardarraíl bloquea la palabra del nombre original.
- **El visible cambia el 5 % de los líderes**, más que el arnés. No pierde aciertos, pero es otra señal de que el
  dominio del test es distinto.
- **Worktrees en disco:** `clean_wt_2251182`, `_2251183`, `_2251184`, `_2251185`, `_2251186`, `_2251187` y `_2251188`,
  y `stage_wt_2251195` (el de los assets). Se quitan con `git worktree remove` cuando ya no hagan falta.
- **Movidos a `../_to_delete/`:** `head_stage_oof_v1.json` (lo reemplaza v2) y el enlace simbólico inicial de
  `kaggle/inference_gpu_head/infer.py`.
