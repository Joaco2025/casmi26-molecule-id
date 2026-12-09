# Diagnóstico de partición «con hit de librería» sobre producción ens4 + cabeza (2026-12-02)

## Qué es

Kernel `jqnx25/casmi26-gpu-infer-libhit` (`kaggle/inference_gpu_ens4_head_libhit/`). Es la producción de la vía
propia (ens4 + ICEBERG + cabeza, tablero **0.375**, envío 59192183) con una sola línea cambiada en `infer.py`:
`PRIOR_OVERRIDE = {'answer_if': 'lib_hit'}`.

- Las moléculas con hit de librería por encima de tau conservan su lista de producción. «Hit» significa `first` no
  vacío en `casmi.gen_rank._answered`.
- Las demás reciben el relleno `C` (metano), que nunca es una verdad.
- El score público es exactamente lo que aportan al 0.375 las moléculas con hit.

La definición de hit es la del diagnóstico «grupo débil» (`kaggle/inference_gpu_weak`, `answer_if: no_lib_hit`):
misma función, misma rama y misma librería/tau, la de los assets. Las dos particiones son complementarias.

Es 1 submission de diagnóstico, no un candidato.

## Cómo se construyó

- No hubo código nuevo de producción. `answer_if: lib_hit` ya existe en `casmi/gen_rank.py` desde el commit
  `f59ef32`, que es el que llevan los assets de producción. Su test ya existía en `tests/test_gen_rank.py`
  (`run('lib_hit', ...)`), así que no hubo rojo que observar para el mecanismo.
- `infer.py` es una copia del de `kaggle/inference_gpu_ens4_head` con esa línea cambiada (diff de 1 línea).
  `kernel-metadata.json` tiene slug y título nuevos y las mismas cuatro fuentes de datos más la competencia. No hay
  dataset nuevo.
- Las moléculas con relleno no se vuelcan (`_dump_head` salta el placeholder), así que ICEBERG y la cabeza solo
  trabajan sobre las respondidas.
- Herramienta nueva, con TDD: `scripts/partition_check.py`. Mide:
  - conteos;
  - paridad byte a byte de las respondidas contra producción;
  - que el relleno sea solo `C` y nunca la verdad;
  - solape y unión con la partición complementaria;
  - aditividad del MRR en el visible.

  Test `tests/test_partition_check.py`: rojo en el job 2252317 (el script no existía), verde en 2252322.
- `jobs/casmi_infer_head_local.slurm` tiene dos opciones nuevas:
  - `INFER_FILE`: corre el `infer.py` del kernel copiado dentro del worktree, para que importe el `casmi/` de REF
    como en Kaggle.
  - `WT_REUSE`: reutiliza el worktree limpio `clean_wt_2251432`, ya en f59ef32, en lugar de crear ~1,000 archivos.
    La cuota de archivos de Lustre está al 99 %.

## Verificación local (CPU, test visible)

| comprobación | resultado |
|---|---|
| inferencia local (job **2252321**, f59ef32 + infer.py del kernel, assets `v2026-11-30-gpu-fase3g-ice-ens4-head`) | `prior: {'prefix': 'none', 'answer_if': 'lib_hit'}`; `submission valid` ×3 (ranker, ICEBERG, cabeza); `iceberg … changed_top1=0 mismatch=0 no_scores=29`; `head stage … leader_changes=20 mismatch=0 no_features=0`; **0 WARNING de fallback** (el único WARNING es el aviso de pesos/tau del ltr, que también sale en producción 2251432) |
| respondidas / relleno | **400 / 0**: en el visible todas las moléculas tienen hit (son copias de filas de train), igual que en el diagnóstico débil, que dio 0 / 400 |
| paridad contra producción local (2251432) | `submission_test.csv`, `submission_test_pre_head.csv` y `submission_test_ranker.csv` **idénticos byte a byte** (`cmp`); 400 de 400 respondidas idénticas |
| complemento (débil 2251085, archivo previo a `pos_only`) | respondidas allí 0; solape 0; unión 400 |
| relleno | solo `C`; 0 aciertos de verdad (no hay filas de relleno en el visible) |
| MRR visible (job 2252433, `reports/libhit_partition_check_2252321.json`) | producción 0.07747 = diagnóstico 0.07747 + resto 0.0 |
| tiempo | 1,908 s de pared contra 1,899 s de producción en el mismo nodo (amdcpu-hpc-22). En el oculto debe bajar, porque las moléculas sin hit no pasan por ICEBERG; el ranker cuesta lo mismo |
| suite completa | job 2252323: 881 pasan y 10 fallan; los 10 eran los tests-first de otra sesión (1d023c5), todavía sin implementación. Tras su commit 5140944, job **2252434: 891 pasan, 1 xfail, 0 fallan**, con el árbol limpio en `casmi/`, `scripts/` y `tests/` |

**Qué no se pudo verificar en local:** la rama del relleno con ICEBERG y la cabeza activos. En el visible no hay
moléculas sin hit. Lo respalda lo siguiente:

1. la aditividad de `answer_if` medida en el arnés cuando se creó (jobs 2248722–24);
2. el kernel débil en Kaggle, que corrió ICEBERG con relleno mezclado sobre el oculto (59138790);
3. `head_stage.apply_stage`, que solo itera sobre registros volcados.

En el log de Kaggle hay que confirmar `mismatch=0` en ICEBERG y en la cabeza.

## Lectura pre-registrada (antes de ver el score)

Sea **S** el score del diagnóstico:

- **≈ S de los 0.375 vienen de moléculas con hit de librería.**
- **El resto (0.375 − S − parte débil) viene de moléculas sin hit con algún espectro negativo.** La parte débil es
  ≈ 0.08: es el 0.080 del 0.353 (59138790), no medido sobre ens4 + cabeza.
- Nuestro lado «fuera del grupo débil» vale ≈ 0.375 − 0.08 ≈ **0.295**, frente al **0.373** público
  (0.500 − 0.127). La brecha ahí es ≈ 0.08. Las definiciones de grupo débil no son idénticas
  (`research/brecha_lado_con_hit_2026-12-02.md` §1).

Bandas, con la referencia del 0.321 de 0.103 con hit (58889500):

| S | lectura | siguiente paso |
|---|---|---|
| **≤ 0.12** (lo esperado: 0.10–0.12) | el lado con hit no creció con la mezcla, ens4 ni la cabeza; sin hit con negativo ≈ 0.375 − S − 0.08 ≈ **0.175–0.195** | la brecha de ≈ 0.08 no está sobre todo en nuestros hits: o el público rinde más en los mismos hits, o está en las moléculas de dos modos sin hit. Lo decide la sonda 3 de la vía rápida (`research/…` §4). La «puerta de librería» (§3) no tiene de dónde ganar |
| **0.13–0.16** | el lado con hit creció ≈ +0.03–0.05; sin hit con negativo ≈ 0.135–0.165 | parte de la mejora del 0.321 al 0.375 vino de hits; las palancas de librería (a3/a4) suben de prioridad |
| **≥ 0.17** | la mayor parte de los 0.295 es hit de librería | la brecha con el 0.373 público está casi toda en hits: prioridad features y umbrales de librería (tabla §2 del research) |
| **≤ 0.08** | el lado con hit se encogió frente al 0.321 | revisar la paridad del log antes de leerlo |

El ruido del tablero (~125 moléculas) es de ±0.004 por molécula acertada. Las bandas son anchas a propósito.
