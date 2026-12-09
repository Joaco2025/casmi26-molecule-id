# Kernel GPU con la etapa ICEBERG (`jqnx25/casmi26-gpu-infer`)

Es fase3g (la mejor enviada, 0.346) más una etapa nueva: ICEBERG (ms-pred, pesos MassSpecGym) reordena en GPU los lugares 2–25 de cada lista, con el lugar 1 bloqueado («leader-safe»). Diseño y números: `docs/CONTEXTO_YUCA.md` §12, subsección «Kernel GPU con ICEBERG».

## Qué datasets usa (todos privados de jqnx25, ya subidos)

| dataset | qué trae | job que lo arma |
|---|---|---|
| `jqnx25/casmi26-gpu-assets` | los assets de fase3g (idénticos archivo por archivo) con el código de este commit | `jobs/kaggle_gpu_assets.slurm` (2250638) |
| `jqnx25/casmi26-iceberg-msg` | ms-pred e2fc3a9, checkpoints ICEBERG MSG, `scripts/iceberg_score.py`, `iceberg.json` (top 50, λ 0.5, rank 1 bloqueado, 4 workers, batch 32, deadline 7 h) | `jobs/kaggle_iceberg_dataset.slurm` (última versión: 2250667) |
| `jqnx25/casmi26-py312-cu124-wheels` | stack offline de Python 3.12: torch 2.4.0+cu124, dgl 2.4.0 cu124 y torch-scatter | `jobs/casmi_py312_cu124_wheels.slurm` (2250645) + `jobs/kaggle_wheels_dataset.slurm` (2250647) |
| `metric/rdkit-2026-3-3-wheel` y la competencia | como el kernel de CPU | — |

**No toca** `casmi26-ruta3-assets` ni `casmi26-ruta3-infer`. Si se edita la carpeta `dataset/` del zip, se sube como versión de `casmi26-gpu-assets`, nunca de `ruta3-assets`.

## Cómo se corre

```bash
sbatch jobs/kaggle_kernel_run.slurm kaggle/inference_gpu
```

Pide GPU T4 ×2 y no usa internet.

## Qué revisar en el log antes de enviar

- `ranker=ltr_gen lightgbm=... encoder=on` y `prior: {'prefix': 'none'}`, igual que fase3g.
- `iceberg stage: on top=50 lam=0.5 lock_first=True`.
- `iceberg| worker k: ICEBERG on cuda:0 / cuda:1 (Tesla T4) as cuda:0`: deben aparecer los dos T4.
- `iceberg stage: device=cuda ... changed_top1=0 mismatch=0`. `changed_top1` tiene que ser 0: el líder nunca se mueve.
- `submission valid` **dos veces**: una tras el ranker y otra tras ICEBERG.
- Si aparece `WARNING iceberg stage ...`, la submission es la de fase3g sin la etapa. Es válida, pero no es este candidato.

Referencia, versión 2 en Kaggle (job 2250670), sobre las 400 visibles:

| fase | tiempo |
|---|---|
| ranker | 1,852 s |
| ICEBERG (48,900 predicciones) | 716 s |
| total | 2,568 s |

## Qué se espera

Δ v3.2 **+0.0016 [+0.0010, +0.0023]**, medido fuera de fold con el ranker de producción (jobs 2250595 y 2250614):

| clase | Δ |
|---|---|
| c1 | +0.0004 [−0.0007, +0.0016] |
| c2 popular | +0.0030 [+0.0007, +0.0057] |

La ganancia esperada está muy por debajo del ruido del LB público (sd ≈ 0.02 por Δ pareada). El valor del kernel es sobre todo de infraestructura: es la base para un ICEBERG afinado con timsTOF, que otra sesión está entrenando, y para otras apuestas GPU.

## Resultado

Submission 59025810 (kernel v3, job 2250687): **LB público 0.353**, frente a 0.346 de fase3g. Es el nuevo mejor público, aunque el +0.007 sigue dentro del ruido. En el oculto, la etapa corrió (no cayó al respaldo) y terminó a tiempo.

## Cambiar los checkpoints por un ICEBERG afinado (timsTOF)

El kernel no cambia; cambia el dataset de checkpoints.

1. **Veredicto en el arnés**, pareado contra el MSG en las mismas filas: el top 50 del export y los rangos 0–100 del ranker de producción fuera de fold.

   ```bash
   GEN_CKPT=runs/<job>/gen/best.ckpt INTEN_CKPT=runs/<job>/inten/best.ckpt jobs/iceberg_swap_eval.sh
   ```

   - Corre en el login, porque solo llama a `sbatch`. `DRY=1` imprime lo que encolaría sin enviar nada.
   - Encola 4 jobs de puntuación de 64 CPU (~1.3 h) y la comparación dependiente.
   - Cualquiera de los dos checkpoints puede quedar sin definir; entonces se usa el MSG.
   - El reporte sale en `reports/lessons/iceberg_swap_g<job>_i<job>_K100.json`. La tabla «vs ref» del log (`logs/casmi-py_<id>.out`) es la decisión: Δ v3.2 contra el MSG con la misma config (`lock_top50_lam0.5`), con el IC.
2. **Si gana, se arma un dataset nuevo**, nunca una versión de `casmi26-iceberg-msg`, que es el del kernel de 0.353:

   ```bash
   GEN_CKPT=... INTEN_CKPT=... DS_ID=casmi26-iceberg-tims UPLOAD=create sbatch --export=ALL jobs/kaggle_iceberg_dataset.slurm
   ```

   - Si se intenta con `casmi26-iceberg-msg`, el job se niega.
   - Usa la misma estructura de carpetas que lee `infer.py` y deja `PROVENANCE.txt` con el origen de cada checkpoint.
   - La prueba sin subir (job 2250708) salió bien con el generador de 3 épocas (2250609).
3. **En `kernel-metadata.json`**, cambiar `jqnx25/casmi26-iceberg-msg` por `jqnx25/casmi26-iceberg-tims` y correr el kernel.
   - Revisar el log como arriba.
   - Revisar también que los dos T4 carguen los checkpoints: se entrenaron con Lightning 2.6.6 y torch 2.2 en yuca, y el venv de Kaggle trae Lightning 2.4.0 y torch 2.4.0.
   - Después, empaquetar y pasar el zip a la sesión de envíos.
