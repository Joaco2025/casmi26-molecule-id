# Correr el proyecto en yuca

Todo se ejecuta desde la raíz del repo. Los scripts son bash plano (sin SLURM). Si yuca usa un gestor de colas, envuelve `run_phase1.sh` en tu script de `sbatch`/`qsub`.

## 1. Desde el laptop: enviar el proyecto

```bash
deploy/yuca/sync_to_yuca.sh yuca ~/Enveda-CASMI-Kaggle
```

- Copia código, docs y `~/.kaggle/access_token` (credencial de la API de Kaggle). No copia `.venv` ni `data/`.
- Con `WITH_DATA=1` también envía los 3 GB de datos de la competencia, en vez de bajarlos de nuevo en yuca.
- Si tu host SSH no se llama `yuca`, pasa el nombre o la IP como primer argumento.

## 2. En yuca: crear el entorno

```bash
cd ~/Enveda-CASMI-Kaggle && deploy/yuca/setup_env.sh
```

Instala `uv` si falta, crea `.venv` (Python 3.12) con las versiones fijadas en `requirements.txt` (RDKit 2026.3.3, el pin de la métrica) y corre la suite de tests.

## 3. En yuca: pipeline de la Fase 1

```bash
mkdir -p logs && nohup deploy/yuca/run_phase1.sh > logs/phase1.log 2>&1 &
tail -f logs/phase1.log
```

Pasos, cada uno se salta si su salida ya existe:

| paso | salida | recursos aproximados |
|---|---|---|
| datos de la competencia | `data/train.parquet` | 3 GB de disco |
| fuentes externas (PubChem Extras en streaming + COCONUT) | `data/external/` | ~7 GB de disco, ~13 GB de descarga |
| librería espectral | `data/artifacts/library/` | ~1.3 GB, < 10 GB de RAM |
| pool de candidatos (duckdb) | `data/artifacts/candidates.parquet` | 4–7 GB, `DUCKDB_MEM` (24 GB por defecto) de RAM y ~15 GB temporales en `data/tmp` |
| holdout de 3 escenarios | `data/artifacts/holdout/` | pequeño |
| validación local | `reports/validation_<fecha>_full.json` | CPU |
| prueba de tiempo de inferencia | `data/holdout_submission.csv` | CPU, 4 workers (como Kaggle) |

Variables útiles: `WORKERS=32`, `DUCKDB_MEM=48GB`. Con `UPLOAD=1` además sube el dataset `jqnx25/casmi26-ruta3-assets` a Kaggle; sube unos 7 GB, así que solo úsalo cuando quieras publicar los artefactos.

Necesitas ~35 GB libres en el disco del proyecto.

## 4. Traer resultados de vuelta (opcional)

```bash
rsync -avh yuca:~/Enveda-CASMI-Kaggle/reports/ reports/
```
