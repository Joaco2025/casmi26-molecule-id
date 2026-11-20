# CASMI26 en yuca (ACARUS, SLURM)

El flujo sigue las reglas de la skill `yuca-hpc-ops`:
- el código llega por `git push`;
- todo cómputo va por `sbatch` en nodos de cómputo, nunca en el login;
- nada se descarga desde el clúster, porque el proxy Fortinet inspecciona HTTPS;
- nada se borra en remoto.

Raíz remota por defecto: `CASMI_ROOT=/lustre/proyectos/p082/casmi26`. Antes, confirma la cuota con `ssh yuca 'lfs quota -h -g p082 /lustre'`. Ocupa ~35 GB en total (bundle 0.4, datos 3, fuentes externas ~7, artefactos ~7), y en Lustre eso es nivel 2: necesita tu visto bueno. Si prefieres otra ruta, exporta `CASMI_ROOT` en la laptop y antepónlo también a cada `sbatch` en yuca (`CASMI_ROOT=... sbatch ...`).

```
$CASMI_ROOT/
  code/      repo git (push desde la laptop; data -> ../data)
  bundle/    Python 3.12 portable + uv + wheelhouse (offline)
  data/      train/test/sample + external/ (PubChem, COCONUT) + artifacts/ (se crean una vez)
  runs/<JOBID>/  reportes y submissions de cada job
```

## 0. Una sola vez: repo remoto

```bash
ssh yuca 'mkdir -p /lustre/proyectos/p082/casmi26/code && cd /lustre/proyectos/p082/casmi26/code && git init -q -b fase1 && git config receive.denyCurrentBranch updateInstead'
git remote add yuca yuca:/lustre/proyectos/p082/casmi26/code
```

## 1. Laptop: preparar y enviar

```bash
deploy/yuca/stage_bundle.sh                 # ~370 MB: Python portable + uv + wheels
ONLY_COCONUT=0 scripts/download_external.sh # PubChem Extras en streaming + COCONUT: ~13 GB de descarga, ~7 GB en disco
git push yuca fase1                          # el código
deploy/yuca/push_payload.sh                  # bundle + datos de la competencia + fuentes externas (rsync, sin --delete)
```

`push_payload.sh` acepta un subconjunto, por ejemplo `deploy/yuca/push_payload.sh bundle`. Rechaza cualquier `CASMI_ROOT` que no sea `/lustre/.../casmi26`.

## 2. Yuca: entorno y pipeline

```bash
ssh yuca 'cd /lustre/proyectos/p082/casmi26/code && mkdir -p logs && sbatch --test-only jobs/casmi_setup.slurm'
ssh yuca 'cd /lustre/proyectos/p082/casmi26/code && sbatch jobs/casmi_setup.slurm'     # ~5 min: venv offline + tests
ssh yuca 'cd /lustre/proyectos/p082/casmi26/code && sbatch jobs/casmi_phase1.slurm'    # CPU 32, 96 GB, ≤6 h
ssh yuca 'squeue -u $USER'                                                            # como mucho cada 60 s
```

| job | recursos | lee | escribe |
|---|---|---|---|
| `casmi_setup` | 4 CPU, 8 GB, 30 min | `bundle/` | `code/.venv`, enlace `code/data` |
| `casmi_phase1` | 32 CPU, 96 GB, 6 h, partición `cpu` | `data/`, `data/external/` | `data/artifacts/{library,candidates.parquet,holdout}` (solo si no existen; se escriben en `/scratch` y se mueven al final) y `runs/<JOBID>/` |

`DUCKDB_MEM` (por defecto 80GB) controla la RAM de DuckDB; sus temporales van a `/scratch` del nodo.

## 3. Laptop: traer resultados

```bash
deploy/yuca/pull_results.sh        # reportes de runs/ → reports/yuca/
deploy/yuca/pull_results.sh pool   # además el pool completo (~5 GB) para subirlo a Kaggle desde la laptop
```

Kaggle no es alcanzable desde yuca. Para publicar el pool completo:
1. Renombra `data/artifacts/candidates_full.parquet` a `candidates.parquet`.
2. Corre `scripts/stage_kaggle_assets.sh` (crea `kaggle/assets/v<fecha>` nuevo; no borra nada).
3. Corre `.venv/bin/kaggle datasets version -p kaggle/assets/<v...> --dir-mode zip -m "full pool"`.

## Seguridad

- Ningún script borra en remoto. Los parciales quedan en `/scratch`, que se purga solo.
- No hay `curl | sh`, `nohup` ni credenciales copiadas: la API de Kaggle se usa solo desde la laptop.
