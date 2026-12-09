# Cómo empezar a trabajar en CASMI26 (para gcons)

Escrito el 2026-11-25. La copia compartida del proyecto está en **`/lustre/proyectos/p082/casmi26/`** (grupo `p082`, al que ya perteneces). jcastro sigue trabajando en su home; esta carpeta es tuya para trabajar.

```
/lustre/proyectos/p082/casmi26/
├── code/           # clon del repo (rama fase2): aquí trabajas
├── data/           # train/test, artifacts (modelos, pools), external (PubChem, COCONUT, ...)
├── bundle/         # Python 3.12 portable + wheels offline
├── pydeps/         # torch ROCm, lightgbm, scipy (se cargan desde code/.venv)
├── external_code/  # ms-pred, DreaMS
└── runs/           # salidas de tus jobs
```

## 1. Accesos (una sola vez)

1. Acepta la invitación de GitHub al repo `Joaco2025/casmi26-molecule-id`.
2. Acepta la invitación al equipo de Kaggle de la competencia `enveda-CASMI26-molecule-id-mass-spectra`. El equipo comparte 5 submissions al día: coordina con jcastro antes de enviar.

## 2. Preparar tu sesión en yuca (una sola vez)

Entra a yuca y añade esto al final de tu `~/.bashrc`:

```bash
export CASMI_ROOT=/lustre/proyectos/p082/casmi26
umask 002   # lo que crees queda escribible para el grupo p082
```

Todos los jobs leen `CASMI_ROOT` (`ROOT=${CASMI_ROOT:-$HOME/casmi26}`); sin esa variable buscarían el proyecto en tu home y fallarían.

Luego, en una sesión nueva:

```bash
git config --global --add safe.directory /lustre/proyectos/p082/casmi26/code
cd /lustre/proyectos/p082/casmi26/code
git config user.name "<tu nombre>"
git config user.email "<tu correo de GitHub>"
```

El `safe.directory` hace falta porque el clon lo creó el usuario jcastro; sin él git se niega a operar ("dubious ownership").

## 3. Lee esto antes de correr nada

- `CLAUDE.md`: reglas del proyecto. Lo importante:
  - **Nada de Python, pytest ni unzip en el login node.** Todo va por `sbatch` (cuenta `p082`, partición `cpu` o la de GPU).
  - **No se borra nada con `rm -r`**: lo que sobre se mueve a `_to_delete/`.
  - No se toca `kaggle_data/`, `envs/`, `nllb/` ni las carpetas del proyecto RSNA en p082.
  - Decidimos con el arnés local (`scripts/run_validation.py`), no con el leaderboard público.
  - Nunca uses `in_train` como feature. NIST está prohibido. Todo peso debe salir de código de este repo.
- `docs/CONTEXTO_YUCA.md`: estado del proyecto, decisiones y números. Empieza por la sección más reciente.
- `reports/lb_log.md`: qué se ha enviado a Kaggle y qué dio.

## 4. Primer job: comprobar que todo funciona

```bash
cd /lustre/proyectos/p082/casmi26/code
python3 .claude/hooks/check_slurm.py jobs/casmi_setup.slurm
sbatch --test-only jobs/casmi_setup.slurm
sbatch jobs/casmi_setup.slurm
```

Revisa la cola con `squeue -u $USER` (como mucho cada minuto) y el resultado en `logs/casmi-setup_<jobid>.out`: debe terminar con los tests en verde.

## 5. Cómo trabajar

- **Ramas:** trabaja en una rama tuya, p. ej. `git switch -c gcons/<tema>`. Sube con `git push origin gcons/<tema>` y abre un PR contra `fase2`. No hagas `push --force` ni reescribas historia.
- **Jobs:** copia uno parecido de `jobs/`, cambia `-J` y recursos, pásale `check_slurm.py` y `sbatch --test-only` antes de enviarlo. Las salidas van en un directorio nuevo (`$CASMI_ROOT/runs/$SLURM_JOB_ID/` o `data/artifacts/<nombre>_<jobid>/`), nunca encima de algo que ya existe.
- **CPU compartida:** el grupo tiene un tope de ~500 CPUs entre todos (jcastro lanza muchos jobs). Avisa antes de mandar algo grande.
- **Espacio:** la cuota de p082 (700 GB) la comparten todos los proyectos del grupo y queda poco margen. Revisa con `lfs quota -h -g p082 /lustre` antes de generar algo de varios GB.
- **Commits pequeños y con tests** (TDD: test que falla → implementación → suite verde, la suite se corre en un job).

## 6. Si usas Claude Code

El repo trae `CLAUDE.md`, la skill `yuca-hpc-ops` y un guardarraíl (`.claude/hooks/`). Funcionan igual para ti; donde digan "jcastro" u "Owen", el usuario eres tú. No modifiques el guardarraíl.

## 7. Qué no está sincronizado

`data/` y `pydeps/` son una copia del 2026-11-25. Lo que jcastro genere después en su home no aparece aquí solo; si necesitas un artefacto nuevo, pídeselo o regenéralo con el job correspondiente del repo.
