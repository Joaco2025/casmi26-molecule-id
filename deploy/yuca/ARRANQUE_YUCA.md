# Arranque de CASMI26 en yuca (perfil jcastro)

## 1. Desde el laptop: copiar el zip

```bash
scp dist/casmi26_yuca.zip jcastro@yuca.unison.mx:/lustre/home/jcastro/
```

(Si tienes un alias SSH para jcastro, úsalo en lugar de `jcastro@yuca.unison.mx`.)

## 2. En yuca: descomprimir como job

Descomprimir 4 GB no se hace en el login node. `-n` no sobrescribe nada que ya exista:

```bash
cd ~ && sbatch -A p082 -p cpu -J casmi-unzip -c 2 --mem=4G -t 00:30:00 -o casmi26_unzip_%j.out --wrap "unzip -q -n casmi26_yuca.zip"
```

Comprueba con `squeue -u $USER` y, al terminar, con `ls ~/casmi26` (debe mostrar `code bundle data ARRANQUE_YUCA.md`).

## 3. Abrir Claude Code dentro del proyecto

```bash
tmux new -s casmi
cd ~/casmi26/code && claude
```

- Al abrir el proyecto por primera vez, Claude Code pide confiar en él y en su hook `.claude/settings.json`, que es el guardarraíl de yuca: acéptalo.
- Requisitos: Claude Code instalado para jcastro y la API de Anthropic alcanzable desde el login (el Fortinet de UniSon puede bloquearla).

## 4. Prompt para pegar al iniciar

```
Retomamos el proyecto CASMI 2026 (Kaggle, Enveda) que veníamos trabajando en mi laptop; sigue como si fuera la misma conversación. Estás en yuca como jcastro, en ~/casmi26/code (CASMI_ROOT=~/casmi26).

Antes de proponer nada:
1. Lee completos CLAUDE.md, docs/CONTEXTO_YUCA.md, docs/vendor-skills.md y reports/fase1_ledger.md; si existe, también reports/lb_log.md.
2. Carga la skill yuca-hpc-ops y lee su references/entorno-yuca.md. Donde diga "Owen", el usuario soy yo (jcastro).
3. Verifica el entorno solo con comandos de lectura (nivel 0): hostname; git log --oneline -5; git status --short | head; ls ~/casmi26/bundle ~/casmi26/data ~/casmi26/data/external; lfs quota -h -u jcastro /lustre; lfs quota -h -g p082 /lustre; sinfo -s.
4. Resúmeme en 10 líneas o menos: dónde quedamos, qué falta de la Fase 1 en yuca y cuál es el siguiente paso.
5. Propón enviar jobs/casmi_setup.slurm: pásale check_slurm.py y sbatch --test-only, y muéstrame recursos, qué lee y dónde escribe. No envíes ningún job, descarga ni submission de Kaggle hasta que yo lo apruebe en ese turno.
```
