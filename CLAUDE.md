# CASMI 2026 (Enveda, Kaggle) — instrucciones del proyecto

- Al iniciar una sesión, lee `docs/CONTEXTO_YUCA.md`: estado, decisiones, números y siguientes pasos.
- Responde en español.
- En yuca, carga la skill `yuca-hpc-ops` antes de cualquier acción en el clúster. El usuario allí es `jcastro`, no `owen`.
- **Login node:**
  - Nada de Python, pytest ni unzip: todo va por `sbatch` (`jobs/`, cuenta `p082`, partición `cpu`).
  - Antes de enviar, pasa `check_slurm.py` y `sbatch --test-only`.
  - Revisa `squeue`/`sacct` como mucho cada 60 s.
- **Prohibido:**
  - desactivar TLS (el Fortinet de UniSon inspecciona HTTPS);
  - `rm -r`, `curl | sh`, `nohup`;
  - leer secretos;
  - tocar `kaggle_data/`, `envs/` o `nllb/` del proyecto p082.
- **Reproducibilidad (regla de la competencia):** todo peso o artefacto lo genera código de este repo a partir de datos públicos permitidos, registrados en `data/external/SOURCES.md`. Nada de intermedios de otros participantes. NIST está prohibido.
- **Validación:**
  - Decide con el arnés local (`scripts/run_validation.py`, Clases 1, 2 y 3), no con el leaderboard público (~125 moléculas, ruido ±0.004 por molécula).
  - **Nunca** uses `in_train` como feature.
- **Desarrollo:** TDD (test que falla → implementación → suite verde) y commits pequeños y descriptivos.
- **Kaggle:** enviar una submission consume 1 de 5 diarias y requiere confirmación explícita del usuario.
