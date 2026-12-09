# Apuesta para gcons: kernel de Kaggle con GPU (2026-11-26)

Para empezar, lee `docs/COLABORAR_GCONS.md` (accesos y reglas) y `research/isomeros_metodos_clasicos_2026-11-26.md` (por qué esta apuesta).

## Por qué

- **Dónde se pierden los puntos:** en la clase 2 (moléculas conocidas sin espectro público), al elegir entre isómeros de la misma fórmula.
- **Qué ayuda ahí:** los simuladores de fragmentación (forward models: «dame una estructura y te digo su espectro»), como ICEBERG.
- **Qué hemos medido:** con ICEBERG, el juez de isómeros da c2′ +0.03 en nuestro arnés (`reports/fase3_portfolio_informe.md`).
- **Por qué no se usa:** tarda 0.78 s por predicción en CPU, y nuestro kernel corre en CPU.
- **El permiso:** las reglas permiten GPU en el notebook (máximo 9 h, sin internet).
- **A qué más sirve:** además de ICEBERG, la GPU es la condición para cualquier apuesta de la clase 3 (FRIGID, decoders de novo) y para un forward model afinado con nuestros propios espectros timsTOF.

## Qué es «hecho»

1. **El kernel corre con GPU.** `kaggle/inference/kernel-metadata.json` pide GPU, y `infer.py` corre en Kaggle con la GPU visible: el log muestra el dispositivo.
2. **ICEBERG corre dentro del kernel, en GPU.** Se usa `scripts/iceberg_score.py` o su equivalente empaquetado, con los checkpoints de MassSpecGym que ya están aprobados en `data/external/SOURCES.md`. Puntúa los primeros K candidatos de cada molécula.
3. **Cabe en el tiempo.**
   - **Lo que se mide:** el tiempo real en Kaggle para las 400 moléculas visibles.
   - **La proyección:** el oculto es de tamaño similar y puntuarlo tardó ~1 h 50 min con el kernel actual.
   - **El objetivo:** ≤ 7 h en total, con margen.
   - **El dato que se reporta:** el K que cabe.
4. **Paridad.** En unas 50 moléculas, los scores de ICEBERG del kernel coinciden con los de yuca (`iceberg_score.py` sobre un export), dentro de la tolerancia numérica de GPU contra CPU.
5. **Nada de envíos.** Se deja listo el zip y se coordina el envío con jcastro, porque el equipo comparte 5 envíos diarios.

## Dificultades que ya conocemos

- **Los GPUs no son iguales.**
  - **Yuca:** AMD MI210 (ROCm); el torch de `pydeps` es `2.8.0+rocm6.4`.
  - **Kaggle:** NVIDIA (T4/P100, CUDA).
  - **Consecuencia:** en Kaggle hay que usar el torch que trae su imagen y empaquetar offline lo que falte, sobre todo `dgl` para CUDA, que ms-pred necesita. El entorno de ms-pred en yuca (`$CASMI_ROOT/mspred-venv-b`) es de CPU, con torch 2.2.1 y dgl 2.1.0.
- **Los aductos.** ICEBERG cubre el ~59 % de las filas y el resto queda en NaN. Eso está bien: el ranker ya maneja faltantes.
- **Lo lento de Kaggle.** Kaggle es ~6.5–9× más lento que yuca en CPU. Mide el tiempo pronto, con un kernel mínimo, antes de integrar todo.

## Orden sugerido (cada paso, una pregunta)

1. **Kernel mínimo con GPU.** ¿Carga torch con CUDA? ¿Importa ms-pred y dgl offline? ¿Cuánto tarda una predicción de ICEBERG en una T4?
2. **Con ese número:** ¿qué K cabe en el presupuesto? Si K ≥ 50, sigue. Si no, avisa: igual conviene otro modelo.
3. **Integrar la etapa** en `infer.py`. Ya existe apagada: es la composición «leader-safe», que solo reordena los lugares 2–25.
4. **Paridad, tiempo total y `submission valid`** en el log del kernel.

## Reglas que no se negocian

- Están en `CLAUDE.md`. Nada de Python en el login de yuca: todo va por `sbatch`.
- No se borra nada: lo que sobre va a `_to_delete/`.
- Todo artefacto sale de código del repo y de datos permitidos.
- Los recursos externos nuevos se consultan antes con jcastro y se registran en `data/external/SOURCES.md`.
- Se trabaja en una rama `gcons/<tema>` con PR contra `fase2`.
