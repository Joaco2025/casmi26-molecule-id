# Apuesta para gcons: segundo motor + fusión por rango (2026-11-28)

Para empezar, lee `docs/COLABORAR_GCONS.md` (accesos y reglas) y `research/inventario_receta_publica_2026-11-28.md` (por qué esta apuesta, sobre todo §2 y §5).

## Por qué

- **La receta pública tiene la misma clase de piezas que nosotros** (pool, ranker, PubChem, ICEBERG), pero las **combina** de otra forma. Su notebook base subió de 0.366 a 0.455 sobre todo por la arquitectura de ensamble, no por modelos mejores:
  - **v21:** fusión con un segundo motor independiente, +0.015.
  - **v43 (E006):** fusión por identidad de la métrica, +0.018.
  - **v48–49:** reglas de puesto fijo (líder del motor 2 en el rank 2; promoción de PubChem), +0.006.
- **Nuestro 0.353** es un solo motor (LTR `ltr_gen`) más la etapa ICEBERG. Se parece a su v17 (0.366).
- **Lo que no se puede copiar:** su segundo motor (BIO + AFIX) usa tablas sin código generador (`prvsiyan/casmi26-ranker-features`, `megayak/casmi26-simulated-ranker-rows`), y el host las declaró no reproducibles. **El segundo motor tiene que ser nuestro.**

## La idea

1. **Segundo motor:** una lista de 25–40 candidatos por molécula, ordenada con una señal **distinta** a la del LTR, para que los errores no estén correlacionados. Opciones, de la más barata a la más cara:
   - (a) **Propagación de análogos:** espectros de train parecidos a la consulta (coseno modificado), y luego candidatos ordenados por similitud de estructura con esos análogos, ponderada por la similitud espectral. La idea es la de `prvsiyan/analog-propagation-casmi-2026-baseline` (Apache-2.0, en `research/notebooks/`); el código se escribe nuestro, en `casmi/`. Ya hay piezas en `casmi/analogs.py`.
   - (b) **Huella sola:** orden por similitud entre la huella predicha por nuestro encoder (`casmi/fencoder*.py`) y la huella de cada candidato, sin popularidad.
   - (c) Cualquiera de las dos sobre un **pool más ancho**: PubChemLite, ChEBI y LIPID MAPS. El usuario aprobó traerlos el 2026-11-28, y esta sesión los descarga y los registra en `data/external/SOURCES.md`.
2. **Fusión por rango recíproco** con colapso por identidad de la métrica (InChIKey14 tras la canonicalización de tautómeros de `casmi.metric`):
   `s(c) = 1/(3 + r1(c)) + w2/(3 + r2(c))`, con `w2` alrededor de 0.6, y 0 para la lista en que el candidato no aparece. Las 40 mejores identidades siguen a la etapa ICEBERG (y GLACIER, si pasa su medición).
3. **Reglas de puesto fijo**, que se miden una por una:
   - el líder del motor 2 va al rank 2, salvo que ya sea el rank 1;
   - el rank 1 del motor 1 queda bloqueado salvo evidencia fuerte;
   - candidatos de PubChem intercalados en los ranks 2, 4, 6…

## Qué es «hecho»

1. **Motor 2 fuera de fold** en los mismos exports y pliegues que el ranker de producción:
   - las exports son `runs/2248346/topn` (v3.1) y `runs/2248731/topn` (v2h), más el panel np2 en `runs/2248922/topn`;
   - los scores fuera de fold del motor 1 están en `runs/2250563/oof.parquet` (columna `cv`);
   - todo componente aprendido respeta las exclusiones por identidad (`data/artifacts/encoder_excl_v31.json`).
2. **Medición en el arnés:** MRR por clase, estimador v3.2 y Δ pareado con IC por bootstrap contra el motor 1 solo. El patrón está en `scripts/iceberg_fuse_oof.py`: un barrido de `w2` y de las reglas.
3. **Criterio:** el límite inferior del IC de Δ v3.2 es > 0, y ni c1 ni c2 popular empeoran (regla de `CLAUDE.md`).
4. **Si pasa:** integración en `kaggle/inference_gpu/` (el kernel del 0.353) detrás de un interruptor, paridad yuca ↔ Kaggle, tiempo dentro del presupuesto y `submission valid`. **Nada de envíos:** se deja el zip y se coordina con jcastro.

## Dificultades que ya conocemos

- **«Cambiar entradas calibradas pierde».** Esa es la lección del foro y de nuestro inventario §4. Mide siempre contra el mismo motor 1 y las mismas filas, y no ajustes perillas con el tablero.
- **El arnés y el público no siempre coinciden.** El panel np2 dio +0.063 y en el público −0.003. Por eso se reportan c2′ y c2 popular por separado.
- **Las c2′ de v3.1 son Orbitrap/QTOF; el examen es timsTOF.** Reporta también el panel np2 y las clases timsTOF de v2h (c1, c2b).
- **Más catálogos meten más competidores.** El propio autor de la receta avisa que cada catálogo que se añade también desplaza respuestas correctas. Mide en c1 y c2 popular que no se caigan.

## Reglas que no se negocian

- Están en `CLAUDE.md`. Nada de Python en el login de yuca: todo va por `sbatch`. Los jobs con DataLoader de varios workers usan `TMPDIR` en `/tmp` local (ver `jobs/casmi_iceberg_finetune.slurm`).
- No se borra nada: lo que sobre va a `_to_delete/`.
- Todo artefacto sale de código del repo y de datos permitidos. **Nada de pesos, tablas ni pools de otros participantes.** Las ideas sí, reimplementadas.
- Los recursos externos nuevos se consultan antes con jcastro y se registran en `data/external/SOURCES.md`.
- Se trabaja en una rama `gcons/<tema>` con PR contra `fase2`.
