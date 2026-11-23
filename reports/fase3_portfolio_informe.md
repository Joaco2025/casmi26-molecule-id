# Cartera hacia 0.40 — informe de cierre de ronda (2026-11-23)

**Resultado.** No se llega a 0.400. El mejor zip verificado es `fase3c-selG` (ranker con selección ampliada de candidatos), con proyección al público de **≈ 0.31** (0.301 + 0.011 a 0.014; el límite inferior del IC queda por encima del mejor público actual). Tablero completo: `reports/fase3_portfolio.md`.

## El zip

- **Archivo:** `runs/2248189/casmi26_submission_v2026-11-23-fase3c-selG.zip` (assets `kaggle/assets/v2026-11-23-fase3c-selG`, modelo `data/artifacts/ltr_gen_sel_v1_pop_top100`).
- **Qué es:** la línea base (0.301 público: G con popularidad + fragmentos top-100) con un solo cambio: el ranker ya no puntúa "las 500 primeras filas por la regla" de la ventana de masa, sino 800 filas elegidas como regla-500 ∪ miembros de COCONUT ∪ mayor similitud del encoder (`casmi/select.py`), y está reentrenado sobre esa misma selección (cadena `jobs/casmi_selG_chain.slurm`, job 2248137). Sin de novo, sin juez, sin recursos externos nuevos.
- **No enviado.** Enviar es decisión del usuario.

## Qué aporta cada pieza (arnés v3.1, IC95 por bootstrap pareado por clúster)

| pieza | c1 | c2′ | c2″ | c3 | Δ con pesos v3.2 (sin c2 popular) | en el zip |
|---|---|---|---|---|---|---|
| Selección + reentreno, semillas de elección 0–2 | −0.004 [−0.012, +0.000] | +0.056 [+0.036, +0.076] | +0.072 [+0.050, +0.095] | +0.005 | +0.0109 [+0.0078, +0.0138] | sí |
| Ídem, **semillas reservadas 3–4** (confirmación) | −0.004 [−0.014, +0.003] | +0.064 [+0.036, +0.093] | +0.096 [+0.066, +0.127] | +0.009 | **+0.0138 [+0.0098, +0.0182]** | sí |
| Juez de isómeros J512, peso 0.5, sobre lo anterior | −0.003 [−0.007, −0.000] | +0.022 [+0.011, +0.033] | +0.031 | +0.003 | ≈ +0.004 | no: baja c1; con el rank 1 bloqueado solo da c2′ +0.009 por ~95 min de kernel |
| ICEBERG (MassSpecGym) + juez, sobre la selección sin reentrenar | −0.002 (n.s.) | +0.032 [+0.020, +0.045] | +0.049 | +0.012 | ≈ +0.006 | no: 0.78 s por predicción en CPU no cabe en el kernel sin GPU |

- **c2 popular** (validación v2h, fuera de muestra, comparación no pareada): 0.5945 con selección frente a ~0.595 antes; c1 0.915 en ambos. No empeora.
- **Por qué funciona:** la ventana de masa tiene 5–9 mil candidatos y el corte anterior dejaba fuera al 29–31 % de las verdades de clase 2 (`scripts/recall_stages.py`); la selección sube ese recall a 87.5 % (c2′) y 90 % (c2″).

## Verificación

| comprobación | resultado |
|---|---|
| Paridad arnés ↔ función real de inferencia (`rank_molecule_gen`, job 2248179) | c1, c2′ y c2″ idénticas molécula a molécula; c3 difiere en 1 de 600 (presupuesto de tiempo de la generación) |
| Camino del kernel (`infer.py --local`, 4 CPU / 30 GB, job 2248182) | `ranker=ltr_gen`, `candidate selection: (500, 800, True)`, sin WARNING, `submission valid` |
| Timing | 586 s para las 400 visibles frente a 582 s de la línea base (job 2248183). La línea base tardó 3,012 s en Kaggle, así que se esperan ~50 min visibles y ~1 h 50 min en el oculto (límite 9 h) |
| Tests | suites de `infer`, `gen_rank`, `select`, `judge`: 52 en verde (job 2248174) |

## Sin verificar y riesgos

- **Magnitud en el público.** El arnés acertó el signo de la línea base pero solo llegó ~15 % de su ganancia (esperaba +0.055, llegó +0.008). Aquí se proyecta ya con pesos v3.2; aun así +0.011 es menor que el ruido de una submission (sd ≈ 0.02): el público puede salir entre ~0.29 y ~0.33.
- **c2 popular no está medido de forma pareada** sobre este modelo; solo la comparación no pareada de arriba.
- **c1 baja 0.004 en ambos conjuntos de semillas**, no significativo. Es casi una sola molécula (rr 1.00 → 0.09, mejor match de librería 0.36) que se repite entre semillas.
- **c2″ no representa al test** (son sintéticos de enveda-180); su +0.07–0.10 no debe contarse.
- **Suite completa de tests no ejecutada** tras los cambios en `gen_rank.py`, `infer.py` y `build_ltr_dataset.py` (solo las suites tocadas).

## Qué haría falta para cerrar la brecha a 0.40

Lo medido aquí (selección, juez, ICEBERG) son re-ordenaciones del mismo conjunto de candidatos y suman ~+0.02. La brecha con el linaje público (0.505) es de base, no de capas:

1. **Clase 3 / moléculas fuera del pool.** 0.301 ≈ 0.135 de clase 1 + el resto; si la clase 2 real rinde como c2′ (~0.4) con ~40 % del test, el otro ~45 % nos da casi cero. El linaje público genera candidatos editando análogos espectrales con muchos más padres y los reordena con forward models. Nuestro c3 es 0.09 en el arnés y no sabemos cuánto llega al público: **una submission de diagnóstico cuya única diferencia sea c3** lo mediría.
2. **Canal de productos naturales como pool principal** (train + COCONUT + LOTUS/NPAtlas primero, PubChem como canal secundario). En el arnés sube c2′ a 0.49 pero hunde c2″, así que solo el leaderboard puede decidirlo: **otra submission de diagnóstico**. LOTUS y NPAtlas serían recursos externos nuevos (públicos, aprobados por el host en el foro).
3. **Kernel con GPU** para ICEBERG/GLACIER sobre todo el top y para el juez sin recortar, más los checkpoints que cubran todos los aductos (el de GLACIER de MassSpecGym solo admite [M+H]+; ICEBERG cubre el 59 % de las filas).
4. **Señales baratas del linaje que aún no tenemos** (las llevan otras sesiones según `reports/intel_competencia.md`): prior de producto natural frente a sintético, prior de aductos, overlay de la librería GNPS MULTIPLEX.

Familias cerradas en esta ronda: librerías MassBank/MoNA (solo ~1 % de identidades nuevas) y encoders nuevos con el ensemble s1+s2 (no concluyente; la ronda de 4 semillas, job 2248103, quedó sin evaluar). GLACIER (job 2248124) quedó sin evaluar.
