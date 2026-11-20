# Ruta 3 híbrida — diseño y hoja de ruta (CASMI 2026)

Fecha: 2026-11-19 · Deadline final: 2026-12-14 23:59 UTC (25 días) · Evidencia: `research/analisis_notebooks.md`, `research/forum_digest.md`, `research/github_sota.md`.

## Tesis
Reconstruir con código propio y reproducible la arquitectura que el monocultivo público ya validó (librería espectral → recuperación por masa/fórmula en PubChem∪COCONUT → encoder espectro→estructura → ranker con prior de popularidad → re-orden con forward model), y añadir las señales nuevas donde está el margen restante: (a) discriminar isómeros de igual fórmula (~95% del gap de Clase 2), (b) generar candidatos para Clase 3, (c) propagación transductiva entre espectros del test (permitida, hilo 752297).

## Decisiones fijas
1. **Reproducibilidad total.** Todo artefacto (pool de candidatos, librería, pesos, tablas) se genera con un script de este repo desde datos públicos permitidos, con URL y fecha en `data/external/SOURCES.md`. No se cargan intermedios de otros participantes (riesgo de eliminación del LB: hilos 748882, 756893). Pesos públicos de terceros solo si su código de entrenamiento es público y el host lo aceptó (FRIGID: sí; ICEBERG/ms-pred: verificar datos de entrenamiento). NIST prohibido.
2. **Validación local antes que LB.** El LB público (~125 moléculas, 1 molécula ≈ 0.004) no sirve para decidir cambios < 0.03. Todo cambio se decide con el arnés local de tres escenarios (Clase 1/2/3) descrito en el Plan 1. Una submission al LB por cambio grande, no por knob.
3. **Cómputo.** Local: Ryzen 7 5700U, 16 hilos, 14 GB RAM, sin GPU, 23 GB de disco libre → desarrollo, construcción de datos y validación en CPU con streaming. GPU (entrenamiento e inferencia): Kaggle vía `kaggle kernels push`, cuota ~30 h/semana (~100 h totales). Inferencia final ≤ 9 h, internet off.
4. **Dos submissions finales.** (A) la mejor por validación local, 100% reproducible; (B) la mejor por LB público, también 100% reproducible. No se elige ninguna que dependa de intermedios ajenos.

## Fases
| Fase | Días | Entregable | Criterio de salida |
|---|---|---|---|
| 1 Fundaciones | 11-19 → 11-24 | Métrica, arnés de validación, pool PubChem∪COCONUT con prior propio, búsqueda en librería, ranker base, notebook de inferencia en Kaggle | Primera submission propia aceptada; MRR local por clase registrado |
| 2 Encoder + ranker | 11-25 → 11-30 | Encoder de picos (transformer) multi-cabeza: fingerprint + InfoNCE contra encoder de estructura, entrenado en Kaggle GPU; LightGBM LambdaRank con features (coseno, sim. FP, pop, error de masa, aducto, NP) | Clase 2 local ≥ +0.10 sobre la Fase 1 |
| 3 Isómeros + red | 12-01 → 12-05 | Juez intra-fórmula con forward model (ICEBERG o FraGNNet según licencia) + red test-test (coseno modificado ≥0.6, voto Tanimoto) | Ganancia local en pares de igual fórmula; sin pérdida en Clase 1 |
| 4 Clase 3 | 12-06 → 12-10 | FRIGID condicionado por fórmula + generación de análogos con más padres, filtrada por FP/forward | Clase 3 local > 0 sin dañar Clase 1/2 |
| 5 Cierre | 12-11 → 12-14 | Ensamble, presupuesto de tiempo ≤ 9 h, selección de las 2 finales | Dos versiones reproducibles seleccionadas |

Cada fase tiene su propio plan en `docs/superpowers/plans/`, escrito al cerrar la anterior con sus números.

## Correcciones de datos conocidas
- Restar 0.000548 Da a `precursor_mz` y `ms2_mzs` de `ingest_lib == 'enveda-180'` en modo positivo (offset de un electrón corregido solo en el test oculto; hilos 743395, 748882).
- Deduplicar e indexar por la clave de la métrica (InChIKey14 tras `RemoveStereochemistry` + `TautomerEnumerator`), no por la columna `inchikey14` de train.
- No usar `enveda-np-examples` como validación aislada: sus 250 estructuras tienen ~55k espectros en otras librerías (hilo 741597).

## Sesgos conocidos del arnés local (revisión final de la Fase 1)
- En las Clases 2 y 3 la verdad siempre es una estructura de train y de COCONUT. `in_train` es una fuga perfecta y **nunca** puede ser feature; lo protege el test `test_ranking_ignores_in_train_flag`. Las ganancias por pesos de `in_coconut` son optimistas.
- Las Clases 2 y 3 se consultan con espectros Orbitrap/QTOF; el test oculto es 100% timsTOF.
