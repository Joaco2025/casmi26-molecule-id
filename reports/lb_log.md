# Registro de submissions al leaderboard

| fecha (UTC) | ref | kernel | qué es | público | local (c1 / c2 / c3 / media) |
|---|---|---|---|---|---|
| 2026-11-20 05:36 | 58597662 | jqnx25/casmi26-ruta3-infer v2 | Fase 1: búsqueda en librería + pool COCONUT∪train (sin PubChem), tau 0.8, commit 2cfb177 | **0.166** | 0.915 / 0.127 / 0 / 0.347 |
| 2026-11-20 21:34 | 58636666 | jqnx25/casmi26-ruta3-infer (dataset v20261120-analog10) | Fase 1.5: análogos espectrales `pop=1,coconut=0,lib=2,analog=10`, mismo pool reducido, tau 0.8, commit d4e3e02 | **0.227** | 0.918 / 0.396 / 0 / c2b 0.465; `mrr_lb_est` 0.356 (job 2246790) |
| 2026-11-21 10:21 | 58662021 | jqnx25/casmi26-ruta3-infer (dataset v20261121-full-analog100) | Fase 1.5 con pool completo (PubChem + COCONUT + train, 92 M): `pop=1,coconut=0,lib=2,analog=100`, tau 0.8, commit f42b3a7 | **0.250** | 0.914 / 0.458 / 0 / c2b 0.485; `mrr_lb_est` 0.365 (job 2247012) |
| 2026-11-22 17:46 | 58734378 | jqnx25/casmi26-ruta3-infer v5 (dataset v2026-11-21-fase2b, enviado desde yuca, job 2247545) | Fase 2b: ranker LTR `ltr_enc` (encoder) → `ltr` → regla, pool completo, `analog=100`, tau 0.8, commit 72e7318. Log del kernel: `ranker=ltr_enc encoder=on`, `analogs=on`, `submission valid` | **0.293** | `mrr_lb_est` 0.4095 std / 0.4105 honest; proyección era ~0.263 (`reports/fase2_ledger.md`) |
| 2026-11-22 22:09 | 58744287 | jqnx25/casmi26-ruta3-infer v6 (dataset v2026-11-22-fase3a, job de empaquetado 2247938, enviado desde yuca, job 2247989) | Fase 3a: ranker `ltr_gen` G-nopop (candidatos generados, `time_budget` 5 s, `top_n` 200) con respaldo `ltr_enc`, pool completo, `analog=100`, commit b1720b6. Log del kernel: `ranker=ltr_gen encoder=on`, `analogs=on`, `submission valid`, **4,338 s para las 400 visibles** (yuca: 672 s) | **0.275** | proyección G-nopop ≈ 0.33 (`reports/fase3_ltr_gen.md`) |
| 2026-11-23 13:45 | 58780886 | jqnx25/casmi26-ruta3-infer v7 (dataset v2026-11-23-fase3b-popfrag2, job de empaquetado 2248087) | Fase 3b: `ltr_gen` G-frag-top100 **con pop** (`ltr_gen_frag_v2_pop_top100`: candidatos generados + rescoring de fragmentos top-100) con respaldo `ltr_enc`, sin de novo, pool completo, `analog=100`, commit 5bfccff. **Enviado por orden expresa del usuario**: no cumplía la regla automática (c2pop ≈ −0.02 vs M2, Δ sin IC, paridad/timing de la variante pop sin medir). Log del kernel (job 2248113): `ranker=ltr_gen encoder=on`, `frag=top100 de_novo=off`, `analogs=on`, `submission valid`, sin `WARNING fallback`, **3,012 s para las 400 visibles** | **0.301** | c1 0.949 / c2′ 0.391 / c2″ 0.451 / c3 0.086; lb_v31 0.3745 (+0.055 vs M2); esperado ≈ 0.30–0.35 (tablero `reports/fase3_portfolio.md`) |
| 2026-11-23 19:17 | 58792113 | jqnx25/casmi26-ruta3-infer v8 (dataset v2026-11-23-fase3c-selG, job de empaquetado 2248189; enviado desde yuca, job 2248195) | Fase 3c: línea base 0.301 (G con pop + frag top-100) con **selección ampliada de candidatos** (regla-500 ∪ COCONUT ∪ encoder, K = 800) y reentrenada sobre ella (`ltr_gen_sel_v1_pop_top100`), commit 409ddcb (cierre fd32bde). **Enviado por orden expresa del usuario** (sesión "cartera"). Log del kernel v8: `ranker=ltr_gen`, `candidate selection: (500, 800, True)`, `submission valid`, 2,037 s para las 400 visibles, sin caídas a respaldo. Δ pesos v3.2 vs 0.301 = +0.0109 [+0.0078, +0.0138], confirmado en semillas reservadas +0.0138 [+0.0098, +0.0182]; c1 −0.004 n.s.; c2pop 0.5945 vs ~0.595 (no pareado); paridad exacta (job 2248179), `infer.py --local` limpio (2248182), timing = base (586 vs 582 s en yuca) | **0.320** | c1 0.9455 / c2′ 0.440 / c2″ 0.519 / c3 0.091; esperado ≈ 0.31 (0.29–0.33) (`reports/fase3_portfolio_informe.md`) |
| 2026-11-24 01:33 | 58804671 | jqnx25/casmi26-ruta3-infer v9 (dataset v2026-11-23-fase3d-cocofirst, job de empaquetado 2248209; kernel 2,089 s en Kaggle, log limpio, job 2248241; enviado job 2248242) | **Diagnóstico** (aprobado por el usuario, "va"): misma submission que 0.320 (selG) con un solo cambio, `prior.json` `{"coconut_first": true}` (en el orden final, los miembros de COCONUT van por encima del resto), modelo `ltr_gen_sel_v1_pop_top100_cocofirst`, commit 254bff3. Decisión que resuelve: si las verdades de clase 2 del test son mayoritariamente miembros de COCONUT (≤ 0.29 cierra la vía del pool de productos naturales; ≥ 0.32 la abre). No es candidato a final. Verificado: `infer.py --local` con `prior: {'coconut_first': True}`, `submission valid`, 607 s en yuca (job 2248210) | **0.310** | arnés (job 2248203) vs selG: c1 +0.000, c2′ +0.052, c2″ −0.456, c3 −0.073; pesos v3.2 −0.029. Esperado ≈ 0.29 o ≥ 0.32 según la hipótesis |
| 2026-11-24 14:35 | 58834990 | jqnx25/casmi26-ruta3-infer v10 (dataset v2026-11-24-fase3e-noprefix, job de empaquetado 2248384; kernel 2,102 s en Kaggle, log limpio, job 2248405; enviado job 2248408) | Fase 3e: base 0.320 (selG) con un solo cambio, `prior.json` `{"prefix": "none"}` (se quita el prefijo forzado de hits de librería con coseno ≥ 0.8; el ranker ordena todo), modelo `ltr_gen_sel_v1_pop_top100_pfxnone`, commit bf5900a (traspaso 261a73b). Enviado por la regla automática: Δ vs base offline 5 semillas c1 +0.038 [+0.022, +0.056], c2′ +0.024 [+0.017, +0.031], c2″ +0.039 [+0.031, +0.049], c3 +0.010 [+0.006, +0.014]; reservadas s3–4 +0.037 / +0.019 / +0.036 / +0.010; c1 fuera de fold +0.010; c2pop v2h 0.747 → 0.838 (en muestra). `infer.py --local` limpio, 587 s (job 2248385); 458 tests (2248386) | **0.321** | pesos v3.2 sin c2pop +0.0117; esperado 0.335–0.35 (`reports/auditoria_2026-11-24.md`) |

## Lectura Fase 3e sin prefijo (0.320 → 0.321)

- +0.001 frente a selG: nulo. Se esperaba +0.015 a +0.03 (pesos v3.2 +0.0117; IC > 0 en todas las clases del arnés, en las semillas reservadas y +0.13 en el panel np2). Con sd ≈ 0.02 por Δ pareada, el resultado es compatible con una ganancia real de hasta ~+0.02, pero no la confirma.
- Lectura: en el oculto, quitar el prefijo apenas cambia el top. Lo más probable es que cuando hay un hit de librería con coseno ≥ 0.8, el ranker ya lo ponía arriba (el cambio solo afecta al orden entre varios hits o a hits que el ranker relega), y esos casos son pocos en el test real. La ganancia del arnés se concentra donde el arnés oculta la verdad pero deja estructuras parecidas con espectro: un artefacto que el test oculto reproduce menos. Tampoco hace daño: se puede mantener (es la política más simple) o volver al prefijo sin coste.
- Ojo para quien decide: es la segunda vez seguida que una ganancia de c2′/c2″ del arnés llega a ~0 al público (selG sí llegó). El panel np2 (+0.13) tampoco predijo el LB aquí.
- Kernel v10: 2,102 s en Kaggle para las 400 visibles, log limpio (`prior: {'prefix': 'none'}`, `submission valid`). El oculto se puntuó en ~1 h.

## Lectura diagnóstico COCONUT primero (0.320 → 0.310)

- −0.010 frente a la base selG. Las hipótesis eran ≈ 0.29 (parte apreciable de verdades de clase 2 solo-PubChem; pesos v3.2: −0.029) y ≥ 0.32 (casi todas en COCONUT). Salió en medio, a ~1 sd de cada una: informativo, no concluyente.
- Lectura: el orden lexicográfico "COCONUT primero" no mejora el público, así que hay verdades de clase 2 fuera de COCONUT que se pierden al relegarlas. Pero la pérdida es un tercio de lo que preveían los pesos v3.2, así que la fracción solo-PubChem parece menor de lo supuesto (o lo que se pierde en c3 por relegar generados pesa poco).
- Para quien decide: no adoptar COCONUT primero como orden duro. La vía de productos naturales queda abierta solo como prior suave o como canal mezclado, no como pool único.
- Kernel v9: 2,089 s en Kaggle para las 400 visibles, log limpio (`prior: {'coconut_first': True}`, `submission valid`). Puntuar el oculto tardó ~1 h. El job que vigilaba el kernel se colgó 4 h en una consulta de estado; `jobs/kaggle_kernel_run.slurm` lleva ahora timeout por consulta.

## Lectura Fase 3c selG (0.301 → 0.320)

- Nuevo mejor público: **+0.019** sobre la línea base (popfrag2), con un solo cambio (selección ampliada de candidatos + reentreno sobre ella).
- **Signo acertado y magnitud dentro de lo esperado.** Con pesos v3.2 (sin c2 popular) el arnés daba +0.011 [+0.008, +0.014] en las semillas de elección y +0.014 [+0.010, +0.018] en las reservadas; el rango previsto era 0.29–0.33. Con pesos v3.1 daba +0.034 a +0.043: llegó la mitad. El ruido de una Δ pareada es sd ≈ 0.02, así que el dato no distingue entre los dos juegos de pesos, pero +0.019 es la Δ más grande entre dos submissions consecutivas desde la Fase 2b.
- Encaja con el diagnóstico: el límite era de recall (el 29–31 % de las verdades de clase 2 no llegaba al ranker con el corte de 500 filas por la regla).
- Kaggle: 2,037 s para las 400 visibles (la línea base, 3,012 s); el oculto se puntuó en ~55 min. Sin caídas a respaldo.
- Enviado por orden expresa del usuario (sesión "cartera").

## Lectura Fase 3b popfrag2 (0.293 → 0.301)

- Nuevo mejor público, pero +0.008 sobre M2 está dentro del ruido (sd ≈ 0.02 por Δ pareada). Queda en el borde bajo de lo esperado (0.30–0.35): el +0.055 de lb_v31 llegó al LB en ~15 %.
- Encaja con la lectura de 3a: G con pop recupera el c2 popular que G-nopop perdía (0.275 → 0.301, +0.026), y los fragmentos no restan. El arnés v3.1 sigue sobreestimando la ganancia; el v3.2 (con c2pop) proyectaba algo cercano a M2, que es lo que salió.
- Timing: 3,012 s en Kaggle para las 400 visibles (fase 3a: 4,338 s), sin caídas a respaldo. El oculto se puntuó en ~1 h 50 min.
- Enviado por orden expresa del usuario; la regla automática no se cumplía (c2pop ≈ −0.02 vs M2, Δ sin IC).

## Lectura Fase 3a (0.293 → 0.275)

- −0.018 frente a M2 (Fase 2b), cuando el arnés v3.1 esperaba +0.022 (proyección ≈ 0.33). Error de signo; con sd ≈ 0.02 por Δ pareada, p ≈ 0.02–0.04 (`reports/harness_v3.md` §v3.2).
- Diagnóstico (otra sesión): quitar `pop` cuesta −0.085 en c2 popular y −0.013 en c1; el test oculto parece tener ~20 % de c2 popular, que v3.1 no medía. Recomendación vigente: G **con** pop.
- El kernel tardó 4,338 s en Kaggle para las 400 visibles (672 s en yuca, ~6.5× más lento). No se comprobó si en el test oculto el presupuesto de generación cayó a `ltr_enc`.

## Lectura Fase 2b (0.250 → 0.293)

- +0.043 sobre el pool completo con la regla, por encima de la proyección (~0.263, que suponía que solo ~30 % de la ganancia local llega al LB). Local `mrr_lb_est` +0.045 (0.365 → 0.4095): esta vez el LB subió casi lo mismo que el arnés.
- Primera submission enviada íntegramente desde yuca (`jobs/kaggle_cli.slurm`, `jobs/kaggle_kernel_run.slurm`, `jobs/kaggle_wait_submission.slurm`). El kernel tardó ~50 min en Kaggle.

## Lectura pool completo (0.227 → 0.250)

- +0.023 sobre el pool reducido, en la parte baja de la proyección (~0.26, rango 0.22–0.31). Frente a la Fase 1 (0.166): +0.084.
- Local: `mrr_lb_est` +0.009 (0.356 → 0.365) y c2 +0.062 (0.396 → 0.458); el público subió más que el estimado, consistente con que PubChem además vuelve alcanzables moléculas que con el pool reducido eran Clase 3 (el arnés no lo mide).
- Siguiente: Fase 2 (ranker aprendido + encoder) para ordenar isómeros de igual fórmula; prompt en `docs/prompts/fase2_prompt.md`.

## Lectura Fase 1.5 (0.166 → 0.227)

- Los análogos mejoran el test oculto: +0.061 con el mismo pool. Es la primera mejora real sobre la Fase 1.
- Se tradujo cerca del 30% de la ganancia local: `mrr_lb_est` pasó de 0.152 (config Fase 1) a 0.356 (+0.204), y el público solo +0.061. La proyección era ~0.30 (rango 0.22–0.36); quedó en el borde bajo.
- Lectura: la clase 2b del arnés sobreestima cuánto se parecen las consultas reales a la librería (vecinos más lejanos en timsTOF o menos estructuras de serie compartidas). El arnés acierta la dirección, pero no la magnitud, de los análogos.
- Siguiente: recalibrar con el pool completo (PubChem, `pop` > 0) y bajar el peso que el arnés da a 2b al proyectar.

## Lectura

El local da 0.347 con las tres clases pesadas por igual; el público da 0.166. Si la Clase 1 rindiera en el test oculto como en local (~0.9) y el resto como la Clase 2 local (~0.13), el 0.166 implicaría que **solo ~5–10% del test público es Clase 1**. Dos cosas pueden explicarlo, y probablemente pesan ambas:

- el test oculto es casi todo Clase 2/3;
- la búsqueda en librería rinde peor en el timsTOF real que en enveda-np-examples.

Consecuencia para la Fase 2: el margen está en las Clases 2 y 3. Para la 2 hace falta el pool completo con el prior de PubChem y un ranker aprendido; para la 3, generación de candidatos. Más precisión en la Clase 1 apenas mueve el score. Como referencia, los notebooks públicos más simples (cosine baseline) marcaban ~0.33 y el monocultivo ~0.495.
