# Verificación de candidato: `v2026-11-25-fase3h-mixnph`

**Veredicto: NO LISTO**

Generado 2026-11-26T04:16:55.626324+00:00 (día UTC 2026-11-26) por `scripts/verify_candidate.py`. Elegir las 2 finales sigue siendo decisión del usuario; este script no envía.

| | comprobación | detalle |
|---|---|---|
| ✅ | tests | 482 passed, 0 failed, 0 errors (commit 34913f3, t-full_2249064.out) |
| ✅ | code_parity | assets/code/{casmi,scripts} idéntico al repo |
| ✅ | model_parity | 11 archivos de ltr_gen_sel_v3_mix_nph_r500_pfxnone idénticos en assets/ltr_gen |
| ✅ | local_inference | `submission valid`, rows=400, ranker=ltr_gen, 0 WARNING inesperados (commit 34913f3, inf-mixnph_2249062.out) |
| ✅ | prior_parity | log: {'prefix': 'none'}; prior.json: {'prefix': 'none'} |
| ✅ | timing | 597 s en yuca × 9 = 5,373 s proyectados en Kaggle (tope 25,920 s) |
| ❌ | motive | vs v2026-11-25-fase3g-mixr500 (0.346): ninguna clase del arnés con IC > 0. IC > 0: ninguna; guardas: v2h:c1 -0.005 [-0.013, +0.002]; v31:c1 -0.006 [-0.013, +0.002]; v2h:c2 +0.009 [-0.000, +0.018] |
| ❌ | not_repeated | v2026-11-25-fase3h-mixnph ya tiene score en lb_log |
| ✅ | registered | fila en lb_log.md: 2026-11-26, ref 58920399 |
| ✅ | reserve | 1 envíos hoy (2026-11-26 UTC) en lb_log (1 pendientes); este sería el 2.º (tope de Claude: 3). Cuenta oficial: `competitions submissions` |
| ✅ | kernel_log | `submission valid`, ranker=ltr_gen, prior={'prefix': 'none'}, 5217 s en Kaggle |
