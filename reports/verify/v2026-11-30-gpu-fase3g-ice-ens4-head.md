# Verificación de candidato: `v2026-11-30-gpu-fase3g-ice-ens4-head`

**Veredicto: NO LISTO**

Generado 2026-12-01T04:21:06.841997+00:00 (día UTC 2026-12-01) por `scripts/verify_candidate.py`. Elegir las 2 finales sigue siendo decisión del usuario; este script no envía.

| | comprobación | detalle |
|---|---|---|
| ✅ | tests | 785 passed, 0 failed, 0 errors (commit f59ef32, kaggle-gpu-assets-clean_2251428.out) |
| ❌ | code_parity | casmi/gen_rank.py distinto, casmi/select.py distinto, scripts/export_topn_v31.py distinto, scripts/ltr_union_cv.py distinto, scripts/rrf_two_engines.py distinto |
| ✅ | model_parity | 11 archivos de ltr_gen_sel_v5_ens4_r500_pfxnone idénticos en assets/ltr_gen |
| ✅ | local_inference | `submission valid`, rows=400, ranker=ltr_gen, 0 WARNING inesperados (commit f59ef32, casmi-infer-head_2251432.out) |
| ✅ | prior_parity | log: {'prefix': 'none'}; prior.json: {'prefix': 'none'} |
| ✅ | timing | 1899 s en yuca × 9 = 17,091 s proyectados en Kaggle (tope 25,920 s) |
| ❌ | motive | Δ medido contra v2026-11-30-gpu-fase3g-ice-head, pero la mejor enviada es  (0.511). IC > 0: v2h:c1 +0.011 [+0.002, +0.023], v2h:c2 +0.018 [+0.001, +0.035], v2h:c2b +0.035 [+0.013, +0.057], v31:c2q +0.053 [+0.024, +0.082]; guardas: v2h:c1 +0.011 [+0.002, +0.023]; v31:c1 +0.004 [-0.009, +0.016]; v2h:c2 +0.018 [+0.001, +0.035] |
| ✅ | not_repeated | contenido distinto de las 12 versiones enviadas presentes en disco |
| ❌ | registered | v2026-11-30-gpu-fase3g-ice-ens4-head no aparece en lb_log.md: anótalo antes de enviar |
| ❌ | reserve | 3 envíos hoy (2026-12-01 UTC) en lb_log (3 pendientes); este sería el 4.º (tope de Claude: 3). Cuenta oficial: `competitions submissions` |
| ⏳ | kernel_log | falta el log del kernel en Kaggle (jobs/kaggle_kernel_run.slurm) |
