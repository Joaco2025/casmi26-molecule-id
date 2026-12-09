# Verificación de candidato: `v2026-11-30-gpu-fase3g-ice-twinsM2`

**Veredicto: NO LISTO**

Generado 2026-11-30T02:35:12.821596+00:00 (día UTC 2026-11-30) por `scripts/verify_candidate.py`. Elegir las 2 finales sigue siendo decisión del usuario; este script no envía.

| | comprobación | detalle |
|---|---|---|
| ✅ | tests | 661 passed, 0 failed, 0 errors (commit 1168657, kaggle-gpu-assets-clean_2251061.out) |
| ✅ | code_parity | assets/code/{casmi,scripts} idéntico al repo |
| ✅ | model_parity | 12 archivos de ltr_gen_sel_v4_mix_r500_pfxnone_twinsM2 idénticos en assets/ltr_gen |
| ✅ | local_inference | `submission valid`, rows=400, ranker=ltr_gen, 0 WARNING inesperados (commit 1168657, inf-twinsM2-clean_2251064.out) |
| ✅ | prior_parity | log: {'prefix': 'none'}; prior.json: {'prefix': 'none'} |
| ✅ | timing | 620 s en yuca × 9 = 5,580 s proyectados en Kaggle (tope 25,920 s) |
| ✅ | motive | vs v2026-11-27-gpu-fase3g-ice (0.353): IC > 0: v2h:c2 +0.012 [+0.003, +0.023]; guardas: v2h:c1 +0.007 [-0.000, +0.015]; v31:c1 +0.001 [-0.008, +0.011]; v2h:c2 +0.012 [+0.003, +0.023] |
| ✅ | not_repeated | contenido distinto de las 12 versiones enviadas presentes en disco |
| ❌ | registered | v2026-11-30-gpu-fase3g-ice-twinsM2 no aparece en lb_log.md: anótalo antes de enviar |
| ✅ | reserve | 1 envíos hoy (2026-11-30 UTC) en lb_log (1 pendientes); este sería el 2.º (tope de Claude: 3). Cuenta oficial: `competitions submissions` |
| ⏳ | kernel_log | falta el log del kernel en Kaggle (jobs/kaggle_kernel_run.slurm) |
