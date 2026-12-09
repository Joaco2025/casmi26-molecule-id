# Verificación de candidato: `v2026-11-30-gpu-fase3g-ice-ens4`

**Veredicto: NO LISTO**

Generado 2026-11-30T17:42:29.814383+00:00 (día UTC 2026-11-30) por `scripts/verify_candidate.py`. Elegir las 2 finales sigue siendo decisión del usuario; este script no envía.

| | comprobación | detalle |
|---|---|---|
| ✅ | tests | 785 passed, 0 failed, 0 errors (commit f59ef32, kaggle-gpu-assets-clean_2251335.out) |
| ✅ | code_parity | assets/code/{casmi,scripts} idéntico al repo |
| ✅ | model_parity | 11 archivos de ltr_gen_sel_v5_ens4_r500_pfxnone idénticos en assets/ltr_gen |
| ✅ | local_inference | `submission valid`, rows=400, ranker=ltr_gen, 0 WARNING inesperados (commit f59ef32, casmi-timing-gen_2251336.out) |
| ✅ | prior_parity | log: {'prefix': 'none'}; prior.json: {'prefix': 'none'} |
| ✅ | timing | 724 s en yuca × 9 = 6,516 s proyectados en Kaggle (tope 25,920 s) |
| ❌ | motive | Δ medido contra v2026-11-27-gpu-fase3g-ice, pero la mejor enviada es  (0.511). IC > 0: v2h:c1 +0.012 [+0.003, +0.021], v2h:c2b +0.043 [+0.031, +0.055], v31:c2q +0.050 [+0.032, +0.067]; guardas: v2h:c1 +0.012 [+0.003, +0.021]; v31:c1 +0.005 [-0.009, +0.018]; v2h:c2 +0.004 [-0.006, +0.015] |
| ✅ | not_repeated | contenido distinto de las 12 versiones enviadas presentes en disco |
| ❌ | registered | v2026-11-30-gpu-fase3g-ice-ens4 no aparece en lb_log.md: anótalo antes de enviar |
| ❌ | reserve | 4 envíos hoy (2026-11-30 UTC) en lb_log (1 pendientes); este sería el 5.º (tope de Claude: 3). Cuenta oficial: `competitions submissions` |
| ⏳ | kernel_log | falta el log del kernel en Kaggle (jobs/kaggle_kernel_run.slurm) |
