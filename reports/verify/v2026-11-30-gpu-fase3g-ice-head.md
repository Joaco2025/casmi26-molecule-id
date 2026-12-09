# Verificación de candidato: `v2026-11-30-gpu-fase3g-ice-head`

**Veredicto: NO LISTO**

Generado 2026-11-30T05:45:27.836206+00:00 (día UTC 2026-11-30) por `scripts/verify_candidate.py`. Elegir las 2 finales sigue siendo decisión del usuario; este script no envía.

| | comprobación | detalle |
|---|---|---|
| ✅ | tests | 726 passed, 0 failed, 0 errors (commit 5d4a411, kaggle-gpu-assets-head_2251195.out) |
| ✅ | code_parity | assets/code/{casmi,scripts} idéntico al repo |
| ✅ | model_parity | 11 archivos de ltr_gen_sel_v2_mix_r500_pfxnone idénticos en assets/ltr_gen |
| ✅ | local_inference | `submission valid`, rows=400, ranker=ltr_gen, 0 WARNING inesperados (commit None, log.txt) |
| ✅ | prior_parity | log: {'prefix': 'none'}; prior.json: {'prefix': 'none'} |
| ✅ | timing | 1741 s en yuca × 9 = 15,669 s proyectados en Kaggle (tope 25,920 s) |
| ✅ | motive | vs v2026-11-27-gpu-fase3g-ice (0.353): IC > 0: v2h:c2 +0.013 [+0.005, +0.022], v2h:c2b +0.009 [+0.000, +0.017], v31:c2q +0.010 [+0.001, +0.020]; guardas: v2h:c1 +0.003 [-0.000, +0.007]; v31:c1 +0.002 [-0.000, +0.006]; v2h:c2 +0.013 [+0.005, +0.022] |
| ✅ | not_repeated | contenido distinto de las 12 versiones enviadas presentes en disco |
| ❌ | registered | v2026-11-30-gpu-fase3g-ice-head no aparece en lb_log.md: anótalo antes de enviar |
| ❌ | reserve | 3 envíos hoy (2026-11-30 UTC) en lb_log (2 pendientes); este sería el 4.º (tope de Claude: 3). Cuenta oficial: `competitions submissions` |
| ⏳ | kernel_log | falta el log del kernel en Kaggle (jobs/kaggle_kernel_run.slurm) |
