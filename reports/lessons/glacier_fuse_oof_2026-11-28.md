# GLACIER en el reorden final (jobs 2250731–34, fusión 2250737), 2026-11-28

Δ pareado v3.2 contra la misma config solo con ICEBERG (8,450 preguntas fuera de fold; json en
`glacier_fuse_oof_2026-11-28.json`, tabla completa en `logs/casmi-py_2250737.out`).

## Con el puesto 1 bloqueado (lo que usa el 0.353: `lock_top50_lam0.5`)

| fusión | v3.2 Δ vs ICEBERG solo [IC95] | c1 Δ | c2pop Δ |
|---|---|---|---|
| blend 0.5 | +0.0003 [+0.0000, +0.0006] | +0.0005 | +0.0002 |
| blend 1 | +0.0005 [+0.0002, +0.0009] | +0.0004 | +0.0012 [−0.0001, +0.0027] |
| GLACIER primero | +0.0004 [−0.0001, +0.0010] | +0.0001 | +0.0011 |

El mejor bloqueado entre todas las configs es `lock_top50_lam1_gla_first`, con +0.0008. Es una décima de molécula en el público (~0.004 por molécula): no se distingue del ruido.

## Con el puesto 1 libre

Aquí GLACIER aporta más: `free_top25_lam1_blend1` da +0.0022 [+0.0008, +0.0038] y `free_top50_lam0.5_gla_first`, +0.0016 con c2pop +0.0073.
Pero liberar el puesto 1 ya se probó en el LB: el arnés predijo +0.0023 frente al 0.353 y el público dio 0.349 (59061000), es decir, −0.004.
El arnés sobreestima los cambios que mueven el puesto 1 con forward models, así que este carril no basta para decidir.

## Lectura

- **Ruta cerrada.** Con el líder bloqueado, GLACIER suma ≤ +0.001: no vale el tiempo de GPU ni los assets extra en Kaggle.
- Con el líder libre, la ganancia vive justo en el tipo de cambio que el LB ya castigó una vez.
- No se construye el kernel.
