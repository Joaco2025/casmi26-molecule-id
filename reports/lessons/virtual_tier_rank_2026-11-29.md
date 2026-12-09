# Tier virtual, fase 2: ¿llega la verdad al top 25 y cuánto cuesta en las demás clases? (2026-11-29)

**Respuesta corta.**

- **Ninguna política pasa la regla de envío.** La mejor en v3.2 da **+0.0015 [+0.0005, +0.0026]**, pero cuesta
  −0.0015 en c1 y −0.0045 en v2h c2, ambas con IC < 0. La más segura da +0.0004 [+0.0003, +0.0005] y sigue costando
  −0.0001 en c1 y −0.0003 en c2.
- **De recall a MRR.** El tier sube el recall de c3 en ~24 puntos (honesto, fuera de la lista y dentro del tope). El
  ranker ordena razonablemente las filas del tier: más de la mitad de esas verdades queda en su top 25.
- **Cuánto se convierte.** Mezcladas libremente, c3 sube +0.038 de MRR, frente al techo del oráculo de +0.12. El
  problema no es el orden dentro del tier: es que ~1,200 filas del tier por molécula compiten con la verdad en c1/c2.

Jobs:

- 2250978: tabla de rutas por masa.
- 2250986: humo de filas.
- **2250988: filas del tier.**
- 2250989 y 2250993: humo del ranking; el 2250989 falló por columnas duplicadas.
- **2250995: ranking.**
- 2250997: conteos.

Salidas:

- `reports/lessons/virtual_tier_rank_2250995.json` y `.parquet` (rr por molécula y política);
- filas en `runs/2250988/tier_rows/` (0.72 GB);
- modelos de pliegue en `runs/vtier_fold_models_p1/`.

## 1. Montaje (honesto, fuera de fold)

**Filas del tier por molécula** (`scripts/virtual_tier_rows.py`), para las 8,450 moléculas de los exports v3.1 y
v2h, semillas 0–4:

- **Ventana:** las rutas del tier (`routes_by_mass.parquet`, 0.81 GB) dentro de ±10 ppm de la masa neutra de la molécula.
- **Padres ocultos:**
  - **la verdad**, en toda clase;
  - **en c3, además**, todo padre con Tanimoto ≥ 0.85 a ella;
  - un producto sobrevive si tiene al menos un padre visible.
- **Se descartan:**
  - los productos que ya están en el pool, salvo los que el arnés quitó (la verdad de c3);
  - los productos cuya identidad ya está en la lista exportada.
- **Tope:** 2,000 filas por molécula según `gen_score`. La mediana real es ~1,100–1,400 filas.

**Features: idénticas a las de las filas generadas.** Se usan `casmi.generate.score_rows` y la lógica de
`casmi.gen_rank.finish_rows`:

- **De `score_rows`:** enc_cos/enc_tani (predicciones del encoder del export), analog_score/nb_tani_* (vecinos
  espectrales del arnés), gen_score y gen_rank.
- **Del export:** las columnas de molécula, mass_err_ppm y n_same_formula.
- **Propias del tier:**
  - **gen_depth = 1**;
  - **gen_parent_tani** = máximo frente a los padres visibles;
  - **gen_parent_kind = 2 y gen_parent_rank = −1**: el padre es un NP conocido fuera de la lista, igual que un padre análogo espectral;
  - **rule_rank = 1000 + gen_rank**, detrás de todas las filas de pool y de edición.
- **Sensibilidad** (`kind3_rank_nan`): kind = 3 y rank = NaN. Da lo mismo, ±0.0002.
- **Fragmentos:** FragScorer solo para las filas del tier que entran en el top 100 del ranker de primera etapa de producción
  sobre export ∪ tier (la cascada que el export aplicó a sus propias filas). Son ~40 por molécula.

**Ranker:**

- **Modelos de pliegue.** Los de `runs/2250563/oof.parquet` no estaban guardados. Se re-ajustaron con el mismo camino de
  código de `ltr_union_cv.py`: mismas filas, mismos 5 pliegues por identidad, 500 rondas, LTR_PARAMS y seed 0.
- **Paridad exacta** con el OOF de producción: max |Δcv| = 0.0 en 7,688,136 filas.
- **Puntuación de las filas del tier.** Cada molécula la puntúa el modelo que no la vio. Las features relativas (*_rel, fs
  *_rel/_rk) se recalculan sobre la unión.
- **Orden base.** Es el OOF original.

**Nota.** "Ocultar la verdad como padre" no cambia nada en c1/c2: una edición cambia la fórmula, así que los hijos de la
verdad nunca caen en su ventana de masa (solo hay 14 filas `hidden_only` en total). La variante "con hijos de la verdad"
sale igual a la principal.

## 2. Cadena de recall de c3

| | v31 c3 | v2h c3 |
|---|---|---|
| verdad en la ventana ±10 ppm del tier (cualquier padre) | 0.572 | 0.586 |
| verdad ya en la lista de hoy | 0.320 | 0.294 |
| fila honesta del tier y fuera de la lista | 0.244 | 0.261 |
| … dentro del tope de 2,000 | 0.229 | 0.240 |
| en el top 1 del tier, según el ranker | 0.056 | 0.058 |
| en el top 25 del tier, según el ranker | **0.126** | **0.121** |
| en el top 100 / top 1000 del tier | 0.151 / 0.221 | 0.149 / 0.221 |
| rango mediano de la verdad entre las filas del tier (ranker) | 16 | 21.5 |
| mediana de filas del tier por molécula | 1,114 | 1,070 |

**Los puntuadores baratos solos** (top 25 del tier / rango mediano):

| puntuador | v31 c3 | v2h c3 |
|---|---|---|
| encoder (enc_tani) | 0.111 / 29 | 0.094 / 59.5 |
| análogos (analog_score) | 0.091 / 72 | 0.103 / 47.5 |
| gen_score (suma) | 0.106 / 40 | 0.109 / 40 |
| **ranker de producción** | **0.126 / 16** | **0.121 / 21.5** |

- **El ranker no es el límite.** Pone en su top 25 el 55 % de las verdades alcanzables (0.126 / 0.229) y mejora a cada
  puntuador barato.
- **El límite son las features.** Separan la verdad de ~1,100 derivados vecinos solo hasta cierto punto.
- **El reentrenamiento no se lanzó.** La condición del paso 5 era "la verdad está en la ventana, pero rara vez en el top 25
  del tier", y no se cumple.

## 3. Políticas de mezcla

Δ por clase frente al orden base, con IC95 bootstrap por cluster de identidad. v3.2 = 0.14·c1 + 0.17·v2h c2 +
0.12·c2p + 0.06·c2q + 0.11·c3 (v31). Base v3.2 = 0.3612. c2b y v2h c1 casi no cambian; están en el JSON.

| política | v3.2 Δ [IC95] | c1 (v31) | v2h c2 | c2p | c2q | v31 c3 | v2h c3 |
|---|---|---|---|---|---|---|---|
| oráculo (verdad en el 2.º lugar si es fila del tier) | +0.0134 [+0.0120, +0.0149] | 0 | 0 | 0 | 0 | +0.122 | +0.131 |
| union_sort (el tier simplemente añadido) | −0.0034 [−0.0063, −0.0008] | −0.0073 | −0.0211 | −0.0244 | −0.0012 | +0.0387 | +0.0368 |
| libre | −0.0041 [−0.0063, −0.0021] | −0.0084 | −0.0255 | −0.0225 | −0.0018 | +0.0381 | +0.0372 |
| lock1 | −0.0017 [−0.0027, −0.0007] | −0.0042 | −0.0117 | −0.0140 | −0.0009 | +0.0240 | +0.0236 |
| **margen 1.0 / 1.0** (z; máx. 10) | **+0.0015 [+0.0005, +0.0026]** | −0.0015 [−0.0031, −0.0003] | −0.0045 [−0.0069, −0.0026] | −0.0034 | −0.0008 | +0.0271 | +0.0219 |
| margen 2.0 / 1.0 | +0.0014 [+0.0006, +0.0023] | −0.0015 | −0.0028 [−0.0042, −0.0015] | −0.0029 | −0.0002 | +0.0223 | +0.0190 |
| margen 1.5 / 1.0 | +0.0014 [+0.0004, +0.0023] | −0.0015 | −0.0040 | −0.0029 | −0.0008 | +0.0241 | +0.0200 |
| slots k6 m3 | +0.0007 [+0.0004, +0.0010] | −0.0006 | −0.0009 | −0.0021 | −0.0003 | +0.0108 | +0.0102 |
| slots k11 m3 | +0.0005 [+0.0003, +0.0006] | −0.0004 | −0.0004 | −0.0010 | −0.0001 | +0.0064 | +0.0061 |
| slots k16 m3 | +0.0004 [+0.0003, +0.0005] | −0.0001 [−0.0002, +0.0000] | −0.0003 [−0.0004, −0.0001] | −0.0005 | −0.0001 | +0.0046 | +0.0044 |
| margen 1.0 / 0.5 | +0.0007 [−0.0005, +0.0019] | −0.0025 | −0.0078 | −0.0071 | −0.0011 | +0.0301 | +0.0276 |

Con `kind3_rank_nan`, la mejor queda en margen 1.0 / 1.0 con +0.0017 [+0.0008, +0.0028], c1 −0.0011 y c2 −0.0038.
Es el mismo cuadro.

## 4. Lectura

1. **No hay una política con IC de v3.2 > 0 que no dañe c1 ni v2h c2.**
   - Las de margen ganan +0.0014–0.0017 con IC > 0, pero pagan −0.001 a −0.0015 en c1 y −0.003 a −0.0045 en c2, con IC < 0.
   - Las de slots tardíos son casi neutras en c1/c2 (−0.0001 / −0.0003), pero solo dan +0.0004.
   - Ninguna cumple la regla del CLAUDE.md, así que no hay candidato a envío.
2. **Dónde está el costo.** En c1/c2 la verdad está en la lista, pero alguna de las ~1,200–1,400 filas del tier en su ventana
   (isómeros a un paso de otros NP) la supera con el ranker actual. Ese ranker nunca vio filas del tier como negativos.
   El techo (oráculo) es +0.013 en v3.2; la mezcla libre recupera ~30 % de lo ganado en c3 (+0.038 de 0.12), y el resto
   lo pierde en las demás clases.
3. **Siguiente paso natural (no ejecutado).** Reentrenar con filas del tier como negativos en c1/c2 y como positivos en c3.
   El objetivo es que el modelo aprenda a desconfiar de ellas cuando hay evidencia de pool. La condición literal del paso 5
   no se cumplía, así que no se lanzó. El script ya lo soporta: `--retrain-cap R`, con `RETRAIN=R` en
   `jobs/casmi_virtual_tier_rank.slurm`. Probado en humo; con todos los datos tarda ~1 h.
4. **Sesgo del arnés.** Las c3 del arnés son NP conocidos (fase 1). Para c3 real se espera menos recall en el tier, y las
   cifras de c3 de arriba son optimistas. Los costos en c1/c2, en cambio, son realistas.
