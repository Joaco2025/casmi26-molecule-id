# Dónde se pierde el MRR de la vía propia y el techo de cada palanca grande (2026-12-01)

Sin entrenar nada. Lista fuera de fold del ranker ens4 (4 encoders; exports `runs/2251286/topn` v2h y `runs/2251282/topn` v3.1, scores `runs/2251291/oof_D.parquet`). Es la lista de `enc_swap_D_2251291.json` (`cv_none`): reproduce 0.9411 en v2h:c1 y **0.3550 en v3.2** (pesos `W_V32` sin normalizar, como el resto de las lecciones). No incluye la fusión ICEBERG ni la etapa de cabeza; juntas suman ≈ +0.005 en el arnés (`head_ens4_oof_2251392.json`), lo que no cambia ninguna conclusión.

- Script: `scripts/base_model_sizing.py` (tests `tests/test_base_model_sizing.py`, 7 en verde, job 2251612).
- Medición: job 2251613. Salida: `reports/lessons/base_model_sizing_ens4_oofD.json` (incluye la confirmación en s3–4).

## Definiciones

- **Tramos de la verdad:**
  - **a:** no está entre las filas exportadas (top 200).
  - **b:** está, pero fuera del top 25.
  - **c:** está en los puestos 2–25.
  - **d:** está en el puesto 1.
- **Rango de la verdad:** se cuenta sobre todas las filas, con las identidades deduplicadas. La lista enviada es la de producción: preselección de 60 filas, deduplicada y cortada en 25.
- **Techo del ranker:** toda verdad exportada (tramos b, c y d) pasa al puesto 1.
- **Techo de candidatos, versión mediana (la pedida):** las verdades ausentes entran en el puesto mediano actual de las presentes de su clase, con rr = 1/mediana. Si la mediana es mayor que 25, rr = 0.
  - **Problema:** en c1 y c2 la mediana de las presentes es 1 (más de la mitad de las presentes son primeras), así que esta versión supone que toda ausente recuperada sale primera. Es optimista.
- **Techo de candidatos, versión media:** como la anterior, pero las ausentes recuperadas valen el rr medio de las presentes de su clase, es decir, MRR/(1 − a). Es la lectura que uso abajo.

## 1–2. Tabla por clase

Las columnas a–d son fracciones de moléculas. «De c» y «de d» son el MRR que aporta cada tramo; el de a y b es 0 por construcción.

| clase | n | a ausente | b > 25 | c 2–25 | d 1 | MRR | de c | de d | techo ranker | techo cand. (mediana) | techo cand. (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v2h:c1 | 1225 | 0.000 | 0.021 | 0.048 | 0.931 | 0.941 | 0.011 | 0.931 | 1.000 | 0.941 (med 1) | 0.941 |
| v2h:c2 (popular) | 1000 | 0.077 | 0.032 | 0.298 | 0.593 | 0.688 | 0.095 | 0.593 | 0.923 | 0.765 (1) | 0.745 |
| v2h:c2b | 1000 | 0.017 | 0.014 | 0.207 | 0.762 | 0.834 | 0.072 | 0.762 | 0.983 | 0.851 (1) | 0.848 |
| v2h:c3 | 1000 | **0.694** | 0.090 | 0.147 | 0.069 | 0.102 | 0.033 | 0.069 | 0.306 | 0.194 (7.5) | 0.332 |
| v31:c1 | 1225 | 0.000 | 0.021 | 0.064 | 0.915 | 0.932 | 0.017 | 0.915 | 1.000 | 0.932 (1) | 0.932 |
| v31:c2p (c2′) | 1000 | 0.113 | 0.119 | **0.348** | 0.420 | 0.514 | 0.094 | 0.420 | **0.887** | 0.571 (2) | 0.580 |
| v31:c2q (c2″) | 1000 | 0.114 | 0.109 | 0.269 | 0.508 | 0.591 | 0.083 | 0.508 | 0.886 | 0.705 (1) | 0.667 |
| v31:c3 | 1000 | **0.702** | 0.078 | 0.162 | 0.058 | 0.095 | 0.037 | 0.058 | 0.298 | 0.196 (7) | 0.320 |
| **v3.2** | — | 0.185 | 0.063 | 0.225 | 0.527 | **0.355** | 0.039 | 0.316 | **0.489** | 0.393 | 0.402 |

Confirmación en s3–4 (v3.2): MRR 0.352; tramos a/b/c/d = 0.186 / 0.062 / 0.229 / 0.522; techo del ranker 0.488; techo de candidatos (mediana) 0.395. Coincide con el total.

**Cómo se reparten los techos en v3.2.** Puntos v3.2 sobre 0.355; la escala del tablero es la misma, porque v3.2 da 0.361 cuando el tablero dio 0.346.

| palanca | Δ v3.2 | de dónde sale |
|---|---|---|
| Ranker perfecto con los candidatos actuales | **+0.134** | c2 popular +0.040, c2′ +0.045, c2″ +0.018, c3 +0.022, c1 +0.010. Por tramo: c → 1, +0.096; b → 1, +0.038 |
| Candidatos perfectos con el ranker actual (versión media) | +0.047 | c3 +0.025, c2 popular +0.010, c2′ +0.008, c2″ +0.005 |
| Candidatos perfectos con el ranker actual (versión mediana) | +0.038 | — |
| Candidatos perfectos que además salen primeros | +0.111 | c3 +0.077 (el 70 %) |

Cuánto vale cada tramo:

- **El puesto 1 lleva casi todo el MRR:** 0.316 de 0.355.
- **Los puestos 2–25 son el 22.5 % de las moléculas, pero aportan solo 0.039.** Ahí está el grueso del techo: sobre todo isómeros de la misma fórmula; el ganador equivocado es isómero el 94–100 % de las veces (`techos_isomeros_2026-11-26.md`).

## 3. Dentro del tramo c: ¿el encoder ya «sabe»?

| clase | verdad con `enc_cos` > la del líder (en c) | MRR ordenando solo por `enc_cos` | MRR del ranker |
|---|---|---|---|
| v2h:c1 | 0.29 | 0.350 | 0.941 |
| v2h:c2 | 0.38 | 0.200 | 0.688 |
| v2h:c2b | 0.35 | 0.490 | 0.834 |
| v2h:c3 | 0.42 | 0.072 | 0.102 |
| v31:c1 | 0.33 | 0.356 | 0.932 |
| v31:c2p | 0.34 | 0.095 | 0.514 |
| v31:c2q | 0.35 | 0.239 | 0.591 |
| v31:c3 | 0.48 | 0.074 | 0.095 |
| **v3.2** | **0.37** (s3–4: 0.39) | **0.118** | **0.355** |

**Lectura:**

- **El encoder no «sabe» la respuesta que el ranker desperdicia.**
  - Cuando la verdad queda en 2–25, el encoder la prefiere al líder solo en el 37 % de los casos, por debajo de una moneda. Ese número tiene sesgo a la baja: el líder lo eligió un ranker que ya usa `enc_*`. Aun así, coincide con los pares de `techos_isomeros` (encoder 0.35–0.37 en los pares perdidos).
  - Ordenando solo por `enc_cos`, el MRR es un tercio del ranker (0.118 frente a 0.355).
  - Fuera de c3, en la mayoría de los errores del tramo c el encoder se equivoca con el ranker, no contra él. Es un fallo del modelo base, no del uso que hace el ranker de la señal.
- **c3 es la excepción parcial.** El encoder prefiere la verdad en el 42–48 % de los casos, pero con poquísimas moléculas en c (≈ 150 por variante) y un MRR solo-encoder de 0.07. No hay ahí un premio recuperable sin señal nueva.

## Lo que ya estaba medido (no se repitió)

- **Recall por etapa del export v3.1 de ens4** (`reports/recall_stages_sel_ens4.json`). La verdad está en el pool de fórmula/masa («in_frame») en:
  - c1: 1.00;
  - c2′: 0.88;
  - c2″: 1.00, pero 0.69 dentro de las 500 primeras por regla;
  - c3: **0.088**.

  Por tanto, las ausencias de c2″ son por el corte de filas, las de c2′ casi todas por estar fuera del pool, y las de c3 son estructuras que no existen en el pool. El 30 % presente de c3 viene de la generación de novo.
- **Ausencias de c2 popular y c2′:** son en buena parte un **artefacto del arnés** (precursores malos de espectros públicos, fuera de la ventana de masa). Ampliar el corte para c2″ subió el recall +0.039, pero perdió en v3.2 −0.0010 [−0.0019, −0.0003] (`single_mode_recall_2026-11-30.md`).
- **Candidatos para c3:** el tier virtual propio sube el recall honesto de c3 de 0.53 a 0.57 en un pool mayor, pero convertido da solo +0.0013 en v3.2. Con ICEBERG como juez sobre el tier, +0.0002 (`virtual_tier*_2026-11-29.md`, `virtual_tier_iceberg_2026-12-01.md`).
- **Techos del ranker anterior** (`techos_isomeros_2026-11-26.md`, producción con fuga): juez de isómeros perfecto ≈ +0.12 en v3.2. ICEBERG acierta el 64–69 % de los pares truth-vs-isómero; los jueces actuales ≤ 50 %.
- **Encoder:** ens4 frente a 1 encoder da ≈ +0.005 en v3.2 (`enc_swap_D_2251291.json`); ens8 frente a ens4 da ≈ −0.001 (`ens8_encoder_2026-12-01.md`); DreaMS ajustado da nulo. Encoder solo, 1 modelo honesto (`single_feature_mrr_enc_honest_2251285.json`): c2′ 0.090, c3 0.072, prácticamente igual que ens4 aquí.
- **Grupo débil** (`weak_group_anatomy_2026-11-30.md`): oráculos de recall +0.064, líder +0.044 y profundidad +0.018, sobre producción antigua y solo en los estratos sin hit.

## Recomendación (ordenada)

1. **Juez de isómeros nuevo para c2 (ranker con señal nueva). Es lo único con techo grande.**
   - Techo: +0.134 en v3.2, de los que +0.10 son c2 popular, c2′ y c2″, con los candidatos que ya hay.
   - El techo no se alcanza con el ranker actual ni con más features de la misma familia. Las señales actuales están agotadas en ese margen: encoder < 0.5 en pares, especialistas sin ganancia (`spec_fuse_2251390.json`), ens8 nulo.
   - Lo que trae información nueva es comparar contra un espectro simulado (ICEBERG, 65 % en pares) o un modelo directo afinado con los espectros timsTOF de train. Es caro (días de GPU) y, a 65 % por par contra decenas o cientos de isómeros, convierte poco: la cabeza con ICEBERG dio +0.004–0.006.
   - Si hay que reconstruir algo, es esto: un juez espectro↔estructura de mayor exactitud por par en la misma fórmula.
2. **Candidatos para c3:** techo +0.025 realista (con la conversión actual) y +0.077 si además salieran primeros. Pero lo medido dice que el ranker no convierte el recall nuevo de c3 (tier virtual +0.0013). Solo vale si viene junto con el juez del punto 1. **No reconstruir la generación por sí sola.**
3. **No merecen la pena:**
   - Candidatos/recall de c2′ y c2 popular: techo ≤ +0.018 en total (versión media); en buena parte es un artefacto del arnés, y la única corrección probada perdió.
   - Más encoders de la misma receta, o el encoder como pieza aislada: el encoder solo vale un tercio del ranker, no sabe la respuesta en el tramo c, y ens8 ya cerró la vía de semillas.

## Lo que no se pudo medir

- **Dentro del tramo a:** si la verdad nunca se recuperó o se cortó antes del top 200 (el OOF no lo distingue). Se usó `recall_stages_sel_ens4.json` como aproximación para v3.1; no hay equivalente de ens4 para v2h.
- **Techos con la etapa de cabeza e ICEBERG incluidos:** no hay OOF de la lista final completa; la cabeza suma ≈ +0.003–0.005.
- **Lo verdaderamente recuperable del techo del ranker:** requiere un juez que no existe; los techos son oráculos.
- **El número «enc > líder»:** está sesgado por la selección del líder. No es una estimación insesgada de la exactitud del encoder por par.
- **La traducción al tablero:** el arnés reparte mal los estratos del grupo débil (`weak_group_anatomy`); los techos v3.2 son orientativos.
