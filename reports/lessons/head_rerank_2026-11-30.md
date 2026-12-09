# Re-ranker de segunda etapa sobre la cabeza de la lista (2026-11-30)

Script `scripts/head_rerank.py` (tests `tests/test_head_rerank.py`, 15 en verde; job `jobs/casmi_head_rerank.slurm`).
Build: job 2251097 (`runs/2251097/head`: 84,451 filas de cabeza K=10, 8,450 moléculas). Evaluación válida:
**job 2251108** (`reports/lessons/head_rerank_2251108.json`, todas las configuraciones y ablaciones) y job 2251116
(`head_rerank_2251116.json`, ablación `no_gla`). Diagnóstico de fuga: job 2251102. Las evaluaciones 2251100
(cancelada), 2251101 y 2251105 tenían fugas (sección 3); sus JSON se movieron a
`../_to_delete/head_rerank_leaky_20261129/` y sus logs siguen en `logs/`.

**Por qué.** El diagnóstico «solo rank 1» (59132439) dejó 0.275 del 0.353, así que los puestos 2–25 valen 0.078 en el
público (22 %). Muchas respuestas correctas ya están en los puestos 2–5. Hasta ahora se había probado una señal cada vez,
con peso fijo. Aquí se entrena un modelo dedicado sobre la cabeza con todas las señales juntas, fuera de fold, con
regla de cambio de líder calibrada.

**Cómo.** El orden base es el del ranker de producción fuera de fold (`runs/2250563/oof.parquet`), cortado como el
kernel: 60 filas, una por identidad, 25 respuestas. Base v3.2 = 0.3612. Los pliegues son los de producción
(`group_kfold` por identidad de la verdad, 5, semilla 0). Se verificó que reproducen exactamente las filas de test por
pliegue del job 2250563.

Filas de cabeza (K = 5 y 10) con:
- las 56 features de producción y el `cv` (rango, distancia al líder y a la siguiente fila, z y softmax dentro de la cabeza);
- ICEBERG (jobs 2250580/83 y 2250704–07) y GLACIER (2250731–34): valor, z, rango en la cabeza, bandera de cobertura (NaN si falta);
- banderas curadas sin COCONUT (LOTUS, PCL, ChEBI, LMSD, `lotus_refs`);
- APRIOR, solo en la ablación `plus_apr`;
- misma fórmula que el líder, Tanimoto al líder y número de identidades con la misma fórmula en la lista completa;
- diferencias candidato − líder de 26 columnas de evidencia (`in_coconut` excluida a propósito).

Modelos (LightGBM pequeño: 7 hojas, 300 rondas, lr 0.03, L2 10; variante `tiny`: 3 hojas):
- (a) lambdarank sobre la cabeza;
- (b) binario «es la verdad», con softmax dentro de la cabeza;
- (c) gate por molécula «hay que cambiar al líder», con (a) eligiendo la fila.

Órdenes evaluados:
- `full`: el modelo reordena toda la cabeza;
- `lock`: rank 1 fijo, se mueven 2..K;
- `thr_<m>_r<tasa>`: se cambia al líder solo si la confianza supera un umbral. El umbral es el cuantil que da esa tasa de cambios en las semillas 0–2. Hay dos variantes para el resto de la lista: `thr`, que lo ordena el modelo, y `thr_base`, que mantiene el orden de producción.

El umbral se elige en s0–2 (máximo v3.2 puntual sin Δ < 0 en v31:c1, v2h:c1 ni v2h:c2) y se confirma en s3–4. IC95 por
bootstrap de clústeres (identidad de la verdad), 1000 réplicas. Coincide exactamente con `casmi.lbstats` (test).

## 1. Dónde está la verdad (orden de producción)

Cuota de moléculas (MRR que aporta esa banda) y techo «la verdad sube al rank 1 si está en el top K»:

| clase | n | MRR | r1 | r2 | r3 | r4–5 | r6–10 | r11–25 | >25 en lista | ausente | techo K2 | K3 | K5 | K10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v31:c1 | 1225 | 0.929 | 0.907 (0.907) | 0.032 (0.016) | 0.006 (0.002) | 0.005 (0.001) | 0.008 (0.001) | 0.026 (0.002) | 0.016 | 0.000 | 0.945 | 0.949 | 0.953 | 0.960 |
| v2h:c1 | 1225 | 0.930 | 0.906 (0.906) | 0.037 (0.018) | 0.002 (0.001) | 0.008 (0.002) | 0.004 (0.001) | 0.029 (0.002) | 0.013 | 0.000 | 0.948 | 0.950 | 0.956 | 0.960 |
| v2h:c2 (popular) | 1000 | 0.681 | 0.581 (0.581) | 0.123 (0.061) | 0.057 (0.019) | 0.050 (0.012) | 0.033 (0.005) | 0.040 (0.003) | 0.039 | 0.077 | 0.742 | 0.780 | 0.818 | 0.847 |
| v2h:c2b | 1000 | 0.789 | 0.703 (0.703) | 0.112 (0.056) | 0.042 (0.014) | 0.039 (0.009) | 0.040 (0.006) | 0.023 (0.002) | 0.019 | 0.022 | 0.845 | 0.873 | 0.903 | 0.938 |
| v31:c2p (c2′) | 1000 | 0.536 | 0.435 (0.435) | 0.114 (0.057) | 0.059 (0.020) | 0.048 (0.011) | 0.054 (0.007) | 0.081 (0.005) | 0.096 | 0.113 | 0.593 | 0.632 | 0.669 | 0.715 |
| v31:c2q (c2″) | 1000 | 0.613 | 0.534 (0.534) | 0.091 (0.045) | 0.042 (0.014) | 0.046 (0.011) | 0.042 (0.006) | 0.045 (0.003) | 0.110 | 0.090 | 0.658 | 0.686 | 0.722 | 0.758 |
| v31:c3 | 1000 | 0.131 | 0.095 (0.095) | 0.031 (0.015) | 0.023 (0.008) | 0.025 (0.006) | 0.035 (0.004) | 0.038 (0.002) | 0.073 | 0.680 | 0.146 | 0.162 | 0.181 | 0.212 |
| v2h:c3 | 1000 | 0.101 | 0.066 (0.066) | 0.032 (0.016) | 0.019 (0.006) | 0.017 (0.004) | 0.041 (0.006) | 0.046 (0.003) | 0.073 | 0.706 | 0.117 | 0.130 | 0.143 | 0.178 |

**v3.2:** base 0.3612, techo K2 0.3851 (+0.024), K3 0.4002, K5 0.4159 (+0.055), **K10 0.4328 (+0.072)**.

**Margen del líder** (cv rank 1 − cv rank 2). Mediana cuando acierta frente a cuando falla:

| clase | mediana si acierta | mediana si falla | AUC del margen (líder correcto) |
|---|---|---|---|
| c1 | 3.8–4.0 | 0.50–0.53 | 0.86–0.88 |
| c2 popular | 1.89 | 0.47 | 0.80 |
| c2′ | 1.60 | 0.47 | 0.76 |
| c2″ | 1.91 | 0.48 | 0.83 |
| c3 | 0.85–1.15 | 0.50–0.53 | 0.63–0.68 |

El p90 de los líderes equivocados de c1 llega a 3.5–3.6, así que hay errores de c1 con mucho margen.

## 2. Resultado (evaluación sin fugas, 2251108 / 2251116)

Δ v3.2 frente al orden de producción, todas las semillas [IC95]; s3–4 entre paréntesis:

| run | full (a) | lock (a) | umbral elegido en s0–2 | su Δ en s0–2 | **su Δ en s3–4** |
|---|---|---|---|---|---|
| K5 main small | +0.0077 [+0.0054, +0.0101] | +0.0022 | thr_a r0.20 | +0.0109 | +0.0035 [−0.0005, +0.0078] |
| K5 main tiny | +0.0077 | +0.0018 | thr_a t0 | +0.0081 | +0.0069 [+0.0041, +0.0100] |
| **K10 main small** | **+0.0102 [+0.0075, +0.0127]** | +0.0030 [+0.0022, +0.0039] | **thr_a r0.15** | **+0.0112 [+0.0082, +0.0145]** | **+0.0086 [+0.0049, +0.0122]** |
| K10 main tiny | +0.0084 | +0.0031 | thr_a r0.075 | +0.0089 | +0.0082 [+0.0054, +0.0114] |

La cabeza de 10 rinde más que la de 5. `full_b` (binario + softmax) queda un poco por debajo de (a) (K10 +0.0090), y el gate
(c) por debajo de los dos (máximo +0.0065).

### Mejor configuración (elegida en s0–2): K10, `main`, capacidad `small`, modelo (a), cambio de líder en el 15 % más confiado

| clase | s0–2 | **s3–4** | todas |
|---|---|---|---|
| **v3.2** | +0.0112 [+0.0082, +0.0145] | **+0.0086 [+0.0049, +0.0122]** | +0.0102 [+0.0076, +0.0128] |
| v31:c1 | +0.0066 [−0.0014, +0.0157] | +0.0077 [−0.0014, +0.0180] | +0.0070 [−0.0012, +0.0163] |
| v2h:c1 | +0.0065 [−0.0018, +0.0153] | +0.0028 [−0.0059, +0.0115] | +0.0050 [−0.0027, +0.0135] |
| v2h:c2 popular | +0.0303 [+0.0187, +0.0424] | +0.0197 [+0.0028, +0.0356] | +0.0260 [+0.0163, +0.0357] |
| v2h:c2b | +0.0364 | +0.0209 [+0.0011, +0.0416] | +0.0302 [+0.0178, +0.0424] |
| v31:c2p (c2′) | +0.0172 [+0.0050, +0.0309] | +0.0109 [−0.0030, +0.0250] | +0.0147 [+0.0045, +0.0249] |
| v31:c2q (c2″) | +0.0359 | +0.0397 [+0.0195, +0.0598] | +0.0374 [+0.0253, +0.0494] |
| v31:c3 | +0.0086 [+0.0035, +0.0144] | +0.0048 [−0.0006, +0.0108] | +0.0071 [+0.0030, +0.0113] |
| v2h:c3 | +0.0006 | +0.0055 | +0.0025 [−0.0012, +0.0070] |

**Cambios de líder** (todas las semillas). rw = líder correcto perdido, wr = verdad subida al 1, ww = un error cambiado por otro:

| clase | cambios / n | rw | wr | ww |
|---|---|---|---|---|
| v31:c1 | 50 / 1225 (4.1 %) | 7 | 19 | 24 |
| v2h:c1 | 62 / 1225 | 12 | 22 | 28 |
| c2 popular | 147 / 1000 | 18 | 55 | 74 |
| c2b | 171 / 1000 | 28 | 71 | 72 |
| c2′ | 156 / 1000 | 22 | 38 | 96 |
| c2″ | 240 / 1000 | 25 | 76 | 139 |
| v31:c3 | 218 / 1000 | 2 | 11 | 205 |
| v2h:c3 | 253 / 1000 | 5 | 8 | 240 |

En s3–4: c1 21 cambios (3 rw, 8 wr), c2 popular 63 (11 rw, 23 wr), c2′ 60 (8 / 13), c2″ 106 (12 / 32).

**Captura del techo:** +0.0102 de +0.072 (techo K10) = **14 %**. Del techo K2 (+0.024), 43 %.

### La familia conservadora: umbrales altos, casi sin líderes perdidos (K10 main small, modelo a)

| tasa objetivo | cambios | rw | wr | Δ v3.2 todas | Δ v3.2 s3–4 | c1 / v2h:c1 / c2 popular (todas; límite inferior del IC) |
|---|---|---|---|---|---|---|
| r0.005 | 43 | 0 | 26 | +0.0039 | +0.0034 [+0.0020, +0.0048] | +0.0023 / +0.0018 / +0.0084 (lo +0.0005 / −0.0001 / +0.0045) |
| r0.01 | 86 | 0 | 45 | +0.0044 | +0.0040 [+0.0024, +0.0056] | lo +0.0005 / +0.0002 / +0.0053 |
| r0.02 | 187 | 6 | 85 | +0.0055 | +0.0056 [+0.0035, +0.0077] | lo +0.0005 / +0.0002 / +0.0073 |
| **r0.03** | 275 | 6 | 116 | **+0.0067 [+0.0052, +0.0082]** | **+0.0067 [+0.0045, +0.0090]** | +0.0056 / +0.0038 / +0.0147 (lo +0.0010 / +0.0002 / +0.0092) |
| r0.05 | 448 | 20 | 151 | +0.0077 | +0.0076 [+0.0051, +0.0101] | lo −0.0000 / +0.0004 / +0.0101 |
| r0.10 | 862 | 66 | 232 | +0.0092 | +0.0082 | lo −0.0001 / −0.0029 / +0.0130 |
| r0.15 (la elegida) | 1297 | 119 | 300 | +0.0102 | +0.0086 | lo −0.0012 / −0.0027 / +0.0163 |
| r0.20 | 1706 | 211 | 336 | +0.0080 | +0.0054 | lo −0.0054 / −0.0085 / +0.0118 |
| r0.30 | 2514 | 371 | 448 | +0.0051 | +0.0024 [−0.0025, +0.0075] | c1 −0.0011 |

Con r0.03, los 6 líderes perdidos son todos de c2″; c1 cambia 8 + 8 veces y acierta 15 de 16. Con la regla estricta en
s0–2 (IC inferior > 0 en las tres clases guardia), la cuarta mejor opción es `thr_b r0.05`: s3–4 +0.0078 [+0.0055, +0.0102]
y c1 con IC inferior +0.0012. La primera por esa regla es K10 tiny thr_a r0.20: s3–4 +0.0048 [+0.0003, +0.0089].

**Lectura:** el umbral sí importa. Por encima de ~20 % de cambios se pierden líderes buenos (rw) y se cae, sobre todo en c1.
Entre 2 % y 15 % el Δ en s3–4 se mueve entre +0.006 y +0.009.

### Ablaciones (K10, mejor umbral en s0–2 → Δ v3.2 en s3–4; y full_a en todas las semillas)

- **sin ICEBERG/GLACIER (`no_ice`):** s3–4 +0.0003 [−0.0033, +0.0039]; full +0.0020. **Toda la ganancia viene de ICEBERG/GLACIER.**
- **sin GLACIER (`no_gla`, lo que ya corre en el kernel):** s3–4 +0.0063 [+0.0026, +0.0101]; full +0.0076. ICEBERG solo lleva ~3/4.
- **sin banderas curadas (`no_cur`):** s3–4 +0.0072; full +0.0095. Ya enmascaradas en filas generadas, aportan ≈ 0.
- **sin features pareadas (`no_pair`):** s3–4 +0.0065; full +0.0087. Las diferencias con el líder aportan +0.001–0.002.
- **sin `in_coconut` (`no_coco`):** s3–4 +0.0082; full +0.0093. La ganancia no se apoya en la fuga COCONUT.
- **sin COCONUT ni curados:** s3–4 +0.0057; full +0.0081.
- **con APRIOR (`plus_apr`):** s3–4 +0.0089; full +0.0103. Nulo; además tiene fuga parcial (ver 4).
- **solo features de producción + cv (`prod_only`):** s3–4 +0.0000; full +0.0024. Con lo que ya ve el ranker no hay segunda etapa que valga.
- **control con etiquetas barajadas (`control_perm`):** full −0.22, lock −0.016, gate AUC 0.50. El pipeline no filtra la etiqueta.

**Train frente a OOF** (v3.2 del orden full_a): small K10 0.3839 / 0.3714; tiny K10 0.3739 / 0.3696. Gate AUC
0.958 / 0.894 (small). Hay algo de sobreajuste en `small`. Aun así, `small` gana a `tiny` fuera de fold.

## 3. Dos fugas del arnés encontradas por el camino (importante para futuras pruebas)

1. **Procedencia en el error de masa** (diagnóstico 2251102). Dos isómeros de la misma fórmula difieren en `mass_err_ppm`
   en ~0.001 ppm según de dónde salió su masa: `mono_mass` del pool de PubChem o COCONUT, o masa de la fórmula si la fila es
   generada (`casmi/ranker.py`, `casmi/gen_rank.finish_rows`). La diferencia con el líder (`d_mass_err_ppm`) es distinta de
   cero en el 88–91 % de las verdades c2b/c2″, frente al 45–47 % de las demás filas. Es procedencia y equivale a la etiqueta
   COCONUT. Con ella, la primera evaluación daba **+0.041** en v3.2 (K10; c2′ +0.10) y un gate con AUC 0.947.
   - **Arreglo:** dentro de la cabeza, un único valor de error de masa por (molécula, fórmula), redondeado a 0.01 ppm.
   - **Aviso:** la columna cruda de producción `mass_err_ppm` lleva la misma marca en sus decimales. El ranker de
     producción puede usarla poco porque puntúa filas sueltas, pero conviene revisarlo aparte.
2. **Banderas curadas en filas generadas.** En c3 la verdad es una fila generada (el arnés la quitó del pool) y la tabla por
   identidad la reconoce como curada: el 78–86 % de las verdades c3, frente al 29 % de las otras filas. Daba c3 +0.05.
   - Es la fuga ya documentada para las tablas por identidad (`--mask-where is_generated`).
   - **Arreglo:** banderas curadas y `lotus_refs` a 0 en filas generadas. En el test real, una estructura fuera de PubChem ∪
     COCONUT casi nunca está en PCL, ChEBI o LOTUS.

Además, por regla del encargo, no se creó ninguna feature nueva a partir de `in_coconut`: una primera versión incluía
`d_in_coconut` y se quitó antes de leer resultados.

## 4. Avisos honestos

- **Sesgos que siguen dentro:**
  - las verdades del arnés salen siempre de librerías espectrales públicas, y en c2/c3 siempre de COCONUT;
  - `in_coconut` (producción) y la popularidad siguen en el modelo, aunque sin `in_coconut` la ganancia es la misma;
  - ICEBERG y GLACIER son modelos entrenados con espectros públicos (MassSpecGym y similares), es decir, con la misma
    familia de estructuras de la que salen las verdades del arnés. Su ventaja aquí puede ser mayor que en el test oculto
    (timsTOF, productos naturales poco documentados). Es el riesgo principal, porque **toda** la ganancia viene de ahí;
  - APRIOR: solo el 87–99 % de las verdades está en su lista de exclusión (c2′ 87 %), así que tiene fuga parcial. Por eso
    queda fuera del conjunto principal.
- **Lo que ya pasó en el tablero con líderes desbloqueados:**
  - ICEBERG con el líder libre (λ 0.5, top 50) daba +0.0023 [+0.0009, +0.0038] sobre el bloqueado en el arnés y en el LB
    dio **0.349 frente a 0.353** (−0.004, ruido compatible). En el visible cambiaba el 17.5 % de los líderes frente a
    ≤ 15 % fuera de fold;
  - «COCONUT primero» dio −0.010 en el LB;
  - el foro avisa de que las banderas de BD curada lucen offline y dañan en el LB (aquí no aportan).
  - **Este modelo cambia al líder en ~15 % de las moléculas.** La variante conservadora r0.03 lo hace en ~3 % (c1 < 1 %)
    con 6 líderes perdidos de 275 cambios. Es la más defendible para el LB.
- **Ruido de selección:** se probaron ~1,000 configuraciones. La elegida por la regla puntual da +0.0112 en s0–2 y +0.0086
  en s3–4. La elegida con la regla estricta da +0.0048 en s3–4. En K5 la regla puntual eligió r0.20 y no confirmó
  (+0.0035 [−0.0005, +0.0078]). Las s3–4 son la única confirmación limpia, y comparten identidades c1 con s0–2: el bootstrap
  agrupa por verdad, pero no son independientes del todo.
- **Apilamiento:** el `cv` de las moléculas de entrenamiento viene de modelos de producción que vieron el pliegue de test de
  la segunda etapa. Es el apilamiento OOF estándar, pero no es una validación anidada.
- **Proyección al LB:** con pesos v3.2, +0.007 a +0.009 si el arnés trasladara 1:1. Las ganancias ICEBERG anteriores llegaron
  al LB a menos de la mitad o con signo cambiado, y el ruido es sd ≈ 0.02 por envío. Lo esperable va de 0 a +0.005.

## 5. Qué haría falta en inferencia

- **Features de producción de las 10 primeras filas:** existen en el `df` de `casmi.gen_rank` en el momento de puntuar,
  pero `_dump_head` hoy solo vuelca smiles y score. Hay que volcar también las columnas del modelo para esas filas (CPU,
  trivial). El `cv` en Kaggle sale del ranker final entrenado con todo, no de los modelos por pliegue. Como las moléculas
  del test no se vieron, su `cv` es «tipo OOF», pero la escala del modelo final puede diferir. Hay que comprobar la
  paridad de `gap_lead`, `cv_soft` y `cv_z` con el visible.
- **ICEBERG:** ya corre en el kernel GPU sobre el top 50 (`casmi/iceberg_stage.py`). Basta con sus z y rangos dentro de la
  cabeza. El modelo de cabeza sustituiría a la fusión `z(cv) + 0.5·z(ICEBERG)`.
- **GLACIER:** **no está en el kernel** (solo [M+H]+). Sin él se pierde ~1/4 de la ganancia (s3–4 +0.0063 en vez de +0.0086).
  - Variante conservadora solo con ICEBERG (`no_gla`, job 2251116):
    - **r0.02:** 183 cambios, 13 rw, 67 wr; s3–4 **+0.0046 [+0.0025, +0.0068]**; las tres clases guardia con IC inferior > 0.
    - **r0.03:** s3–4 +0.0053 [+0.0032, +0.0074]; c1 con IC inferior −0.0002.
- **Curados:** no hacen falta (aportan ≈ 0). Así no se necesita la tabla E4 en un dataset.
- **Tanimoto y fórmula:** RDKit en CPU, despreciable.
- **Modelo:** LightGBM de 7 hojas y 300 árboles sobre ~4,000 filas; tiempo despreciable. Se entrenaría con todo el OOF
  (o los 5 modelos de pliegue promediados).

## 6. Veredicto

**Sí, en el arnés.** Hay una configuración con v3.2 IC > 0 elegida en s0–2 y confirmada en s3–4, sin ninguna clase guardia
(c1 o c2 popular) con IC < 0:
- **la elegida:** K10, modelo lambdarank, 15 % de cambios de líder: s3–4 +0.0086 [+0.0049, +0.0122]; c1 y v2h:c1 positivos
  con IC que cruza 0; c2 popular +0.020 [+0.003, +0.036];
- **la variante conservadora:** r0.03, ~3 % de cambios, todas las clases guardia con IC > 0: s3–4 +0.0067 [+0.0045, +0.0090].

Captura el **14 % del techo K10** (+0.010 de +0.072). Es 2–5 veces lo que daba cada señal sola con peso fijo (ICEBERG
bloqueado +0.0018, libre +0.0041).

Toda la ganancia es ICEBERG/GLACIER usados mejor; sin ellos la segunda etapa no aporta nada. Es justo la señal que en el
LB ya rindió menos que en el arnés. Por eso la recomendación es la variante conservadora con solo ICEBERG (lo que ya hay
en el kernel), como apuesta de bajo riesgo: K10, (a), r0.02, s3–4 +0.0046 [+0.0025, +0.0068], ~2 % de líderes cambiados.
Se espera de 0 a +0.004 en el LB, por debajo del ruido de un envío. Nada de esto está construido ni enviado. La ruta para
llevarlo al kernel está en la sección 5.
