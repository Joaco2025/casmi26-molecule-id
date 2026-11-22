# Fase 3 — Clase 3: alcanzabilidad y generación de candidatos (2026-11-22)

**Pregunta.** ¿Cuál es la ruta más rápida a c3 > 0, si la verdad no está en ningún pool?

**Respuesta.** Un generador propio de ediciones RDKit con restricción de fórmula (`casmi/generate.py`) aplicado al top-10 del ranking y a los análogos espectrales:

- genera la verdad c3 en el **35 %** de las moléculas;
- la deja en el **top-25 en el 22 %** y en el **top-1 en el 10 %**.

Esto se mide sobre 1,000 moléculas c3 de holdout_v2h_s0..4.

**Cuello de botella.** Lo que limita no es la generación sino la **mezcla con el ranking**:

| estrategia | c3 | lb_v3 |
|---|---|---|
| sin c1/c2/c2b afectados (cola de 10) | 0.0105 | +0.006 |
| insertar el top-1 en la posición 3 | 0.024 | +0.012 (con −0.007 en c2) |
| detector perfecto de clase 3 (cota) | 0.104 | +0.061 |

**Detalles del arnés.**

- **Holdouts:** holdout_v2h_s{0..4}, honestos. En c3 se excluyen del pool y de la salida la verdad, sus vecinos de librería con Tanimoto ≥ 0.85 y sus filas espectrales.
- **Línea base:** LTR M2 (`ltr_enc` + `enc_pred_2247113`).
  - Es **in-sample** en c1/c2/c2b: entrenó con estas moléculas, así que el daño de insertar se subestima un poco.
- **Pesos y parámetros:** `pop=1,coconut=0,lib=2,analog=100`, tau 0.8.
- **Métricas:**
  - lb_est = 0.16·c1 + 0.45·c2b + 0.39·c3;
  - lb_v3 = 0.14·c1 + 0.27·c2 + 0.59·c3 (`reports/diagnose_test_vs_harness.md`; aquí c2 va sin reponderar).
- **Jobs:**
  - evaluación completa: 2247322–2247326;
  - variantes solo-c3: 2247341–2247355;
  - agregados: 2247377–2247380.
- **Salidas:**
  - JSON: `reports/fase3_c3_{full,var_p25,var_f1,var_d3}.json`;
  - filas por molécula: `runs/<job>/c3_s<seed>.parquet`, de 85 a 165 KB por job.

## 1. Generador

`casmi/generate.py` usa solo RDKit (BSD), sin modelos ni datos externos, y es reproducible desde el repo. Tiene 11 tests (`tests/test_generate.py`).

**Ediciones.** Cada una tiene su delta de fórmula y su inversa:

- añadir o quitar metilo (en C, N u O);
- añadir o quitar OH;
- CH2 ↔ C=O (oxo);
- C=C ↔ C–C (H2);
- O-glicósido (hexosa, desoxihexosa o pentosa) unido o separado;
- O-acetilo unido o separado.

**Búsqueda.**

- Hasta 2 ediciones por padre. Dos ediciones opuestas dan desplazamientos de posición del metilo, del OH o del azúcar, y cambios O-metilo ↔ C-metilo.
- Los intermedios se podan si la diferencia de fórmula restante no se puede cerrar con las ediciones que quedan.

**Padres:**

- el top-10 del ranking LTR (excluye la identidad excluida por el arnés);
- los 10 primeros análogos espectrales.

**Fórmulas objetivo:** las 3 primeras fórmulas del pool en el orden del ranking. No se usa la fórmula verdadera.

**Puntuación del generado** (sin popularidad):

- `enc` = enc_tani: probabilidades de bits del encoder frente a los bits Morgan del candidato;
- `ana` = analog_score: Tanimoto a los análogos, ponderado por mcos²;
- `mix` = enc + ana.

Se descartan los generados que ya están en el pool o entre los aciertos de librería.

## 2. Alcanzabilidad

¿Qué tan cerca de la verdad quedan nuestros activos? Fracción de moléculas cuyo Tanimoto máximo (Morgan r2, 2048 bits) con la verdad supera cada umbral. "misma fórmula" son los isómeros del pool con la fórmula de la verdad, en orden de regla.

| clase | activo | media | ≥0.5 | ≥0.7 | ≥0.85 | =1 (tautómero o duplicado) |
|---|---|---|---|---|---|---|
| c3 | análogo espectral top-1 | 0.294 | 0.272 | 0.007 | 0.003 | 0.003 |
| c3 | análogos (máximo de 10) | 0.378 | 0.415 | 0.011 | 0.003 | 0.003 |
| c3 | misma fórmula, top-10 | 0.515 | 0.548 | 0.320 | 0.142 | 0.072 |
| c3 | misma fórmula, top-50 | 0.568 | 0.633 | 0.398 | 0.169 | 0.089 |
| c3 | misma fórmula, todos | 0.630 | 0.767 | 0.478 | 0.185 | 0.098 |
| c3 | librería, top-5 por coseno | 0.194 | 0.156 | 0.003 | 0 | 0 |
| c3 | ranking final, top-25 | 0.564 | 0.605 | 0.367 | 0.160 | 0.089 |
| c3 | padres usados (20) | 0.564 | 0.620 | 0.330 | 0.154 | 0.085 |
| c2 (control) | ranking final, top-25 | 0.893 | 0.877 | 0.855 | 0.843 | 0.842 |
| c2b (control) | ranking final, top-25 | 0.943 | 0.924 | 0.916 | 0.913 | 0.913 |

**Lecturas:**

- **Fórmula de la verdad:** está en el pool en el 92 % de los c3 y entre las 3 fórmulas objetivo en el 88 %. Fijar la fórmula por el pool es razonable. La mediana es de 542 isómeros en el pool por c3.
- **Activos útiles:**
  - Los análogos espectrales casi nunca están cerca (≥0.7 solo en el 1 %), porque el arnés los oculta a partir de 0.85.
  - La librería está aún más lejos.
  - Los activos útiles son los **isómeros de misma fórmula del pool**: en un tercio de los c3 hay uno con Tanimoto ≥ 0.7 en el top-10.
- **Tautómeros:** el 7–9 % "=1" corresponde a tautómeros o duplicados de la verdad con otro InChIKey14 que siguen en el pool. El arnés los quita de la salida (`exclude_ident`) y los padres los excluyen, así que no hay fuga.

## 3. Recall de la verdad entre los generados (c3, n = 1,000)

Posición de la verdad (coincidencia de identidad de la métrica) entre todos los generados, ordenados por cada puntuación.

**Variante estricta:** solo padres con Tanimoto < 0.85 a la verdad. Simula que la verdad no tiene un pariente cercano en el pool.

| variante (padres, fórmulas, profundidad) | puntuación | cualquiera | @1 | @5 | @10 | @25 | @100 | @1000 | t_gen media / p95 (s) |
|---|---|---|---|---|---|---|---|---|---|
| **base** (10+10, 3, 2) | mix | **0.352** | **0.101** | 0.151 | 0.183 | **0.222** | **0.271** | 0.345 | 2.4 / 7.9 |
| base | enc | 0.352 | 0.071 | 0.112 | 0.135 | 0.177 | 0.247 | 0.335 | |
| base | ana | 0.352 | 0.090 | 0.139 | 0.167 | 0.205 | 0.258 | 0.339 | |
| base, estricta | mix | 0.282 | 0.099 | 0.143 | 0.169 | 0.204 | 0.240 | 0.281 | |
| P25 (25+10, 3, 2) | mix | 0.401 | 0.108 | 0.154 | 0.177 | 0.225 | 0.275 | 0.373 | 3.9 / 13.3 |
| P25, estricta | mix | 0.328 | 0.106 | 0.148 | 0.168 | 0.210 | 0.248 | 0.316 | |
| F1 (10+10, 1, 2) | mix | 0.348 | 0.101 | 0.149 | 0.181 | 0.220 | 0.270 | 0.341 | 2.4 / 9.2 (mediana 1.15) |
| D3 (5+5, 3, 3) | mix | 0.325 | 0.100 | 0.149 | 0.169 | 0.205 | 0.255 | 0.314 | 14.1 / 61.9 |

**Lecturas:**

- **Rutas de los aciertos** (variante base, 352):
  - metilo desplazado: 149;
  - doble enlace desplazado: 74;
  - OH desplazado: 64;
  - azúcar desplazado o cambiado: 21;
  - oxo desplazado: 6;
  - otras: 38.
- **Origen del padre:** el 91 % de los aciertos sale del top-10 del ranking y el 9 % de un análogo. La mediana de Tanimoto padre–verdad es 0.68.
- **Variante estricta:** pierde 7 puntos de "cualquiera", pero el top-25 baja solo de 0.222 a 0.204. La señal no depende de que haya un hermano casi idéntico en el pool.
- **Variantes:**
  - P25 sube "cualquiera" a 0.40, pero no mejora el top-25: el problema es la ordenación de los generados, no la cobertura.
  - D3 es más lenta y peor: los padres extra valen más que la profundidad.
  - F1 cuesta lo mismo y no cambia el resultado.
- **Puntuación:** `mix` es la mejor. El encoder solo (`enc`) ordena peor que los análogos.

## 4. MRR@25 al mezclar con el ranking (media de 5 holdouts)

No se sabe qué moléculas del test son c3, así que toda estrategia toca también c1/c2/c2b.

| estrategia | c1 | c2 | c2b | c3 | lb_est | lb_v3 |
|---|---|---|---|---|---|---|
| línea base (LTR M2) | 0.9418 | 0.6855 | 0.6475 | 0 | 0.4421 | 0.3169 |
| cola 1, mix (el generado en la posición 25) | 0.9418 | 0.6855 | 0.6475 | 0.0042 | 0.4437 | 0.3194 |
| cola 5, mix | 0.9416 | 0.6854 | 0.6472 | 0.0071 | 0.4446 | 0.3210 |
| **cola 10, mix** (posiciones 16–25) | 0.9416 | 0.6852 | 0.6470 | **0.0105** | 0.4459 | **0.3230** |
| insertar el top-1 de enc en la posición 3 si enc_gen > enc_base_top1 − 0.05 | 0.9406 | 0.6788 | 0.6383 | **0.0243** | **0.4472** | **0.3293** |
| ídem en la posición 5 | 0.9417 | 0.6844 | 0.6458 | 0.0146 | 0.4470 | 0.3252 |
| compuerta LightGBM (dejando una semilla fuera), top-1 de mix en la posición 1 | 0.9414 | 0.6775 | 0.6408 | 0.0130 | 0.4440 | 0.3224 |
| cota: detector perfecto de c3, top-1 de mix en la posición 1 | 0.9418 | 0.6855 | 0.6475 | 0.1040 | 0.4826 | 0.3783 |
| cota: detector perfecto de c3, posición 3 | 0.9418 | 0.6855 | 0.6475 | 0.0347 | 0.4556 | 0.3374 |
| solo generados (25 de 25), referencia | 0.0104 | 0.0088 | 0.0058 | 0.1280 | 0.0542 | 0.0794 |

**Lecturas:**

- **Cola de 10:** no daña nada (≤ 0.0005 en c1/c2/c2b) y da c3 0.0105.
- **Inserción en la posición 3:**
  - da el mejor lb_v3 (+0.012) y el mejor lb_est (+0.005);
  - cuesta c2 −0.007, c2b −0.009 y c1 −0.001;
  - sus dos parámetros (posición y margen) se eligieron sobre una rejilla de 20 en estos mismos datos, así que hay sobreajuste leve;
  - la línea base in-sample subestima el daño en c2.
- **Compuerta aprendida:** con las señales actuales (máximo de lib_cos, nb_mcos, enc_top1 base y generado, analog, n_gen) no separa c3 de c2. Cuando se activa, lo hace casi por igual en c2, c2b y c3 (2–5 %).
- **Margen hasta la cota:** está en **reconocer cuándo el top-1 generado supera al del pool**. Esa es la siguiente pieza.

## 5. Tiempo

Por molécula, en un núcleo (`t_gen` incluye generación, puntuación y top-25 con identidad):

- **Generación (variante base):** media 2.4 s, mediana 1.5 s, p95 7.9 s, máximo 41 s. El máximo corresponde a glicopéptidos grandes.
- **Ranking base, como referencia:** media 5.4 s.

Para ~1,200 moléculas en 4 CPU, la generación añade ~12 min, muy dentro del presupuesto de 9 h. Conviene poner un tope de tiempo o de productos por molécula (p. ej., 5 s o 5,000 productos) para acotar el máximo.

## 6. Recomendación para la fase c3

1. **Integrar ya, de forma segura:**
   - en `infer.py` (no es mío; lo integra quien lo lleva): generador base + puntuación `mix` + **cola 10**. Da lb_v3 +0.006 sin dañar c1/c2/c2b.
   - Si se acepta un pequeño costo en c2, usar la **inserción en la posición 3 con margen −0.05** (+0.012 en lb_v3). Antes hay que confirmarla contra el LTR OOF, no in-sample.
2. **Lo que más rinde a continuación: ordenar mejor los generados y dejar que el LTR los vea.**
   - Hoy el LTR **descarta los grupos c3** al entrenar (`train_ltr.py`, commit 7f31e97).
   - Propuesta: meter los generados como candidatos `in_pool=0` con sus features: enc_*, analog_*, la posición y la puntuación del padre, el tipo de edición y el Tanimoto padre–candidato.
   - Entrenar con las filas c3, cuya verdad está entre los generados en el 35 % de los casos.
   - La cota (c3 0.10 con un detector perfecto, 0.128 con los generados solos) indica que de ahí sale el grueso: lb_v3 de +0.03 a +0.06.
3. **Escalar la variante P25** (25 padres del ranking + 10 análogos, profundidad 2) cuando el ranking de generados mejore.
   - Sube la cobertura de 35 % a 40 % por ~1.5 s más por molécula.
   - No usar profundidad 3.
4. **Combinar con el generador de novo** que entrena otro agente. Son complementarios:
   - las ediciones cubren la verdad que está a 1–2 ediciones de un isómero del pool (35 %, mediana de Tanimoto al padre 0.68);
   - el de novo debe cubrir el 65 % restante, donde nada nuestro supera ~0.5 de Tanimoto.
   - Unir ambas listas antes del ranking común (mismas features enc/analog) y deduplicar por identidad.
   - Los candidatos de novo con la fórmula objetivo también pueden servir de padres para las ediciones, que actúan como refinamiento local.
5. **Reservas sobre el arnés:**
   - Las verdades c3 son estructuras de COCONUT con hermanos en el pool. Un c3 real del test (timsTOF, 1–16 espectros) puede ser más novedoso. La variante estricta (−3 a −7 puntos) es la mejor estimación pesimista disponible.
   - c2 entra sin reponderar en lb_v3.
