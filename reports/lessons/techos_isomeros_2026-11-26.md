# Dónde se pierden los puntos: techos por etapa y quién distingue isómeros (2026-11-26)

Prueba de las hipótesis de `research/isomeros_metodos_clasicos_2026-11-26.md`:

- **H1:** el hueco está en el juez de isómeros.
- **H2:** el hueco está en la clase 3, donde la verdad ni siquiera llega a la lista.

Todo se midió fuera de fold por identidad, con el ranker y las features de producción (la configuración P1). El job 2250563 reproduce `prod_P1_mix_r500.json` con Δ = 0 en todas las clases.

## 1. Techos (job 2250563, `scripts/ceiling.py`, `ceiling_summary_2250563.json`)

Qué significa cada columna:

- **MRR:** el MRR@25 actual.
- **en la lista:** la verdad está entre los 200 candidatos exportados.
- **isómeros perfectos:** el MRR si desaparecieran los candidatos con la misma fórmula que están por encima de la verdad.
- **fórmula perfecta:** el MRR si desaparecieran los de otra fórmula que están por encima.
- **ganador isómero:** cuando la verdad está en la lista pero no gana, cuántas veces el ganador tiene su misma fórmula.

| clase | n | MRR | en la lista | 1.er lugar | isómeros perfectos | fórmula perfecta | ganador isómero |
|---|---|---|---|---|---|---|---|
| c1 (v3.1) | 1225 | 0.929 | 1.000 | 0.907 | 1.000 | 0.929 | 1.00 |
| c2 popular (v2h) | 1000 | 0.681 | 0.923 | 0.581 | **0.905** | 0.690 | 0.94 |
| c2′ (v3.1) | 1000 | 0.536 | 0.887 | 0.435 | **0.853** | 0.550 | 0.94 |
| c2″ (v3.1) | 1000 | 0.613 | 0.910 | 0.534 | **0.867** | 0.622 | 0.94 |
| c3 (v3.1) | 1000 | 0.131 | **0.320** | 0.095 | 0.308 | 0.132 | 1.00 |
| c2′ lejos de la librería (tani0) | 465 | 0.443 | 0.865 | 0.346 | 0.817 | 0.460 | 0.93 |
| c2′ poco populares (pop 0–3) | 660 | 0.499 | 0.868 | 0.403 | 0.830 | 0.511 | 0.94 |

- **H1 confirmada como la palanca grande.**
  - **En la clase 2:** un juez de isómeros perfecto sube c2′ de 0.54 a 0.85, c2″ de 0.61 a 0.87 y c2 popular de 0.68 a 0.91. Uno perfecto entre fórmulas solo da +0.01.
  - **En toda clase:** el ganador equivocado tiene la misma fórmula el 94–100 % de las veces.
- **Traducido con el estimador v3.2.** Es orientativo: tiene 5 pesos y 5 puntos.
  - Hoy da ≈ 0.361, frente a 0.346 real.
  - Con un juez de isómeros perfecto, ≈ **0.48**: +0.12, aunque sería un juez imposible.
  - Ni con eso se llega a 0.55, así que el top sí saca puntos donde nosotros sacamos casi cero. Eso apunta a H2 como complemento, no como sustituto.
- **H2: en la clase 3 el problema es de recall.** La verdad está en la lista solo el 32 % de las veces, y ni un juez perfecto pasa de 0.31. Esto no se puede medir mejor en el arnés, porque su c3 no ha predicho el LB. Para medirlo hace falta una submission de diagnóstico.

## 2. ¿Quién distingue la verdad de su isómero? (job 2250565, `scripts/isomer_pairs.py`, `isomer_pairs_2250565.json`)

- **El par que se compara:** cada molécula con la verdad en la lista contra su isómero mejor colocado.
- **Qué se mide:** el porcentaje de pares en que cada juez prefiere la verdad. El 50 % es tirar una moneda.
- **El sesgo:** el competidor lo eligió el ranker, así que los jueces que el ranker ya usa (encoder, fragmentos, popularidad) salen sesgados por debajo de 0.5. ICEBERG no entra en el ranker y no tiene ese sesgo.

| grupo | encoder | fragmentos | popularidad | ICEBERG (MSG) [IC95] |
|---|---|---|---|---|
| c2′, todos | 0.45 | 0.49 | 0.42 | **0.64 [0.55, —]** (n = 113) |
| c2′, la verdad perdió | 0.35 | 0.39 | 0.28 | 0.56 [0.44, —] (n = 55) |
| c2″, todos | 0.54 | 0.61 | 0.45 | **0.69 [0.64, —]** (n = 408) |
| c2″, la verdad perdió | 0.37 | 0.38 | 0.35 | **0.67 [0.58, —]** (n = 129) |
| c2 popular, todos | 0.45 | 0.46 | 0.64 | — |
| c3, todos | 0.64 | 0.50 | — | 0.67 (n = 64) |

- **Nuestros jueces casi no separan isómeros.** En los pares que perdemos, el encoder y los fragmentos prefieren al impostor. Es lo esperable por el sesgo, pero también dice que no hay en ellos información que el ranker no esté usando ya.
- **ICEBERG trae información nueva:** acierta 64–69 % de los pares, y 56–67 % justo donde el ranker se equivoca. Pero con decenas o cientos de isómeros por molécula, un juez del 65 % no lleva la verdad al primer lugar. Por eso, integrado, solo dio c2′ +0.03.
- **La cobertura es parcial.** ICEBERG se calculó sobre el top 50 de un export viejo y solo cubre algunos aductos: n = 113 de 868 pares en c2′.

## 3. Lectura a mano de 40 fallos de c2′ (`ceiling_fallos_2250563.md`)

- 34 de 40 pierden contra un isómero. La mediana de Tanimoto entre la verdad y el ganador es ~0.25: son esqueletos distintos.
- **Puntos ciegos del fingerprint:**
  - **Triglicéridos** (h5_0119, h5_0133): misma fórmula, cadenas de distinto largo, Tanimoto 1.00. Las pérdidas neutras de cada ácido graso los separan en el espectro, pero un juez basado en Morgan (encoder, J512) no puede verlos.
  - Otros 3 casos tienen Tanimoto ≥ 0.92.
- **La popularidad hunde a las verdades raras.** En 9 de 40 el ganador es mucho más conocido (+4 a +16 en `pop`): un sesquiterpeno C15H24 contra 2,700 isómeros, una amina simple contra un alcaloide.
- **El encoder se equivoca con seguridad** en esqueletos muy distintos. En h5_0058 (C13H25NO), un alcaloide bicíclico de la verdad contra una amida lineal: el encoder da +0.49 al impostor, cuando una N-acetilamida debería delatarse por sus fragmentos.
- **Pajares enormes:** la mediana de candidatos con la misma fórmula es de miles (530–11,000 en estos ejemplos).

## 4. Conclusión

1. **El hueco grande es el juez de isómeros (H1).**
   - Hay ~0.30 de MRR disponibles en cada clase 2.
   - Nuestras señales actuales (huella predicha y fragmentos con reglas) están agotadas en ese margen.
   - Lo que trae información nueva es comparar contra un espectro simulado (ICEBERG). Fuera de su dominio acierta ~65 %, y hace falta mucho más.
2. **Siguientes apuestas, en orden de evidencia:**
   - **(a) ICEBERG en el kernel con GPU y sobre todo el top.** Es la apuesta de gcons, `docs/gcons_apuesta_gpu.md`. Hoy está apagado por tiempo de CPU.
   - **(b) Un forward model afinado con los espectros timsTOF de train**, con pliegues por identidad. Sube el 65 %, es el mismo instrumento que el test y son días de GPU en yuca.
   - **(c) Un juez que vea lo que el fingerprint no ve:** estructura como grafo y no solo bits de Morgan, y negativos difíciles de la misma fórmula.
3. **H2 (clase 3) es el complemento necesario para pasar de ~0.48.** Hay que decidirla con una submission de diagnóstico, no con el arnés.
