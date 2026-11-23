# Fase 3 — cartera hacia 0.40 público: tablero de combinaciones

Abierto el 2026-11-23 (sesión "cartera"). Objetivo: un zip reproducible cuya proyección al público sea ≥ 0.400 con el límite inferior del IC por encima del mejor público. Juez: el arnés local más reciente (v3.1 + c2 popular aparte), nunca el leaderboard. Proyección = mejor público conocido + Δ del estimador frente a esa misma configuración, con IC por bootstrap pareado por clúster.

## Línea base

| qué | público | local | estado |
|---|---|---|---|
| Fase 2b, M2 (`ltr_enc`), zip `runs/2247225/casmi26_submission_v2026-11-21-fase2b.zip` | **0.293** (mejor público) | c1 0.950 / c2′ 0.364 / c2″ 0.361 / c3 0 / c2pop 0.588; lb_v31 0.319 | enviado (58734378) |
| Zip de la sesión "entregable" (G con pop + fragmentos top-100, arnés v3.2) | pendiente | pendiente (jobs 2248050/51 → 2248052) | **aún no existe** al abrir este tablero |

Aritmética del objetivo con el estimador v3.2 (0.14·c1 + 0.17·c2pop + 0.12·c2′ + 0.06·c2″ + 0.11·c3, orientativo): M2 da ≈ 0.30. Llegar a 0.40 pide, a la vez, c2pop 0.59 → ~0.80, c2′ 0.36 → ~0.60, c2″ 0.36 → ~0.60 y c3 0 → ~0.10. Ninguna pieza sola lo da; hace falta un juez de isómeros fuerte en las tres c2 y, probablemente, forward models externos (petición E1–E3 al usuario, sin respuesta todavía).

## Reglas de adopción

- No se adopta nada que empeore c1 o c2 popular.
- Las ganancias de c3 del arnés no cuentan como ganancia real mientras no se mida cuánto llega al público.
- Semillas de elección: `holdout_v31_s0..2`. **Semillas reservadas: `holdout_v31_s3` y `s4`**, que solo se miran para confirmar la combinación final.
- Una familia se cierra tras dos rondas sin IC > 0.

## Cartera (por retorno esperado)

| # | apuesta | precedente | crítica propia | estado |
|---|---|---|---|---|
| A | **Juez de isómeros** (`casmi/judge.py`): cross-encoder espectro × candidato con anotación por pico de los fragmentos del candidato; entrenado con ~252k identidades de la librería contra señuelos de la misma fórmula; reordena el top-100 | Recuperar → reordenar con negativos difíciles es el patrón que se repite en los oros de ranking (Eedi 2024, Learning Equality 2023, CAFA-5; `vendor/`). En el foro, el re-ranker de fragmentos aprendido fue de lo poco que movió el LB (+0.03–0.04 en [748524]); ICEBERG/GLACIER (forward) dieron las ganancias repetidas | (1) La librería es sobre todo química drug-like: ahí la puntuación de fragmentos sin entrenar ya da MRR 0.79 en las listas, y el test son productos naturales grandes. (2) Los señuelos son al azar/por Tanimoto, no los del primer ranker: falta minar negativos del top-k real. (3) Siete intentos públicos de separar isómeros dieron ~0 [742055] | ronda 1 en curso: listas 2248061 (252k identidades) → entrenos 2248065 (d256L4 desde cero) y 2248066 (d512L6 iniciado con el encoder s1); smoke del arnés 2248064 OK (1.5 s/molécula en CPU) |
| B | Encoders nuevos (d512L6augreg, ensemble s1–s4) + reentreno del LTR | El modelo espectro→FP es la palanca individual más grande del linaje público (+0.08, shiferaxa) | val_cos 0.63 → 0.68 no garantiza MRR; cambiar entradas de un ranker calibrado ha perdido en el LB (−0.015, alexchilton) | ronda 1 lanzada con el ensemble s1+s2: cadena `jobs/casmi_encB_chain.slurm`, job 2248068 (dataset → generados → fragmentos → G/G-nopop ± frag top-100); s3/s4 siguen entrenando (otra sesión) |
| C | Popularidad + fragmentación in silico (G con pop + frag top-100) | +0.041 [+0.034, +0.049] lb_v31 sobre G-nopop; G con pop tiene el menor regret (harness v3.2) | es la línea base que prepara la sesión "entregable": no se duplica | en curso (otra sesión) |
| D | Fusión de rankers (RRF G + G-nopop + juez) y compuertas por tipo de molécula (lib_cos_max, masa, glicósido) | RRF con top-1 protegido +0.001 [749251]; "mover el rank-1 es donde se gana y se pierde todo" | ganancia pequeña si las piezas están correlacionadas | pendiente de A y C |
| E | Forward models externos (ICEBERG/GLACIER MSG), DreaMS, librerías nuevas | Los saltos repetidos del linaje público (+0.008 cada vez que ICEBERG/GLACIER cubría más moléculas) | integración pesada y tiempo de kernel; depende del permiso y de la descarga | **aprobada por el usuario (11-23)**. Descargado y registrado en SOURCES.md: código ms-pred e2fc3a9, MassBank 2026.11, MoNA experimental (job 2248075). DreaMS: Zenodo cortó la descarga, reintento con reanudación y respaldo HF (2248078). Ingestión msp → columnas de librería: `casmi/extlib.py`, job 2248080. **Pesos ICEBERG/GLACIER: solo en Dropbox, bloqueado por certificado en yuca; pedida copia manual al usuario** |
| F | Minado de negativos del primer ranker para el juez (ronda 2 de A) | Eedi 2024 (oro, rank 8): negativos minados de forma iterativa | solo si la ronda 1 de A da IC > 0 | pendiente |

## Tablero de combinaciones probadas

| fecha | combinación | qué es | c1 | c2pop | c2′ | c2″ | c3 | Δ lb_v31 vs base [IC95] | coste | veredicto |
|---|---|---|---|---|---|---|---|---|---|---|
| 11-23 | juez smoke (2.8k listas, d256L4, 12 épocas; job 2248063) | solo valida el entrenador | — | — | — | — | — | — (val listas: MRR 0.82 vs 0.79 de la base sin entrenar) | 2.5 min GPU | no es candidato |
