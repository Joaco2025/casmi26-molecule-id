# Anatomía del «grupo débil» (sin hit de librería, solo positivo) — 2026-11-30

Script: `scripts/weak_group_anatomy.py` (commits 700b123 y a576817; test `tests/test_weak_group_anatomy.py`).
Jobs: 2251327 (tablas 1–5) y 2251333 (lo mismo más los cortes por aducto / CE y el reverso como contribución).
Números crudos: `weak_group_anatomy_2026-11-30.json` y `weak_group_anatomy_2026-11-30_splits.json` (superconjunto).

## Qué se midió

- Listas: OOF del ranker de producción (`runs/2250563/oof.parquet`), 8,450 preguntas (v2h + v3.1).
- Lista = filas por score OOF, primeras 60, dedup por identidad, corte a 25. Sin prefijo (producción pfxnone).
- «Hit de librería» = `n_first > 0` (hit con coseno ≥ 0.8), lo mismo que prueba el kernel `no_lib_hit`.
  Coincide al 100 % con `lib_cos_max ≥ 0.8`.
- Modo: `ionization_mode` de los espectros de la pregunta (`spectra.parquet` de cada export).
- Mezcla v3.2: 0.14·c1 + 0.17·c2pop (v2h:c2) + 0.12·c2p + 0.06·c2q + 0.11·c3. IC95 por bootstrap de clúster (identidad de la verdad), 1,000 réplicas.
- Ojo: el OOF es **solo el ranker**. El 0.353 añade ICEBERG y la etapa de cabeza; aquí no están.
  El v3.2 del ranker solo es 0.361.

## 1. Estratos: proporción / MRR

| clase | hit pos | hit neg | hit ambos | **sin hit pos** | sin hit neg | sin hit ambos |
|---|---|---|---|---|---|---|
| v31:c1 | 0.370 / 0.960 | 0.052 / 0.976 | 0.421 / 0.922 | **0.088 / 0.918** | 0.036 / 0.705 | 0.033 / 0.881 |
| v2h:c2 (pop) | 0.076 / 0.579 | 0.014 / 0.685 | 0.099 / 0.650 | **0.472 / 0.650** | 0.066 / 0.626 | 0.273 / 0.785 |
| v31:c2p | 0.056 / 0.452 | 0.015 / 0.581 | 0.052 / 0.477 | **0.545 / 0.455** | 0.074 / 0.545 | 0.258 / 0.730 |
| v31:c2q | 0.086 / 0.556 | 0.014 / 0.591 | 0.040 / 0.646 | **0.485 / 0.552** | 0.061 / 0.532 | 0.314 / 0.735 |
| v31:c3 | 0.065 / 0.184 | 0.016 / 0.158 | 0.074 / 0.274 | **0.497 / 0.097** | 0.078 / 0.123 | 0.270 / 0.140 |
| v2h:c1 | 0.356 / 0.956 | 0.047 / 1.000 | 0.457 / 0.932 | 0.073 / 0.880 | 0.026 / 0.679 | 0.041 / 0.842 |
| v2h:c2b | 0.194 / 0.736 | 0.012 / 0.850 | 0.113 / 0.819 | 0.404 / 0.810 | 0.044 / 0.636 | 0.233 / 0.809 |
| v2h:c3 | 0.050 / 0.150 | 0.016 / 0.078 | 0.066 / 0.214 | 0.505 / 0.074 | 0.078 / 0.050 | 0.285 / 0.130 |
| **v3.2** | 0.140 / 0.769 | 0.023 / 0.751 | 0.154 / 0.778 | **0.403 / 0.474** | 0.062 / 0.493 | 0.217 / 0.621 |

Contribución v3.2 por estrato (puntos de LB, IC95):

| estrato | contribución | mezcla de clases dentro (c1 / c2pop / c2p / c2q / c3) |
|---|---|---|
| hit pos | 0.064 [0.056, 0.073] | 0.62 / 0.15 / 0.08 / 0.06 / 0.09 |
| hit neg | 0.011 [0.007, 0.014] | 0.52 / 0.17 / 0.13 / 0.06 / 0.12 |
| hit ambos | 0.072 [0.064, 0.080] | 0.64 / 0.18 / 0.07 / 0.03 / 0.09 |
| **sin hit pos** | **0.115 [0.107, 0.122]** | **0.05 / 0.33 / 0.27 / 0.12 / 0.23** |
| sin hit neg | 0.018 [0.015, 0.022] | 0.13 / 0.30 / 0.24 / 0.10 / 0.23 |
| sin hit ambos | 0.081 [0.075, 0.088] | 0.04 / 0.36 / 0.24 / 0.14 / 0.23 |

- El grupo débil es el estrato más grande (40 % de la mezcla) y el que más aporta en el arnés.
- Dentro no hay casi c1: es c2 (72 %) y c3 (23 %).

## 2. Anatomía de la verdad, «sin hit, solo positivo»

r1 / r2–5 / r6–25 / puntuada pero > 25 / ausente de las filas puntuadas; MRR; MRR con el top 25 invertido.

| clase | n | r1 | r2–5 | r6–25 | > 25 | ausente | MRR | invertido | rango mediano si > 25 |
|---|---|---|---|---|---|---|---|---|---|
| v31:c1 | 108 | 0.889 | 0.056 | 0.009 | 0.046 | 0.000 | 0.918 | 0.038 | 127 |
| v2h:c2 (pop) | 472 | 0.570 | 0.189 | 0.074 | 0.038 | 0.129 | 0.650 | 0.039 | 47 |
| v31:c2p | 545 | 0.349 | 0.239 | 0.152 | 0.101 | 0.160 | 0.455 | 0.042 | 62 |
| v31:c2q | 485 | 0.474 | 0.173 | 0.095 | 0.134 | 0.124 | 0.552 | 0.038 | 127 |
| v31:c3 | 497 | 0.066 | 0.068 | 0.056 | 0.078 | 0.730 | 0.097 | 0.011 | 77 |
| **v3.2** | | **0.401** | **0.166** | **0.090** | **0.076** | **0.266** | **0.474** | **0.033** | |

- «Ausente» = la verdad no está entre las filas que el ranker puntuó (≤ 1,200 por pregunta; solo 9 de 8,450 tocan el tope).
  El OOF no distingue «nunca recuperada» de «descartada antes de puntuar».
- **En el arnés el grupo débil NO es «rank 1 o nada»:** 26 % de la mezcla tiene la verdad en los puestos 2–25.
- Invertido como contribución: 0.0081 de 0.1147 (7 %). Los públicos: 0.006 de 0.127 (4.7 %).
  El nuestro reparte más en 2–25; el de ellos concentra en rank 1.

## 3. Sin hit: un modo contra dos modos

Misma anatomía (mezcla v3.2) y cobertura media por pregunta.

| estrato | r1 | r2–5 | r6–25 | > 25 | ausente | MRR | espectros | CE distintas | [M+H]+ con CE | analog > 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| sin hit pos | 0.401 | 0.166 | 0.090 | 0.076 | 0.266 | 0.474 | 2.43 | 1.17 | 0.40 | 0.83 |
| sin hit neg | 0.409 | 0.188 | 0.082 | 0.086 | 0.234 | 0.493 | 2.16 | 1.29 | 0.00 | 0.80 |
| sin hit ambos | 0.549 | 0.168 | 0.060 | 0.036 | 0.186 | 0.621 | 3.54 | 2.45 | 0.49 | 0.95 |

Por clase, solo positivo → ambos modos (MRR; ausente):

| clase | MRR pos | MRR ambos | ausente pos | ausente ambos | CE pos | CE ambos |
|---|---|---|---|---|---|---|
| v2h:c2 (pop) | 0.650 | 0.785 | 0.129 | 0.033 | 1.04 | 2.14 |
| v31:c2p | 0.455 | 0.730 | 0.160 | 0.043 | 0.65 | 1.77 |
| v31:c2q | 0.552 | 0.735 | 0.124 | 0.054 | 2.62 | 3.81 |
| v31:c3 | 0.097 | 0.140 | 0.730 | 0.685 | 1.00 | 2.81 |
| v31:c1 | 0.918 | 0.881 | 0.000 | 0.000 | 2.21 | 2.20 |

- La ventaja de dos modos está **dentro de cada clase**, no en la mezcla (la mezcla es casi igual).
- La mayor parte es **recall**: en c2 la ausencia cae de 12–16 % a 3–5 %. El rank 1 sube también (c2p 0.35 → 0.65).
- Dos modos traen más espectros (3.5 contra 2.4) y el doble de energías de colisión distintas.
- Encoder disponible en todas las filas en ambos casos; `fs_score` > 0 en ~12 % de filas en ambos (solo top 100). Analog > 0: 0.95 contra 0.83.
- Cobertura ICEBERG ([M+H]+ con CE): 0.40 contra 0.49. Parecida; no explica la diferencia (y ICEBERG no está en este OOF).

Cortes dentro de «sin hit, solo positivo» (proporción en la mezcla, MRR, r1, ausente):

| corte | proporción | n | MRR | r1 | ausente |
|---|---|---|---|---|---|
| [M+H]+ con CE | 0.483 | 974 | 0.665 | 0.621 | 0.149 |
| [M+H]+ sin CE | 0.372 | 877 | **0.436** | 0.359 | **0.306** |
| sin [M+H]+ | 0.146 | 256 | 0.546 | 0.446 | 0.202 |
| aductos solo [M+H]+ | 0.591 | 1,337 | 0.588 | 0.529 | 0.202 |
| [M+H]+ y [M+Na]+ | 0.155 | 341 | 0.449 | 0.383 | 0.334 |
| solo [M+NH4]+ | 0.096 | 148 | 0.619 | 0.503 | 0.125 |
| solo [M+Na]+ | 0.022 | 54 | 0.271 | 0.189 | 0.479 |

- Lo peor del grupo débil son las preguntas sin energía de colisión (37 % de la mezcla, MRR 0.436, 31 % ausente) y las que traen [M+Na]+.
- En dos modos, «[M+H]+ sin CE» rinde 0.625: el segundo modo compensa la falta de CE.
- Es una correlación: «sin CE» puede marcar una fuente de datos, no una causa.

## 4. Predicción para el LB contra el 0.080 medido

| | arnés v3.2 (ranker solo) | LB medido (0.353) |
|---|---|---|
| sin hit, solo positivo | **0.115 [0.107, 0.122]** (0.112 escalado a 0.353) | **0.080** |
| todo lo demás | 0.247 | 0.273 |
| total | 0.361 | 0.353 |

- El arnés sobrestima el grupo débil en ~0.035 y subestima el resto en ~0.026. El total cuadra; **el reparto por estratos no**.
- Ninguna clase sola lo explica salvo c2 popular:
  - c2pop tendría que bajar su MRR en el estrato de 0.650 a 0.218, o su proporción de 0.472 a 0.159.
  - c2p, c2q, c3 o c1 solos necesitarían MRR negativo: imposible.
- Lectura: en el test real el grupo débil tiene **menos preguntas tipo c2 popular** (verdad con espectros públicos) **y más tipo c3** (verdad fuera de la base). Mover ~26 % de la masa del estrato de c2pop a c3 basta (0.035 / (0.650 − 0.097) ≈ 0.063 de peso, de 0.242).
- También encaja con que en el test el grupo débil tenga más preguntas sin CE o con [M+Na]+ que en el arnés. No verificado (no hay verdad del test).

## 5. Qué subiría más el grupo débil (oráculos, puntos v3.2, IC95)

| # | palanca | oráculo | premio v3.2 |
|---|---|---|---|
| 1 | Recall | verdad ausente → rank 1 | +0.064 [+0.060, +0.069] |
| | | — de eso, c3 | +0.040 |
| | | — de eso, c2pop + c2p + c2q | +0.025 (0.010 + 0.010 + 0.004) |
| 2 | Elección del líder | verdad en top 25 → rank 1 | +0.044 [+0.041, +0.048] |
| | | — solo puestos 2–5 → 1 | +0.025 [+0.022, +0.027] |
| | | — solo puestos 6–25 → 1 | +0.020 [+0.017, +0.023] |
| 3 | Cobertura de modo | cada clase como sus preguntas de dos modos | +0.036 (punto, sin IC) |
| 4 | Profundidad | puntuada > 25 → rank 1 (→ rank 2) | +0.018 [+0.015, +0.022] (+0.009) |

- Para comparar: la distancia con los públicos en ese grupo es 0.127 − 0.080 = 0.047.
- El recall de c2 (+0.025) y la elección del líder (+0.044) son las palancas alcanzables; el recall de c3 es de novo y caro.
- La cobertura de modo no es una acción (el test no trae el otro modo); dice que el déficit de un modo es sobre todo recall y menos CE.
- En los estratos con dos modos o solo negativo los premios son mucho menores (top 25 → 1: +0.021 y +0.007).

## Conclusiones

1. En el arnés el grupo débil vale 0.115 y en el LB 0.080. El total cuadra (0.361 contra 0.353), pero el arnés pone demasiado peso o demasiado acierto en este estrato. El test real tiene ahí menos c2 popular y más c3 (o más preguntas sin CE / con [M+Na]+) que la mezcla v3.2.
2. En el arnés no es «rank 1 o nada»: 40 % rank 1, 26 % en 2–25, 8 % puntuada más abajo, 27 % ausente. El reverso pesa 7 % (públicos: 4.7 %).
3. Una pregunta de un solo modo pierde sobre todo por **recall** (c2: 12–16 % ausente contra 3–5 %) y por tener la mitad de energías de colisión. ICEBERG y la disponibilidad de features casi no cambian.
4. La palanca más grande alcanzable es la elección del líder dentro del top 25 (+0.044 como techo). Le sigue el recall en c2 (+0.025). El 27 % ausente es sobre todo c3.

## Sin verificar

- El reparto real de clases y de «sin CE» del grupo débil en el test oculto.
- El efecto de ICEBERG y la etapa de cabeza (no están en el OOF).
- La definición de los públicos (match > 0.825) no es idéntica a la nuestra (`n_first`, coseno ≥ 0.8).
