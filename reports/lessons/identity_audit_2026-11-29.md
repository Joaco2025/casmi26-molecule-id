# Auditoría de identidad: claves estándar frente a la identidad de la métrica (2026-11-29, job 2250992)

Script `scripts/identity_audit.py`, job `jobs/casmi_identity_audit.slurm`, números en `identity_audit_2250992.json`
y `runs/2250992/{exports,pool,subs}.json`. Solo mide: producción no cambió. El subagente que la lanzó fue detenido
por el usuario antes de escribir este resumen; lo escribe la sesión principal a partir de la salida del job
(`logs/casmi-idaudit_2250992.out`, 5 tests en verde y 1 xfail documentado).

## Qué se midió

| comprobación | resultado | veredicto |
|---|---|---|
| RDKit en yuca | `rdkit 2026.03.3`, Python 3.12.14 | igual que la métrica oficial |
| Librería: identidades con varias claves estándar | 1,536 de 273,681 identidades (58,374 filas); ninguna fila de librería queda sin acreditar por tener una clave que no está en el pool | sin problema |
| Exclusiones del arnés en la librería | 0 filas de la identidad de la verdad visibles en las 8 clases; un solo caso (c2′, 19 filas) de otra identidad con la misma clave estándar | sin fuga |
| Pool de la clase 3 | en 88 (v3.1) y 96 (v2h) de 1,000 moléculas queda en el pool un gemelo tautomérico de la verdad (122 y 127 filas; 57–59 dentro de las 800 primeras por la regla). El arnés lo quita de la salida, como ya decía `fase3_c3_reachability.md` | conocido; no infla el MRR |
| Submissions reales (23 archivos de kernels) | 400 filas, 25 intentos por fila, 0 intentos duplicados por identidad, 0 SMILES ilegibles | sin problema |
| Error de masa del precursor en train timsTOF | enveda-180 positivo: mediana +2.20 ppm (p95 3.6); con la corrección del electrón, +0.51 ppm. Negativo: +0.75 ppm. Todo muy dentro de la ventana de 10 ppm | sin problema para la ventana |

## El hallazgo: fusionar la evidencia de los gemelos de identidad

Dos filas de la lista con la misma identidad de la métrica y distinta clave estándar (tautómeros) llevan hoy cada
una su propia evidencia (`lib_cos`, `pop`, `log_nsid`, `log_npmid`, `in_coconut`, `in_pool`). Se probó dar a cada
identidad el máximo de sus gemelos antes de entrenar y puntuar, y reentrenar el ranker fuera de fold con el mismo
código de producción (`scripts/ltr_union_cv.py`, 500 rondas; la corrida base reproduce la referencia con Δ = 0):

- **M1:** fusión solo entre filas del pool y la librería. Cambia ~17 mil valores de `pop` y ~1.8 mil de `lib_cos` en 3.8 M filas.
- **M2:** fusión entre todas las filas, generadas incluidas (~21 mil de `pop`, ~7.9 mil de `in_coconut`, ~4 mil de `in_pool`).

| clase | M1 Δ [IC95] | M2 Δ [IC95] |
|---|---|---|
| c1 (v2h) | +0.0007 [−0.0044, +0.0058] | +0.0068 [−0.0002, +0.0148] |
| c1 (v3.1) | −0.0014 [−0.0092, +0.0068] | +0.0014 [−0.0080, +0.0106] |
| **c2 popular** | **+0.0108 [+0.0010, +0.0208]** | **+0.0122 [+0.0027, +0.0226]** |
| c2b | −0.0040 [−0.0107, +0.0030] | +0.0019 [−0.0055, +0.0097] |
| c2′ | +0.0087 [−0.0026, +0.0196] | +0.0071 [−0.0057, +0.0189] |
| c2″ | −0.0026 [−0.0106, +0.0054] | −0.0004 [−0.0090, +0.0074] |
| c3 (v2h / v3.1) | +0.0016 / +0.0046 | +0.0014 / +0.0030 |
| ponderado v3.2 (puntual) | ≈ +0.003 | ≈ **+0.004** |

- **Lectura:** es una corrección de datos, no una señal nueva: la popularidad y la pertenencia de un tautómero
  cuentan para la misma respuesta. Cumple la regla de envío en el punto (c2 popular con IC > 0; c1 no baja), con
  M2 mejor que M1. La ganancia esperada es pequeña (≈ +0.004, por debajo del ruido del tablero).
- **No es fuga:** las filas de librería de la verdad siguen ocultas (tabla de arriba); lo que se fusiona es
  información disponible en inferencia.
- **Para llevarlo a producción haría falta:** calcular la identidad de las filas seleccionadas (hasta 800 por
  molécula) antes de las features, fusionar, reexportar, reentrenar el modelo final y medir el tiempo en el kernel.
