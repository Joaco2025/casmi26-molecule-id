# Diagnóstico: arnés local (0.365) vs LB público (0.250)

Fecha: 2026-11-22. Código: `scripts/diagnose_test_vs_harness.py`, job `jobs/casmi_diagnose_test_vs_harness.slurm`.
Jobs: describe 2247259, features holdouts 2247261, features test 2247263, prior 2247301 (el 2247260 es un intento previo, igual pero sin muestras), report 2247329.
Salida completa: `reports/diagnose_test_vs_harness_job2247329.json`. Los parquets por molécula están en `runs/diagnose_test_vs_harness/`.
Regla de ranking evaluada: `pop=1,coconut=0,lib=2,analog=100`, tau 0.8 (la del LB 0.250). Holdouts: `holdout_v2_s0..s4` (std).

## Resumen

1. **El test visible es un placeholder y no dice nada del test oculto.** Sus 1213/1213 espectros son copias byte a byte de filas `enveda-180` de train: 400 estructuras distintas, todas timsTOF y química drug-like. Con exclusión de su propia estructura (LOSO), sus features coinciden con las de **c2b** (tabla 2). No sirve para estimar la mezcla de clases. Aplicado a él, el clasificador "predice" un LB de 0.41–0.55, que contradice el 0.250.
2. **La mezcla de clases implícita en las 3 submissions:** `LB ≈ 0.135·c1 + 0.27·c2`, con RMSE 0.003 en los 3 puntos. El ajuste con c2b es peor (RMSE 0.008). En torno al **60 % del test oculto puntúa ~0 con cualquiera de nuestras configuraciones** (clase 3 y verdades fuera del top-25). El LB sigue a **c2 (productos naturales)**, no a c2b: el peso 0.45 que `mrr_lb_est` da a c2b no está respaldado.
3. **Shift principal: el prior de popularidad.** En el arnés, las verdades c2 tienen espectros públicos (están en train), por eso son populares en PubChem. Las de la clase 2 real, por definición, no los tienen. Con solo `pop`, el MRR@25 dentro de la ventana de 10 ppm es **0.311** para COCONUT con espectros, **0.032** para COCONUT sin espectros y **0.002** para PubChem-only.
4. **Masa y calibración:** no hay offset sistemático para el oculto. El one-electron offset aparece **también en `enveda-np-examples`**, pero solo lo corregimos en `enveda-180`. El efecto es pequeño (0.55 mDa).

## 1. Test visible vs holdouts vs train

| conjunto | instrumento | modo + | [M+H]+ | masa neutra q10/q50/q90 | picos crudos q50 | picos ≥1 % q50 | precursor presente | espectros/mol |
|---|---|---|---|---|---|---|---|---|
| test visible | timsTOF 100 % | 0.81 | 0.79 | 279 / 328 / 374 | 230 | 18 | 0.56 | 3.03 |
| c1 (np-examples) | timsTOF 100 % | 0.70 | 0.50 | 213 / 358 / 622 | 146 | 29 | 0.61 | 2.57 |
| c2 | Orbitrap/QTOF (≥10 etiquetas) | 0.74 | 0.47 | 235 / 378 / 793 | 31 | 16 | 0.54 | 2.64 |
| c2b (enveda-180) | timsTOF 100 % | 0.79 | 0.77 | 280 / 331 / 377 | 229 | 18 | 0.57 | 2.91 |
| c3 | Orbitrap/QTOF | 0.74 | 0.48 | 227 / 386 / 752 | 30 | 15 | 0.53 | 2.60 |
| **oculto (data page)** | timsTOF | ? | ? | rango 157–1159, mediana 348 | ? | ? | ? | 1–16 (~3.75) |

- **Train por librería:**
  - `enveda-180`: 1.15 M espectros, 183 k estructuras, picos crudos q50 138, ≥1 % q50 14.
  - Orbitrap/QTOF (gnps, pluskal, mona, massbank, riken, msdial): 9–57 picos crudos.
  - Energías de colisión: el test visible y c2b usan 20/40/60 y la fusión `20,40,60`; c1 usa sobre todo `20,50`; en c2/c3, el 55 % no tiene CE.
- **Lectura:**
  - Las consultas c2/c3 son Orbitrap/QTOF con ~30 picos crudos; el oculto es timsTOF con ~230 picos crudos (≥1 %: 18 vs 16, comparable tras el filtro de `clean_peaks`).
  - El rango de masa de c2b es estrecho (280–377), como el visible. c2 cubre mejor el rango del oculto.
  - El arnés limita a 3 espectros por molécula (`MAX_SPECTRA`); el oculto tiene 1–16.

## 2. Features sin etiqueta por molécula (medianas)

| grupo | n | hit lib ≥ 0.8 | lib_cos max | nb_mcos max | nb_tani top1 | top_pop | gap regla | pct pop de la verdad | rr regla |
|---|---|---|---|---|---|---|---|---|---|
| c1 | 1225 | 0.86 | 0.91 | 0.92 | 1.00 | 12.2 | 10.8 | 0.9997 | 0.914 |
| c2 | 1000 | 0.22 | 0.35 | 0.87 | 0.57 | 5.2 | 2.3 | **0.995** | 0.458 |
| c2b | 1000 | 0.32 | 0.66 | 0.95 | 0.53 | 1.6 | 2.0 | 0.716 | 0.485 |
| c3 | 1000 | 0.13 | 0.19 | 0.82 | 0.39 | 4.2 | 1.3 | — | 0 |
| test visible | 400 | **1.00** | **1.00** | 1.00 | 1.00 | 1.4 | 7.7 | — | — |
| test visible LOSO | 400 | 0.32 | 0.65 | 0.95 | 0.53 | 1.6 | 1.7 | 0.716 | — |

- **Clasificador softmax** (12 features sin etiqueta; CV agrupada por estructura): accuracy 0.67. Confunde c2 con c3 (337 de las 949 c3 salen como c2).
- **Aplicado al visible:** 80 % c2b y 20 % c1 (LB implícito 0.55). Con LOSO: 78 % c2b (0.41).
- Ninguno explica 0.250, como se esperaba: el visible no es una muestra del oculto.

## 3. Mezcla implícita en el LB

Datos: 3 submissions con su MRR local por clase (reports `..._job2246790`, `..._job2247012`). Ajuste por rejilla de pesos ≥ 0 con suma ≤ 1; el resto puntúa 0.

| modelo | c1 | c2 | c2b | resto (≈0) | RMSE | predicción fase1 / 1.5 / full (real 0.166 / 0.227 / 0.250) |
|---|---|---|---|---|---|---|
| c1 + c2 | 0.135 | 0.27 | — | 0.595 | 0.0029 | 0.165 / 0.231 / 0.247 |
| c1 + c2b | 0.18 | — | 0.155 | 0.665 | 0.0085 | 0.167 / 0.237 / 0.240 |
| c1 + c2 + c2b | 0.135 | 0.27 | 0.00 | 0.595 | 0.0029 | idem c1 + c2 |

- **Leave-one-out (c1 + c2):** c1 0.09–0.14 y c2 0.25–0.37. La predicción del punto excluido falla como mucho por 0.03 (fase1).
- **LB implícito (c1 + c2)** para regla / M1 / M2: std **0.247 / 0.279 / 0.280**; honest 0.242 / 0.283 / 0.285. La proyección del ledger era 0.263.
- **Matiz:** el 0.27 no es la fracción de clase 2. Es la sensibilidad del LB a los cambios de c2 del arnés, es decir, fracción × eficiencia de transferencia.

## 4. Por qué la clase 2 real es más difícil: prior y vecinos

Muestras de 3000 estructuras del pool por estrato, masa 157–1159:

| estrato | N en pool | pop q50 | n_sid q50 | pct pop en ventana q50 | MRR@25 solo pop | R@25 solo pop | vecino lib Tanimoto q50 | ≥ 0.7 |
|---|---|---|---|---|---|---|---|---|
| COCONUT con espectros (≈ verdades c2 del arnés) | 24 k | 4.62 | 28 | 0.995 | **0.311** | 0.64 | 0.75 | 0.61 |
| COCONUT sin espectros | 422 k | 1.95 | 6 | 0.877 | **0.032** | 0.16 | 0.51 | 0.23 |
| PubChem-only sin espectros | 90.9 M | 1.10 | 2 | 0.374 | **0.002** | 0.02 | 0.43 | 0.03 |

Para comparar, el vecino de librería más cercano de las verdades (excluida la propia) da ≥ 0.7 en c2 0.60, c2b 0.34 y c3 0.58.

**Reponderación del arnés.** Post-estratificación de las moléculas c2 con verdad en el pool, por percentil de pop × Tanimoto al vecino de librería, hacia el estrato "COCONUT sin espectros":

| métrica (c2, verdad en pool) | arnés | reponderado a COCONUT sin espectros | reponderado a PubChem-only |
|---|---|---|---|
| rr solo pop | 0.303 | 0.058 | 0.008 |
| regla | 0.496 | **0.352** | 0.406 |
| M1 | 0.626 | 0.522 | 0.609 |
| M2 | 0.627 | **0.537** | 0.638 |

- La reponderación **solo corrige lo que el arnés cubre**: verdades de baja popularidad que sí están en el pool. No corrige la pérdida de los análogos del mismo "series" que existen en train y no en el oculto.
- El estrato PubChem-only tiene pocas moléculas de baja pop/alta Tanimoto en el arnés, así que su estimación es ruidosa.
- **Escenarios con LB 0.250 = f1·0.914 + f2·0.352 + f3·0:**

| f3 (inalcanzable) | f1 (c1) | f2 (c2) | LB regla | LB M1 | LB M2 |
|---|---|---|---|---|---|
| 0.4 | 0.07 | 0.53 | 0.250 | 0.340 | 0.348 |
| 0.5 | 0.13 | 0.37 | 0.250 | 0.313 | 0.318 |
| 0.6 | 0.19 | 0.21 | 0.250 | 0.285 | 0.289 |

El escenario con f1 ≈ 0.13 (el del ajuste del LB) da **f3 ≈ 0.5**: la mitad del test oculto es clase 3 o queda fuera del pool. **M2 esperado en el LB: ~0.28–0.32.**

## 5. Shift de dominio: m/z

| conjunto | modo | error del precursor vs fórmula (mDa, q50) | ppm q50 |
|---|---|---|---|
| test visible (crudo, sin corregir) | + / − | **+0.71** / +0.33 | +2.23 / +0.97 |
| c2b (enveda-180 corregido) | + / − | +0.18 / +0.25 | +0.54 / +0.77 |
| c1 (np-examples, **sin corregir**) | + / − | **+0.62** / +0.16 | +1.84 / +0.42 |
| c2 / c3 (Orbitrap/QTOF) | + / − | +0.02 / −0.01 | ≈ 0 (colas largas: el 12–15 % supera 5 ppm en modo +) |

- La diferencia positivo − negativo vale ~0.4–0.5 mDa ≈ 1 electrón (0.549 mDa) en `enveda-180` **y en `enveda-np-examples`**.
- El oculto viene corregido, así que coincide con nuestra librería en `enveda-180`. Las filas np-examples de la librería quedan desplazadas +0.55 mDa (~1.5 ppm).
- Este desplazamiento no afecta al coseno (tolerancia de 0.01 Da) ni a la ventana de 10 ppm. Es una corrección de consistencia, no la causa del gap.

## Recomendaciones

1. **Reconstruir `mrr_lb_est`.** Pesos aproximados: **0.14·c1 + 0.27·c2_real + 0.59·c3**, donde c2_real es c2 reponderado al estrato "COCONUT sin espectros" con los pesos de la sección 4. Implementarlo como pesos por molécula en `run_validation`.
   - Quitar c2b del estimador, o dejarlo como control. Es química drug-like `enveda-180` y no sigue al LB.
   - Mientras tanto, decidir con `c2_reweighted` y c3, no con c2b.
2. **Nuevo holdout c2' "sin espectros".** Muestrear verdades c2 con probabilidad proporcional al peso del bin (percentil de pop bajo, vecino de librería lejano), u ocultar también sus SIDs de depositantes espectrales (reducir `n_sid`) para simular "sin espectros". Subir `MAX_SPECTRA` a ~16 para parecerse al oculto.
3. **Qué atacar primero:**
   - **(a) Clase 3 / fuera del pool:** ~50–60 % del LB puntúa 0 hoy. Es la palanca más grande. Adelantar la Fase 4 (FRIGID o generación de análogos).
   - **(b) Ranking c2 sin depender de `pop`:** encoder, forward model o juez de isómeros, evaluados en c2 reponderado. M2 pierde menos que la regla al reponderar (0.627 → 0.537, frente a 0.496 → 0.352), porque usa más señal espectral.
   - No invertir en c1 (c1 ≈ 0.14 del LB, ya en 0.91).
4. **Ablaciones de `pop`:** entrenar el LTR con los pesos de reponderación (o sin `pop`/`log_nsid`/`log_npmid`) y medir en c2_real y c3.
5. **Corrección del electrón:** extenderla a `enveda-np-examples` en modo positivo. Cambio en `casmi/data.py`, con test y regeneración de la librería. Efecto esperado mínimo.
6. **Opcional, requiere confirmación del usuario y consume 1 submission:** enviar una submission solo-librería (solo hits ≥ tau) mediría directamente la fracción c1 × MRR c1 del público y separaría f1 de f3.

## Limitaciones

- Solo hay 3 puntos de LB (~125 moléculas, ±0.016), así que el ajuste está poco identificado. Las fracciones son estimaciones de orden de magnitud.
- "Con espectros" se aproxima con `in_train` (solo para estratificar este análisis, nunca como feature).
- La reponderación asume que, condicionado a (pop, Tanimoto), el rr del arnés se transfiere al oculto. No modela la diferencia Orbitrap→timsTOF de las consultas c2.
