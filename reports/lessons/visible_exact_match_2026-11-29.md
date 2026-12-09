# El test visible: coincidencia exacta de librería que el ranker no pone primero (2026-11-29)

Salió al revisar el candidato de fusión de gemelos (`twins_merge_candidate_2026-11-29.md`, retenido): en el test
visible todos los modelos tienen un MRR bajísimo. Se comprobó de forma independiente.

## Qué se midió

| comprobación | resultado | job / script |
|---|---|---|
| Submission visible del 0.353 (`runs/2250687/kernel_output/submission.csv`) contra las etiquetas del visible (`runs/diagnose_test_vs_harness/visible_test_labels.parquet`), por identidad de la métrica | **MRR@25 0.108, hit@1 0.010** (400 moléculas) | 2251106, `scripts/visible_check.py` |
| Librería propia consultada como en inferencia (`casmi.ranker.library_hits`) | la verdad es el **mejor hit en 400 de 400**, con **coseno 1.000** (son copias byte a byte de filas enveda-180 de train) | 2251107, `scripts/visible_lib_check.py` |

Es decir: con un espectro idéntico en la librería, el ranker de producción (`prior.json` `{"prefix": "none"}`)
deja la respuesta en el puesto 3–10 o fuera del top 25, por debajo de isómeros generados o de PubChem.

> **Corrección (2026-11-30, `lib_only_audit_2026-11-30.md`):** la hipótesis de abajo era **falsa**. No existen filas
> «solo de librería»: el pool ya contiene las estructuras de la librería (la verdad del visible está en el pool en
> 400/400) e `in_pool = 0` equivale a «candidato generado». Lo que sí se midió: el visible son estructuras
> enveda-180, como c2b, y en c2b los hits de coseno ≥ 0.98 con ≥ 6 picos son siempre señuelos (0 de 65 son la
> respuesta: isómeros con espectros casi idénticos), así que el ranker degrada esa coincidencia. Forzar «casi
> exacta primero» sube el visible a 1.000, pero en el arnés cuesta (t 0.98: v3.2 −0.0020; solo t 0.999 con ≥ 10
> picos es casi neutra, −0.0001) y no gana nada en c1, donde las 48 respuestas con hit ≥ 0.98 ya van primeras. Para
> el score no se toca; para la entrega del curso, la puerta propuesta es `{"cos": 0.999, "matched": 10}`.

## Por qué pasa (hipótesis original, refutada)

- Las verdades del visible son estructuras sintéticas de enveda-180 que casi nunca están en PubChem: entran como
  filas «solo de librería» (`in_pool = 0`, popularidad 0).
- En el entrenamiento del ranker (mezcla v2h ∪ v3.1), las filas «solo de librería con coseno alto» son casi siempre
  **señuelos**: en c2b y c2″ la verdad tiene sus espectros ocultos y los que quedan con coseno alto son vecinos
  estructurales de enveda-180. El ranker aprendió «hit de librería fuera del pool → no es la respuesta», que es un
  artefacto de cómo se construye el arnés.
- El arnés nunca contiene una coincidencia exacta (el espectro de consulta se quita de la librería), así que el
  régimen de coseno ≈ 1 no se entrena ni se mide.

## Cuánto importa para el test oculto

- **Poco de forma directa:** el oculto son adquisiciones nuevas; no hay copias exactas. Y en el tablero, quitar el
  prefijo forzado (coseno ≥ 0.8 primero) no cambió nada: 0.320 → 0.321 (58834990), con el modelo anterior a la mezcla.
- **Lo que queda sin saber:** si el modelo de la mezcla (el del 0.346/0.353), que vio muchos más señuelos de este
  tipo, castiga más que el anterior a las verdades de clase 1 que no están en PubChem (estructuras solo de GNPS o
  MassBank). El diagnóstico `lib_hit` (0.103) se midió con el modelo anterior.
- **Sí importa para la entrega del curso:** un sistema que falla con el espectro idéntico delante es difícil de
  defender.

## Qué hacer (propuesto, no hecho)

1. Medir en el arnés, con el ranker de producción fuera de fold, c1 partido por «la verdad está en el pool / solo
   en librería» y por coseno de la verdad.
2. Regla barata y de riesgo casi nulo: prefijo solo para coincidencias casi exactas (coseno ≥ 0.98 y ≥ 6 picos
   emparejados). En el arnés el prefijo a 0.95 costaba poco frente a quitarlo (`auditoria_2026-11-24.md`, fila
   «umbral 0.90 / 0.95»); a 0.98 debería ser neutro y arregla el visible.
3. Si (1) muestra daño en la clase 1 fuera del pool: reentrenar con los señuelos «solo de librería» de c2b/c2″
   menos pesados, o separar la feature `in_pool` del hit de librería.
