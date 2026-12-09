# Inventario de la receta pública de 0.495: qué es cada pieza y si se puede regenerar (2026-11-28)

**Pregunta del usuario:** ¿se pueden regenerar los pesos de las notebooks públicas para usar su receta sin meter cajas negras, y luego mejorarla?

**Fuentes:**
- Las 37 notebooks de `research/notebooks/` (descargadas el 2026-11-19), su `kernel-metadata.json` y sus textos. Se leyeron sobre todo la de 0.495 (taeyangg4) y la notebook base de dmitriigluzdov, cuyas secciones 10–15 traen arquitectura, versiones y fuentes.
- `research/forum_digest.md` §1.2 y §5, para las reglas de reproducibilidad y el riesgo de cada asset.

No se descargó ni se copió nada.

## 1. Genealogía: todo es una cadena de copias

| público | notebook | qué añadió |
|---:|---|---|
| 0.341 → 0.455 | dmitriigluzdov (v13 → v55), sobre canqiang E006 | la base completa (tabla del §2) |
| ~0.465 | «corrected 0.465 baseline» (sanpier y otros) | base E006 + Variant M (w_top 0.25, w_mid 0.75) |
| 0.466–0.472 | sanpier, romanrozen | scorer neural de sanpier (fusión RR, peso 0.15–0.25) |
| 0.477–0.481 | busyaprime, bgunshui, popwenman Gold Apex V22 | ensemble de dos scorers neurales; prior de precisión de masa timsTOF (`V8='MASS'`) |
| 0.484 | guhongbin (= ozertuu + `TAU` 0.80) | overlay de librería externa en el rank 1 (coseno ≥ 0.80, ≥ 4 picos, ≤ 10 ppm) |
| 0.487 | guhongbin v589 | — |
| 0.488 | taeyangg4 | FR 3-25: re-ranker de fragmentos aprendido; los ranks 1–2 no se mueven |
| 0.490 | taeyangg4 | P5 tail: el Engine 1 con otro orden de padres, cuyos candidatos nuevos van a los ranks 3–25 |
| 0.494–0.495 | taeyangg4 / mathleteutd | red de vecinos test-test (λ 0.35) + anclas de train y 2 pasos de propagación (D-L1) |

Lectura:
- **La base es casi todo.** El tramo 0.455 → 0.495 (+0.040) son unas 8 capas de +0.001 a +0.006 cada una, todas por debajo del ruido de una molécula (0.004). Cada autor la eligió entre varios envíos.
- **Las capas no están medidas por separado.** Todos los autores dicen que la misma notebook da ±0.002–0.004 según la máquina, porque las etapas se saltan cuando se acaba el tiempo.

## 2. De dónde salió el 0.455 (versiones de dmitriigluzdov, §14)

| versión | cambio | público | Δ |
|---|---|---:|---:|
| 13 | dos rankers + PubChemLite | 0.341 | |
| 17 | **motor principal v4g + canal PubChem + ICEBERG** | 0.366 | +0.025 |
| 18 | GLACIER como segundo forward model | 0.373 | +0.007 |
| 19 | shortlist de PubChem más profunda + prior de documentación (popularidad) | 0.386 | +0.013 |
| 21 | **fusión con el segundo motor** | 0.401 | +0.015 |
| 24 | GLACIER solo en [M+H]+ | 0.406 | +0.005 |
| 31 | fragment score donde no hay ICEBERG | 0.410 | +0.004 |
| 39–40 | pesos de fusión; GLACIER solo en el reorden final | 0.422 | +0.012 |
| 43 | **E006: fusión por identidad de la métrica + ICEBERG de respaldo** | 0.440 | +0.018 |
| 46–49 | fragment score de respaldo; líder del motor 2 en el rank 2; umbral de promoción de PubChem Δ > 150 | 0.446 | +0.006 |
| 51–55 | árboles de profundidad 6–7; ChEBI + LIPID MAPS; prior enriquecido y FPNet fold-safe | 0.455 | +0.009 |

**Nuestro 0.353 se parece a su v17 (0.366):** un motor con pool, ranker, PubChem e ICEBERG. Lo que ellos tienen y nosotros no es sobre todo **arquitectura de ensamble**:
- un segundo motor independiente;
- fusión por rango recíproco (RRF) con colapso por identidad de la métrica;
- reorden por fórmula con GLACIER/ICEBERG/fragmentos como respaldos encadenados;
- reglas de puesto fijo (líder del motor 2 en el rank 2, PubChem intercalado).

## 3. Pieza por pieza

Columna «regenerable»: ✅ hay código generador y datos permitidos; 🟡 hay código con huecos (semillas, entradas que ya no existen o scripts editados); ❌ no hay generador, así que habría que rediseñarla; 🧱 son datos públicos, basta reconstruirlos con nuestro código.

| pieza | qué hace | dataset | regenerable | riesgo / nota | ¿lo tenemos? |
|---|---|---|---|---|---|
| Pool train + COCONUT (710k) con fragmentos y fingerprints | candidatos del motor principal (±10 ppm, 30 ppm de respaldo) | `ahmedberatozer/casmi26-v2-pool` | 🧱 | — | **sí** (pool propio PubChem ∪ COCONUT ∪ train) |
| PubChem tier (105.9M estructuras ordenadas por masa) | canal PubChem | `ahmedberatozer/casmi26-pubchem-tier` | 🧱 | — | **sí**, en nuestro pool |
| PubChemLite (CC0), ChEBI + LIPID MAPS (CC BY) | candidatos del segundo motor | `cosmicbe`, `franciscoangulo`, `sergiomalv`, `prvsiyan/chebi-lipidmaps` | 🧱 | recurso externo nuevo: requiere el OK del usuario y `SOURCES.md` | **no** |
| LOTUS (CC BY 4.0), NPAtlas (CC BY-NC) | anotación NP y conteo de referencias LOTUS para el prior | `dmitriigluzdov/casmi26-natural-product-knowledge-table` | 🧱 | ídem | **no** |
| Prior de documentación: `ln(1+SID) + ln(1+PMID)`, + 0.5·depositante espectral + 1.0·NP + 0.5·ln(1+LOTUS) | orden dentro de cada lista y canal PubChem | `dmitriigluzdov/casmi26-pubchem-popularity-prior` | ✅ (hay scripts de build) | **la bandera de depositante espectral incluye NIST MSDC**: hay que apagarla | **parcial**: nuestro prior de popularidad; nos faltan NP y LOTUS como bonus |
| FPNet full1 (espectro → fingerprint) | juez principal del motor 1 | `ahmedberatozer/casmi26-fpnet-full1` | 🟡 (código MIT; semillas sin registrar; scripts editados después del run) | riesgo medio | **parecido**: nuestro encoder (val_tani 0.37) |
| FPNet A+B | logits del canal PubChem | `ahmedberatozer/casmi26-v3-models` | 🟡 | ídem | ídem |
| FPNet fold-safe | 0.5× en el canal PubChem | `dmitriigluzdov/casmi26-fold-safe-fpnet` | ✅ (kit de entrenamiento Apache + logs) | bajo-medio | — |
| Rankers LightGBM v4b del motor 1 | orden de candidatos | `ahmedberatozer/casmi26-v4b-models` | 🟡 | ídem ahmedberatozer | **sí** (nuestro LTR) |
| **Segundo motor (BIO + AFIX): features del ranker y filas simuladas** | lista independiente, pesa 0.6 en el RRF | `prvsiyan/casmi26-ranker-features`, `megayak/casmi26-simulated-ranker-rows` | **❌** | **alto: el host dijo «not reproducible»**; además vienen copiadas dentro de `dmitriigluzdov/...v4g-reproduction-assets`, que hereda el riesgo | **no** |
| Generación por modificación de análogos espectrales (biotransformaciones) | candidatos nuevos en el motor 1 y en el P5 tail | dentro del motor v4g | 🟡 (es código) | — | **sí** (`casmi/generate.py`, ediciones) |
| ICEBERG (MSG) | reorden dentro de la fórmula | `ahmedberatozer/casmi26-iceberg` | ✅ (pesos MSG aprobados por el host) | los shims sin licencia son una pregunta abierta, pero usamos los nuestros | **sí** (kernel GPU, 0.353) |
| GLACIER (MSG), solo [M+H]+ | reorden final dentro de la fórmula; en su historia valió +0.007 y +0.012 | `ahmedberatozer/casmi26-glacier` | ✅ | ídem | **lo tenemos y está en pausa** (`scripts/glacier_score.py`; pesos en `data/external/ms-pred/GLACIER`) |
| MetFrag-lite (1–2 rupturas) | respaldo sin forward model | código (Apache, H. E. Aksoy) | ✅ | — | **parecido** (`casmi/fragscore.py`) |
| Scorer neural de sanpier | fusión RR sobre el top 25 | `sanpier/casmi-spectrum-model-v1`, `sanpier/catalogue-experiment-saner` | 🟡 (dicen que se entrenó solo con train y tiene código; no verificado) | medio | **parecido** (encoder + juez) |
| Scorer v80 / scorer v2 de bgunshui | segundo scorer neural del ensemble | `popwenman/casmi26-scorer-train-v80` (kernel), `bgunshui/casmi26-scorer-train-public` | ✅ (kernel de entrenamiento público, ~2.3 h en T4) | bajo | — |
| Prior de precisión de masa timsTOF | ajuste de rank por error en ppm | código | ✅ | — | por verificar como feature explícita |
| Overlay de librería externa en el rank 1 | promueve el hit de librería externa (coseno ≥ 0.80) | `taeyangg4/casmi26-extlib-gnps-full` (GNPS, MassBank, MoNA, MSnLib…, con procedencia por fila) | 🧱 | GNPS es nuevo para nosotros; filas `is_casmi_subset` | **cerrado**: MassBank/MoNA daban ~1 % de identidades nuevas |
| FR 3-25 (FRNet) | re-ranker de fragmentos en los ranks 3–25 | `taeyangg4/casmi26-fr3to25-clean` | ✅ (script de entrenamiento incluido; arquitectura de agentili) | bajo | **parecido** (popfrag) |
| Red test-test + anclas de train (D-L1) | propagación entre espectros del test | código | ✅ | — | **probado como feature, sin ganancia** (`reports/fase3_ltr_sweep.md`) |
| DreaMS (hengck23) | relleno por masa | `hengck23/hengck23-dreams-enveda-casmi26` | ✅ (base aprobada) | — | tenemos los pesos de DreaMS |

## 4. La advertencia más importante: reentrenar suele perder

Los propios autores lo midieron en el tablero:
- **FPNet propio, 7 cambios:** alexchilton y guhongbin reentrenaron FPNet / fe_D con su propio entrenador. Offline daba +26.5 % mejor Tanimoto. En el tablero **perdieron los 7**: 0.418–0.443 frente a 0.456.
- **Modelo neural propio:** bgunshui reemplazó el modelo neural público por uno propio y bajó de 0.479 a **0.460**. Solo funcionó **promediado** con el público (+0.001).
- **Regla del foro:** «cambiar entradas de partes calibradas pierde». Un FPNet distinto en el ranker dio −0.015; un modelo neural «long-trained» con mejor CV offline dio −0.019.

Hay dos explicaciones, y no son excluyentes:
1. **Calibración en cadena.** Los umbrales y pesos de la receta (gates de margen, Δ > 150, w_mid 0.75, TAU 0.80) se ajustaron a mano, con el tablero, para los logits de *esos* pesos. Cambiar una pieza descalibra todo lo de abajo. Regenerar exige rehacer la cadena entera y recalibrar, y eso solo se puede hacer con un arnés fiable o con envíos, que lo sobreajustan.
2. **Los pesos públicos traen algo que el train no da:** datos extra en su entrenamiento, incluso cruces con el test. No hay evidencia directa, pero explicaría por qué un modelo mejor offline pierde.

**Implicación:** «copiar la receta y regenerar sus pesos» **no** daría 0.495. Lo realista es empezar bastante más abajo y tener que recalibrar. Además, el segundo motor (+0.015 en su historia) no tiene generador y habría que rediseñarlo.

## 5. Lo que sí parece trasladable (ideas de arquitectura, no pesos)

Ordenado por lo que valió en su historia y por lo que nos cuesta:

1. **GLACIER en el reorden final dentro de la fórmula,** encadenado con ICEBERG y con fragmentos como respaldos. En su historia valió +0.007 (v18) y +0.012 (v39–40). Ya tenemos los pesos y el script. Lo pausamos por cubrir solo [M+H]+, pero ellos lo usan justo así. Cabe en el kernel GPU.
2. **Fusión RRF con colapso por identidad de la métrica** (`1/(3+r1) + 0.6/(3+r2)`) entre dos listas independientes. El paso E006 valió +0.018. El segundo motor tendría que ser nuestro, por ejemplo una lista ordenada solo por encoder + análogos y otra por LTR; nada del motor BIO+AFIX.
3. **Reglas de puesto fijo** (líder del motor 2 en el rank 2; PubChem intercalado en 2, 4, 6…; ranks 1–2 protegidos). Son baratas y sus autores las midieron en el tablero.
4. **Bonus NP + LOTUS en el prior.** Requiere LOTUS (Zenodo, CC BY 4.0) como recurso nuevo.
5. **Más catálogos** (PubChemLite, ChEBI, LIPID MAPS): solo en el segundo motor. Su propio §13 avisa que cada catálogo añade competidores que desplazan respuestas correctas.

## 6. Propuesta

- **Para gcons (apuesta paralela grande):** reconstruir la arquitectura de ensamble del §5 (puntos 1–3) sobre nuestras piezas y medirla en el arnés.
- **Para esta sesión:** GLACIER en el reorden final (punto 1). Es barato, ya está aprobado y es la pieza con más historia a favor.
- **Recursos nuevos (LOTUS, PubChemLite, ChEBI, LIPID MAPS, GNPS):** solo con el OK del usuario y registrados en `SOURCES.md`.
- **No hacer:** copiar el código de la receta y regenerar sus pesos para subir el público con perillas. Pierde por calibración (§4), el segundo motor no es reproducible y el juego de perillas infla el público sin mover el privado.
