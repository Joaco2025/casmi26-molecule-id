# CASMI 2026 — identificar moléculas a partir de espectros de masas

Proyecto integrador de **Reconocimiento de Patrones**: participación en la competencia de Kaggle
[Enveda CASMI 2026: Molecule ID from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

| | |
|---|---|
| Mejor puntuación pública | **0.321** (MRR@25, ref 58834990, 2026-11-24) |
| Lugar en la tabla pública | _por completar el día de la entrega_ (captura en `leaderboard/`) |
| Usuarios de Kaggle | `jqnx25` (Joaquín Castro) · _usuario de Gabriel Cons Valenzuela por completar_ |
| Licencia | MIT (`LICENSE`) |

Mapa del repositorio (estructura pedida por el curso):

```
README.md            este reporte
pyproject.toml       entorno (uv) con versiones fijas
datos/descargar.py   descarga los datos con la API de Kaggle
libretas/            01-exploracion · 02-validacion-y-linea-base · 03-modelos · 04-envio-final
src/casmi/           funciones reutilizables: métrica, química, espectros, pool de candidatos,
                     ranker, LTR, encoder, validación, envío
scripts/             un script por paso del pipeline (construir librería, pool, holdouts, entrenar, validar)
jobs/                los mismos pasos como jobs de SLURM, tal como se corrieron en el clúster Yuca
kaggle/inference/    el notebook de inferencia que corre en Kaggle (infer.py)
tests/               ~460 pruebas (pytest)
experimentos.csv     bitácora: un renglón por experimento
reports/             informes y ledgers de cada fase (la bitácora larga)
leaderboard/         capturas de la tabla y de los envíos
```

---

## 1. El problema

**Qué se predice.** Para cada molécula del test hay de 1 a 16 espectros MS/MS (timsTOF, distintos aductos y
energías de colisión). Hay que proponer **25 estructuras (SMILES) ordenadas** de la más a la menos probable.

**Datos.** `train.parquet` (≈ 2.5 M espectros de librerías públicas, ≈ 274 k estructuras distintas, varios
instrumentos), `test.parquet` (400 moléculas visibles de ejemplo; el test oculto tiene ~400 moléculas y ~1,500
espectros). El organizador permite datos externos públicos y gratuitos (NIST está prohibido); usamos PubChem y
COCONUT como espacio de candidatos (registro en `data/external/SOURCES.md`).

**Métrica: MRR@25.** Para cada molécula, 1/rango de la estructura correcta si está en el top-25 (0 si no), promediado.
La igualdad se decide por el bloque InChIKey-14 tras canonizar tautómeros (RDKit 2026.03.3; implementación propia
verificada contra la oficial en `src/casmi/metric.py`).

**Por qué tiene sentido.** Un químico revisa una lista corta de candidatos, no una sola respuesta: MRR premia
mucho acertar el primero (1.0), todavía algo el segundo (0.5) y casi nada el vigésimo (0.05). Es la métrica natural
de un problema de **recuperación/ranking**, que es como lo planteamos: no clasificamos entre clases fijas (hay
millones de estructuras posibles), sino que **generamos candidatos y los ordenamos**.

El test oculto mezcla tres tipos de moléculas, y eso decide todo el diseño:

| clase | qué es | cómo se puede acertar |
|---|---|---|
| 1 | la estructura tiene espectros públicos | buscar el espectro en la librería |
| 2 | está en PubChem o COCONUT, pero sin espectros | buscar candidatos de la masa correcta y ordenarlos (isómeros) |
| 3 | estructura nueva | generar estructuras que no están en ninguna base |

## 2. Los datos

Lo que encontramos en la exploración y **qué cambió** (detalle y gráficas en `libretas/01-exploracion.ipynb`;
análisis del foro y de los notebooks públicos en `research/`):

- **El test es otro dominio.** El test es timsTOF de extractos de productos naturales; train mezcla Orbitrap, QTOF,
  etc. Solo `enveda-np-examples` es timsTOF. → La clase 1 del arnés se construye con esas moléculas, y las consultas
  de modo positivo llevan la corrección del electrón (−0.549 mDa) igual que el test.
- **Varios espectros por molécula** (1–16, media ≈ 3.75 en el oculto). → Se agregan las evidencias por molécula, y
  el holdout muestrea el número de espectros con 1 + Poisson(2.75) para imitarlo.
- **La mayoría del test no está en la librería.** Nuestra primera submission (búsqueda en librería) sacó 0.166 cuando
  la clase 1 local daba 0.915: implica que solo ~5–10 % del test es clase 1. → Todo el esfuerzo se movió a las
  clases 2 y 3 (pool de candidatos de 92 M estructuras de PubChem ∪ COCONUT ∪ train, y un ranker aprendido).
- **El ~95 % del problema de la clase 2 son isómeros** (misma fórmula, misma masa): la masa sola no distingue nada.
  → Hacen falta señales espectrales que separen isómeros (encoder de espectros, fragmentación in silico).
- **Popularidad.** Las verdades del test tienden a ser estructuras "conocidas" (muchas referencias en PubChem).
  → La popularidad es una feature crucial; quitarla costó −0.018 en el LB (experimento E10).
- **Fuga potencial: `in_train`.** En nuestros holdouts, las verdades de clase 2 y 3 siempre vienen de train, así que
  "estar en train" delataría la respuesta. → **Nunca** se usa `in_train` como feature (lo protege la prueba
  `test_ranking_ignores_in_train_flag`).

## 3. La validación

**Por qué no basta un K-fold.** El LB público tiene ~125 moléculas (1 molécula ≈ 0.004 de MRR) y una Δ entre dos
envíos tiene sd ≈ 0.02. Elegir mirando el LB sería sobreajustarlo. Por eso todas las decisiones se toman con un
**arnés local** (`scripts/run_validation.py`, `src/casmi/validation.py`) que imita las tres clases del test:

- **Partición por estructura, no por espectro.** Se esconde la molécula entera: todos sus espectros salen de la
  librería, y en la variante "honesta" también los vecinos casi idénticos (Tanimoto ≥ 0.85). Clase 3: la verdad sale
  además del pool de candidatos. Así ningún espectro de la misma molécula queda en "train".
- **Clases del arnés** (versión vigente v3.1 + c2 popular): c1 (timsTOF de `enveda-np-examples`), c2′ (producto
  natural sin espectros, muestreado para igualar la distribución de popularidad y de similitud con la librería de
  COCONUT sin espectros), c2″ (solo en PubChem), c2pop (clase 2 popular) y c3 (nueva).
- **5 semillas** de holdout; las semillas 3 y 4 se reservan para confirmar lo que se eligió con 0–2.
- **Los rankers se entrenan con GroupKFold por identidad** y se evalúan fuera de fold.
- **Comparaciones con bootstrap pareado por clúster** (IC 95 %); una mejora se adopta solo si el límite inferior del
  IC es > 0 y no empeora c1 ni c2 popular.
- **Pesos por clase** para proyectar al LB: `0.14·c1 + 0.17·c2pop + 0.12·c2′ + 0.06·c2″ + 0.11·c3` (v3.2, ajustados
  con los envíos anteriores; orientativos).

### Validación contra leaderboard público

| envío | validación local (estimador de la época) | Δ local esperada | LB público | Δ LB |
|---|---|---|---|---|
| Fase 1: librería + pool reducido | v3: 0.165 | — | 0.166 | — |
| Fase 1.5: análogos | v2: 0.356 · v3: 0.212 | v2 +0.204 · v3 +0.047 | 0.227 | +0.061 |
| Pool completo (PubChem) | v2: 0.365 · v3: 0.194 | v2 +0.009 · v3 −0.018 | 0.250 | +0.023 |
| Fase 2b: LTR + encoder (M2) | v2: 0.4105 | ≈ +0.013 (proyección) | 0.293 | +0.043 |
| Fase 3a: candidatos generados sin popularidad | lb_v31 +0.022 | +0.022 | 0.275 | **−0.018** |
| Fase 3b: generados con popularidad + fragmentos | lb_v31 0.3745 | +0.055 (v3.1) / ≈ 0 (v3.2) | 0.301 | +0.008 |
| Fase 3c: selección ampliada de candidatos | pesos v3.2 | +0.011 [+0.008, +0.014] | 0.320 | +0.019 |
| Diagnóstico: COCONUT primero | pesos v3.2 | −0.029 | 0.310 | −0.010 |
| Fase 3e: sin prefijo de librería (**mejor**) | pesos v3.2 | +0.012 (IC > 0 en todas las clases) | **0.321** | +0.001 |

**¿Se parecen? Al principio no, y eso guió cómo cambiamos el arnés:**

- **v2 sobreestimaba ~3×** (solo ~30 % de la ganancia local llegaba al LB). Causa: su clase 2 usaba verdades muy
  populares y con vecinos cercanos en la librería, más fáciles que el test. → Construimos **v3**, que muestrea la
  clase 2 con la distribución de popularidad/similitud real; acertó el nivel de la Fase 1 (0.165 vs 0.166) y la
  magnitud de los cambios de ranker.
- **v3 ordena mal los cambios de pool** (predijo −0.018 al añadir PubChem; el LB subió +0.023): sus verdades de
  clase 2 siempre están en COCONUT, así que PubChem solo les añadía competidores. → **v3.1** añade c2″ (solo PubChem).
- **v3.1 falló el signo con G-nopop** (+0.022 esperado, −0.018 real). Causa: no medía la clase 2 popular, justo la
  que pierde al quitar la popularidad. → **v3.2** añade c2pop y la regla "nada que empeore c2pop o c1".
- Desde v3.2 el **signo** se acierta en los envíos siguientes; la magnitud sigue siendo optimista en cambios cuya
  ganancia local está en c2′/c2″ (la Fase 3e esperaba +0.012 y dio +0.001, dentro del ruido de ±0.02).

## 4. Línea base y ruta de mejora

Cada renglón cambia **una sola cosa** frente al anterior; la bitácora completa (26 experimentos, incluidos los que no
funcionaron) está en `experimentos.csv`.

| paso | qué cambia | validación local | LB |
|---|---|---|---|
| **Línea base (Fase 1)** | similitud coseno contra la librería + candidatos por masa en COCONUT∪train, ordenados por una regla (popularidad, hits de librería) | c1 0.915 / c2 0.127 / c3 0 | 0.166 |
| + análogos espectrales | propagar la evidencia de espectros vecinos a sus estructuras parecidas | v3 c2′ +0.176 [+0.152, +0.202] | 0.227 |
| + pool completo | PubChem (92 M estructuras) como espacio de candidatos | (v3 no lo mide bien) | 0.250 |
| + ranker aprendido (Fase 2) | LightGBM LambdaRank sobre ~56 features por candidato, con un encoder de espectros (transformer) entrenado con fingerprint + InfoNCE | c2b +0.020 [+0.010, +0.030] | 0.293 |
| + candidatos generados con popularidad + fragmentos | ediciones de estructuras cercanas (para la clase 3) y puntuación por fragmentación in silico | lb_v31 +0.055 | 0.301 |
| + selección ampliada (K = 800) | el 29–31 % de las verdades de clase 2 no llegaba al ranker: se amplía la ventana con COCONUT y el encoder | c2′ +0.056 [+0.036, +0.076] | 0.320 |
| − prefijo de librería | quitar una regla de la Fase 1 que forzaba hits de librería arriba; el ranker decide | IC > 0 en c1, c2′, c2″, c3 | **0.321** |

**Lo que no funcionó** (detalle en `experimentos.csv` y `reports/`):

- **Ajustar hiperparámetros**: la rejilla de pesos de la regla (+0.006) y un barrido de 20 configuraciones del LTR
  no superaron con IC > 0 a lo que había.
- **Quitar la popularidad** para no sesgar hacia estructuras conocidas: ganaba en c2′/c3 del arnés y **perdió −0.018
  en el LB**. Fue el error que nos obligó a añadir c2 popular al arnés.
- **Red test-test** (usar los espectros del test entre sí): sin ganancia.
- **Encoders más grandes y ensembles de semillas** (val_cos 0.631 → 0.682): no se tradujo en el ranker.
- **Juez de isómeros e ICEBERG** (forward model): +0.011 / +0.015 en lb_v31 pero bajan c1 o no caben en CPU en
  el tiempo de Kaggle.
- **COCONUT primero** como orden duro: 0.310 (−0.010).
- **Decoder de novo**: +0.0065 a 30 s por molécula; no compensa.

## 5. El modelo final

Pipeline de recuperación + ranking (`kaggle/inference/infer.py`, modelo `ltr_gen_sel_v1_pop_top100_pfxnone`):

1. **Candidatos.** Ventana de masa (por aducto y modo) sobre el pool PubChem ∪ COCONUT ∪ train; selección de hasta
   800 (las 500 primeras por la regla ∪ miembros de COCONUT ∪ vecinos por el encoder) + candidatos generados por
   ediciones de estructuras cercanas (presupuesto de 5 s por molécula).
2. **Features (56 por candidato):** coseno contra la librería, análogos, vecinos (Tanimoto), popularidad
   (log n_sid, log n_pmid), pertenencia a COCONUT, error de masa, similitud con la predicción del encoder, rasgos de
   la generación, puntuación de fragmentación in silico y versiones relativas dentro de la molécula. Lista exacta en
   `features.json` del modelo.
3. **Ranker:** LightGBM 4.7.0 **LambdaRank** (`src/casmi/ltr.py`: `num_leaves=31`, `min_data_in_leaf=50`,
   `learning_rate=0.05`, `feature_fraction=0.8`, `bagging_fraction=0.8`, `lambda_l2=1.0`,
   `lambdarank_truncation_level=60`, `deterministic=True`, `seed=0`), número de árboles por early stopping en
   GroupKFold por identidad. Se reordena el top-100 con un segundo ranker que añade las features de fragmentos.
4. **Encoder de espectros:** transformer sobre picos (`src/casmi/encoder.py`), 20 épocas, AdamW lr 3e-4 con warmup y
   coseno, batch 512; predice el fingerprint de la estructura y se alinea con InfoNCE.

**Cómo se eligieron los hiperparámetros:** barrido de 20 configuraciones del LTR (`reports/fase3_ltr_sweep.md`)
evaluadas en el arnés con bootstrap pareado; se quedó la de truncamiento 60 (mejor en c2 reponderado). K = 800 y
top-100 salieron de curvas de recall por etapa (`scripts/recall_stages.py`).

**Tiempos:** encoder 39 min en 1 GPU AMD MI210; dataset LTR ~1 h 20 min y entrenamiento del LTR ~1.5 h en 32 CPU;
inferencia de las 400 moléculas visibles: 587 s en 4 CPU (Yuca) y ~35 min en Kaggle (el oculto se puntúa en ~1 h,
lejos del límite de 9 h).

## 6. El resultado

| | |
|---|---|
| Envío final (mejor público) | **0.321** — ref 58834990, kernel `jqnx25/casmi26-ruta3-infer` v10 |
| Puntuación privada | no existe todavía: la competencia cierra el 2026-12-14 |
| Lugar | _por completar el 2026-11-30_ de _N_ equipos (captura en `leaderboard/`) |

Historial completo de los 9 envíos en `reports/lb_log.md` y la tabla de la sección 3.

## 7. Qué haríamos con más tiempo

- **Atlas ICEBERG de PubChem** (espectros predichos para 91 M de estructuras; permitido por el organizador): sería
  una señal espectral nueva para la clase 2, que es donde está la brecha con los líderes.
- **Kernel con GPU** para usar el juez de isómeros e ICEBERG en inferencia.
- **Medir la clase 3 en el LB** con un envío cuya única diferencia sea la generación de candidatos.
- **Mejorar el arnés** para que la magnitud de las ganancias en c2′/c2″ se parezca más al LB (hoy acierta el signo).

## 8. Equipo y uso de IA

| integrante | usuario de Kaggle | qué hizo |
|---|---|---|
| Joaquín Castro | `jqnx25` | pipeline completo (fases 1–3): librería, pool de candidatos, arnés de validación, ranker LTR, encoder, envíos |
| Gabriel Cons Valenzuela | _por completar_ | _por completar_ |

**Uso de IA.** Usamos Claude Code (Anthropic) de forma intensiva como asistente de programación y de análisis:
escribir código y pruebas (TDD), preparar y lanzar jobs de SLURM en el clúster, resumir el foro y los notebooks
públicos (`research/`), y redactar informes y este README. Las decisiones (qué probar, qué enviar, qué recursos
externos usar) las tomó el equipo; las reglas que seguía el asistente están en `CLAUDE.md`. Los commits
co-escritos por la IA lo indican con `Co-Authored-By`.

**Ideas de terceros.** Leímos los notebooks y el foro públicos (`research/analisis_notebooks.md`,
`research/forum_digest.md`); de ahí salieron ideas como la propagación por análogos y la importancia de la
popularidad. El código es propio; los recursos externos y su licencia están en `data/external/SOURCES.md`.

## 9. Cómo reproducirlo

Se necesita Python 3.12, [uv](https://docs.astral.sh/uv/), un token de Kaggle (`~/.kaggle/access_token`) y, para el
camino completo, una máquina grande (32 CPU, ~100 GB de RAM, ~30 GB de disco) y una GPU para el encoder. En nuestro
caso todo corrió en el clúster Yuca; cada paso tiene su job en `jobs/` con los comandos exactos.

```bash
git clone <este repositorio> casmi26 && cd casmi26
uv sync --all-extras                       # entorno con versiones fijas (pyproject.toml)
uv run python datos/descargar.py           # train/test/sample_submission → data/
bash scripts/download_external.sh          # PubChem + COCONUT → data/external/ (~7 GB)
uv run pytest -q                           # ~460 pruebas
```

Construcción de los artefactos (en orden; ver `jobs/casmi_phase1.slurm`, `jobs/casmi_fase2_enc_ltr.slurm`,
`jobs/casmi_selG_chain.slurm`):

```bash
uv run python scripts/build_library.py --out data/artifacts/library              # librería espectral
uv run python scripts/build_candidates.py ...                                     # pool de 92 M candidatos
uv run python scripts/make_holdouts_v3.py ...                                     # holdouts del arnés (5 semillas)
uv run python scripts/train_encoder.py ... --epochs 20 --batch 512 --device cuda  # encoder (GPU)
uv run python scripts/build_ltr_dataset.py ...                                    # candidatos + features
uv run python scripts/train_ltr_frag.py ...                                       # LTR final + top-100
uv run python scripts/run_validation.py ...                                       # arnés de 3 clases
```

Submission local con el modelo final:

```bash
uv run python kaggle/inference/infer.py --local --ranker ltr --workers 4 \
  --ltr-gen data/artifacts/ltr_gen_sel_v1_pop_top100_pfxnone \
  --analogs data/artifacts/analogs_kaggle \
  --queries data/test.parquet --sample data/sample_submission.csv --out submission.csv
```

Para Kaggle: `bash scripts/stage_kaggle_assets.sh <versión>` arma el dataset de assets, y `kaggle/SUBMISSION.md`
explica cómo subirlo y correr el kernel. La libreta `libretas/04-envio-final.ipynb` resume este camino.
