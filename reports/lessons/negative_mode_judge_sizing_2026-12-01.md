**Veredicto: no vale la pena entrenar un juez de modo negativo.** En el arnés sumaría como mucho +0.0014 [+0.0007, +0.0021] a la cabeza (+0.0024 si también entrara en la fusión). En el test solo el 6.75 % de las moléculas son blanco, frente al 22 % del arnés, así que en el tablero se esperan +0.0004 a +0.0025 incluso con la amplificación ×3.5. Eso queda por debajo del ruido (±0.004).

# Dimensionar un juez de modo negativo para la etapa de cabeza (2026-12-01)

Solo medición. No se entrenó nada. No se tocaron inferencia, assets ni kernels. Nada de Kaggle.

- Script: `scripts/neg_judge_sizing.py all`, con test en `tests/test_neg_judge_sizing.py`. Job 2251501, checkout limpio en `4e4a5b9`.
- Resultados: `negative_mode_judge_sizing_2251501.json`.
- Entradas:
  - cabeza del 0.366: `runs/2251097/head` + `runs/head_stage_oof/rr_v2.parquet`;
  - cabeza ens4 (producción actual, 0.375): `runs/2251392/head` + `head_rr.parquet`;
  - columnas: base `rr:fused`, cruda `rr:raw` y cabeza `rr:ice_only|reorder_r0.020`;
  - modos: `spectra.parquet` de los exports `runs/2248346` y `runs/2248731`.
- IC95: bootstrap de clústeres por identidad de la verdad, 1,000 réplicas, las mismas que usa `head_rerank.Boot`.
- Las Δ de cabeza reproducen los informes: s3–4 +0.0037 en la cabeza del 0.366 y +0.0035 en la de ens4.
- Todo el plan (estratos, subconjuntos s0–2/s3–4/todas, proyección) se fijó antes de ver los resultados. No se amplió nada después.

## 1. ¿Dónde vive la ganancia de la cabeza? (cabeza del 0.366, todas las semillas, n = 8,450)

- «peso»: parte del estimador v3.2 que recae en el estrato.
- «MRR base»: MRR de la lista fusionada, con las clases ponderadas.
- «Δ cabeza»: Δ dentro del estrato, en escala v3.2.
- «aporte»: cuánto de la Δ total (+0.0034) viene del estrato.
- «oráculo»: subir la verdad al puesto 1 cuando está entre las 10 filas de cabeza.

| estrato | n | peso | MRR base | Δ cabeza [IC95] | aporte [IC95] | oráculo | verdad en cabeza |
|---|---|---|---|---|---|---|---|
| solo positivos | 4,521 | 0.54 | 0.572 | +0.0040 [+0.0025, +0.0055] | +0.0023 [+0.0014, +0.0031] | 0.067 | 0.67 |
| **solo negativos** | 686 | **0.09** | 0.571 | **−0.0000 [−0.0019, +0.0019]** | −0.0000 | 0.080 | 0.65 |
| ambos | 3,243 | 0.37 | 0.672 | +0.0032 [+0.0015, +0.0052] | +0.0012 [+0.0005, +0.0020] | 0.071 | 0.78 |
| ICEBERG en ninguna fila | 3,233 | 0.49 | 0.576 | +0.0013 [+0.0005, +0.0021] | +0.0008 [+0.0003, +0.0013] | 0.073 | 0.54 |
| ICEBERG en todas las filas | 5,217 | 0.51 | 0.620 | **+0.0063 [+0.0039, +0.0088]** | **+0.0026 [+0.0016, +0.0037]** | 0.071 | 0.81 |

Cruce (moléculas · Δ cabeza):

| | sin ICEBERG | con ICEBERG |
|---|---|---|
| solo positivos | 1,650 · +0.0012 [+0.0001, +0.0023] | 2,871 · +0.0074 [+0.0039, +0.0109] |
| solo negativos | 685 · −0.0000 [−0.0020, +0.0019] | 1 |
| ambos | 898 · +0.0011 [+0.0001, +0.0023] | 2,345 · +0.0048 [+0.0015, +0.0082] |

- **La hipótesis se sostiene en parte.**
  - El 76 % de la ganancia viene de las moléculas con ICEBERG: su densidad es 5 veces la de las que no lo tienen.
  - Sin ICEBERG la cabeza sí gana algo gracias a las features del ranker: +0.0013, con IC > 0. Pero solo en moléculas con espectros positivos. En las de solo negativos gana exactamente 0.
- **En la cabeza no hay cobertura parcial:** cada molécula tiene ICEBERG en todas sus filas de cabeza o en ninguna (61.7 %).
- **Los huecos del arnés no son solo de modo negativo.** De las 3,233 moléculas sin cobertura, 2,548 tienen espectros positivos que ICEBERG no puntuó (1,650 solo positivos y 898 con los dos modos).
- **El techo es igual en todos los estratos.** El oráculo del líder vale 0.07–0.08 en cada uno, y la cabeza capta un 9 % de ese techo donde hay ICEBERG y un 0 % en los de solo negativos.
- **Por semillas** (con ICEBERG frente a sin él):

  | | con ICEBERG | sin ICEBERG |
  |---|---|---|
  | s0–2 | +0.0058 | +0.0018 [+0.0009, +0.0029] |
  | s3–4 | +0.0073 | +0.0005 [−0.0007, +0.0019] |
  | solo negativos, s0–2 | — | +0.0009 [−0.0008, +0.0033] |
  | solo negativos, s3–4 | — | −0.0016 [−0.0059, +0.0019] |

- **Cabeza ens4** (producción actual): el mismo patrón.
  - Con ICEBERG: +0.0055 [+0.0024, +0.0087].
  - Sin ICEBERG: +0.0011 [+0.0001, +0.0021].
  - Solo negativos: −0.0003 [−0.0025, +0.0018].
  - Aquí sí hay un estrato parcial: el 12 % de las moléculas, porque los scores son los del orden de producción.

## 2. Composición del test visible (400 moléculas)

Fuentes:

- modos: `data/test.parquet`;
- filas de cabeza y scores ICEBERG: los volcados de los kernels del 0.366 (job 2251228) y de ens4 + cabeza (job 2251447). Los dos dan lo mismo.

| | sin ICEBERG | con ICEBERG en todas las filas |
|---|---|---|
| solo positivos | 2 | 274 |
| solo negativos | **27** | 0 |
| ambos | 0 | 97 |

- `with_ice` = 371, igual que en el log del kernel (`head stage … with_ice=371`). La cobertura de las filas de cabeza es del 92.75 %.
- **Blanco de un juez negativo** (sin ICEBERG y con espectros negativos): 27 / 400 = **6.75 %**. En el arnés es el **22.3 %** del peso v3.2. El visible tiene 3.3 veces menos blanco.
- Aviso: el visible son 400 copias de filas de enveda-180 de train (`visible_exact_match_2026-11-29.md`). Su composición de modos es la mejor pista que hay sobre el test oculto, pero no está garantizada.

## 3. Proyección: un juez negativo que rinde como ICEBERG

- Fórmula: Σ_c w_c · (fracción blanco_c) · (Δ media con ICEBERG_c − Δ que la cabeza ya logra en el blanco_c).
  - Blanco: moléculas sin ICEBERG y con espectros negativos (1,583, el 22.3 % del peso).
  - Fuente: moléculas con ICEBERG y espectros positivos.
- Es un techo, por dos razones: supone que el juez negativo es tan bueno como ICEBERG, y la densidad de la fuente puede estar inflada porque ICEBERG puntúa justo donde funciona.

| | cabeza sola | fusión + cabeza |
|---|---|---|
| arnés, cabeza del 0.366, todas | **+0.0014 [+0.0007, +0.0021]** | +0.0024 [+0.0016, +0.0033] |
| arnés, cabeza del 0.366, s0–2 / s3–4 | +0.0012 / +0.0018 | +0.0023 / +0.0027 |
| arnés, cabeza ens4, todas | +0.0010 [+0.0003, +0.0018] | +0.0024 [+0.0016, +0.0033] |
| tablero con la composición del visible (×6.75/22.3 = ×0.30), amplificación ×1 | +0.0004 | +0.0007 |
| ídem, amplificación ×3.5 | +0.0015 (IC hasta +0.0022) | +0.0025 (IC hasta +0.0035) |
| tablero si el test oculto tuviera la composición del arnés, ×1 a ×3.5 | +0.0014 a +0.0049 | +0.0024 a +0.0084 |

- Por clase la densidad es inestable entre semillas. Ejemplo: v2h c2 +0.010 en s0–2 y +0.034 en s3–4; c2′ +0.027 y +0.004. El rango real es ancho.
- Con la composición del visible, todo queda bajo el ruido del tablero (±0.004 por envío) y bajo el umbral de ruido de reentreno (~0.003 en v3.2).

## 4. Datos públicos permitidos en disco, modo negativo con estructura

| fuente | espectros neg. | identidades neg. | identidades nuevas frente al negativo de train |
|---|---|---|---|
| train de la competencia (`data/artifacts/library`) | **639,258** | **112,425** | — |
| · enveda-180 | 265,890 | 74,978 | — |
| · pluskal_ms2 | 207,920 | 24,836 | — |
| · riken / massbank / gnps / mona / msdial / spectraverse / np-examples | 33,492 / 32,940 / 40,816 / 23,362 / 17,035 / 17,414 / 389 | 7,345 / 5,190 / 11,305 / 5,716 / 4,724 / 4,807 / 148 | — |
| MassBank 2026.11 (`runs/2248080/extlib`) | 33,304 | 4,775 | 268 |
| MoNA experimental (`runs/2248080/extlib`) | 282,040 | 99,080 | 466 |
| GNPS ALL sin propagados (`runs/2250757/extlib`) | 160,606 | 22,302 | 35 |
| GNPS MULTIPLEX (`runs/2250765/extlib`) | 0 | 0 | — |
| unión externa | — | 103,682 | **746** |
| train + externas | — | **113,171** | — |

- **Train ya lo tiene casi todo:** las fuentes externas añaden solo 746 identidades negativas.
- Energía de colisión: el 89 % de los negativos de train la tiene (566,878 / 639,968 en `collision_energy_ev`). La ingesta externa (`casmi.extlib`) no la guarda.
- Adductos negativos de train: [M−H]⁻ 460k, [M+HCOO]⁻ 83k, [2M−H]⁻ 56k, [M+Cl]⁻ 27k.
- Ya filtrados en la ingesta:
  - NIST: los registros con «NIST» se descartan en `casmi.extlib`, salvo GNPS-NIST14-MATCHES, permitido por el host. NIST no está en disco.
  - MassSpecGym: no está en disco, solo sus checkpoints, y es solo [M+H]⁺/[M+Na]⁺.

## 5. ms-pred / ICEBERG con adductos negativos

- **El código los admite.**
  - `chem_utils.ion2mass` y `ion2onehot_pos` incluyen [M−H]⁻, [M+CHO2]⁻, [M+Cl]⁻, [M−H2O−H]⁻ y [M−H−CO2]⁻ (posiciones 9–13).
  - El embebido de adducto es una tabla one-hot/multi-hot fija, así que el checkpoint de MassSpecGym puede afinarse con negativos sin cambiar la arquitectura.
  - El checkpoint declara solo [M+H]⁺/[M+Na]⁺. `validate_adducts` rechaza los negativos, y por eso hoy salen NaN.
- **Qué faltaría en el repo:**
  - `scripts/build_iceberg_tims.py`: acepta `--adducts`, pero filtra a enveda-180.
  - `scripts/iceberg_finetune_{gen,inten}.py`: mantienen las condiciones declaradas del checkpoint inicial. Habría que declarar los adductos negativos.
  - `iceberg_score.py` ya mapea [M+CH2O2−H]⁻ → [M+CHO2]⁻.
- **Costo**, por analogía con el afinado timsTOF (`iceberg_tims_finetune_2026-11-27.md`: 119k espectros, 64 CPU, torch de CPU):

  | paso | tiempo |
  |---|---|
  | MAGMa | ~15 min |
  | generador, 4–6 épocas de ~3 h | 12–18 h |
  | predict_gen | ~15 h |
  | intensidades, 5 épocas de ~2.4 h | ~12 h |
  | **total en reloj** | **~40–45 h** (≈ 2,700 CPU·h) |
  | después: puntuar las moléculas negativas del arnés (2 jobs como 2251458/60) | ~1.2 h cada uno |
  | después: paridad GPU del kernel | — |

  - En yuca no hay entorno ms-pred para las MI210. En una L40S, la receta MSG declara hasta 1 d 18 h.
- **Riesgo conocido:** el afinado timsTOF sobre enveda-180 especializó el modelo y hundió las clases de productos naturales (np2 −0.10, c1 −0.087). El 42 % de los negativos de train es enveda-180.

## Lectura

- **La hipótesis se sostiene en parte.** La ganancia de la cabeza está donde hay ICEBERG. En las moléculas de solo negativos la cabeza da 0, mientras que las features del ranker solas sí aportan algo en las positivas sin ICEBERG.
- **El tamaño no alcanza.** Un juez negativo tan bueno como ICEBERG daría +0.0014 en el arnés (+0.0024 con fusión). En el test el blanco es 3.3 veces menor (27 de 400 moléculas). Ni con la amplificación ×3.5 pasa del ruido.
- **Hueco mayor en el arnés, pero no en el test.** En el arnés el mayor hueco de cobertura son moléculas positivas que ICEBERG no puntúa (2,548). En el visible son 2 de 400, así que ampliar la cobertura positiva tampoco es palanca para el tablero.
- **Costo y riesgo altos** frente a esa ganancia: ~40 h de CPU y riesgo de especialización ya observado.
