# Lado con hit de librería: puerta PubChem y features de librería más ricas (2026-12-02)

Dos experimentos propuestos en `research/brecha_lado_con_hit_2026-12-02.md` (§3.2 y §3.1), medidos fuera de fold
sobre ens4 con la receta de `ens8_encoder_2026-12-01.md`.
- Selección en las semillas de holdout 0–2. La confirmación en s3–4 solo se lee si pasa la regla fijada.
- Estimador v3.2 con los pesos de `scripts/head_rr_pair.py`. IC95 por bootstrap de clústeres (identidad de la verdad).
- No se integró nada en producción. No se tocó kernel, assets ni Kaggle.

**Veredicto:** ninguno de los dos pasa la regla. No se leyó s3–4.

## Código y jobs

| qué | dónde |
|---|---|
| Entropía espectral (Li et al. 2021, código propio: pesos de entropía, emparejamiento voraz 1 a 1 a 0.01 Da), limpieza a 256 picos | `casmi/spectra.py` (`clean_peaks_raw`, `entropy_weight`, `entropy_similarity`) |
| Features de librería por (molécula, estructura candidata) → parquet lateral | `scripts/lib_features.py` |
| Unión del parquet lateral al cargar (`--side`, faltantes = 0) | `scripts/ltr_union_cv.py` (`join_side`) |
| Puerta PubChem y comparación pareada con estratos | `scripts/lib_hit_exp.py` (`gate`, `pair`) |
| Tests | `tests/test_lib_features.py`, `tests/test_lib_hit_exp.py`; rojo **2252319** (ImportError al colectar), verde **2252324** (45 pasan, con `test_spectra`, `test_ltr_union_cv` y `test_library`) |
| Exp. 1 | `jobs/casmi_lib_gate.slurm`, job **2252327** (17 s) → `reports/lessons/lib_gate_s02_2252327.json` |
| Exp. 2 | `jobs/casmi_lib_feats.slurm`, job **2252328** (36 min, 32 CPU) → `runs/2252328/lib_side.parquet`, `reports/lessons/lib_feats_cv_{cand_s0,ref_s0,ref_s1,cand_s1}_2252328.json`, `reports/lessons/lib_feats_pair_{cand_s0,cand_s1,noise_s0}_s02_2252328.json` |
| Resumen | `reports/lessons/lib_features_2026-12-02.json` |

## Experimento 1: puerta «sin solo-PubChem cuando hay hit fuerte»

**Qué se hizo**
- Base: el orden fuera de fold de ens4, `runs/2251291/oof_D.parquet`. Sus filas son, en orden, las de los exports honestos v2h `runs/2251286/topn` y v3.1 `runs/2251282/topn`. Se verificó posición, semilla, molécula y SMILES.
- El rr recalculado coincide con `enc_swap_D_2251291.json` en 8,450 de 8,450 moléculas.
- Molécula con hit fuerte: `lib_cos_max` de `molecules.parquet` ≥ τ. Es la búsqueda honesta del propio export.
- Candidato «solo PubChem»: `in_coconut = 0`, `is_generated = 0` y `lib_cos = 0`. En esas moléculas va al final, en orden estable.
- **Desviación:** «ni train» se aproxima con `lib_cos = 0`, como propone el research. Una estructura de train sin espectro emparejado cuenta como solo-PubChem. `in_train` no se usó porque delata la verdad del arnés.
- **Comprobación de honestidad:** la fracción de verdades con `lib_cos > 0` es c1 0.68 y 0.67, y **0.00 en c2, c2b, c2′, c2″ y c3**. El `lib_cos` del export ya viene después de la exclusión del arnés.

**Resultado (s0–2, n = 5,070)**

| | τ 0.90 | τ 0.95 |
|---|---|---|
| **v3.2** | **−0.0021 [−0.0032, −0.0009]** | **−0.0013 [−0.0023, −0.0005]** |
| v2h:c1 | +0.0009 [+0.0000, +0.0024] | +0.0007 [+0.0000, +0.0022] |
| v31:c1 | +0.0015 [+0.0001, +0.0040] | +0.0003 [+0.0000, +0.0008] |
| v2h:c2 (popular) | +0.0011 [+0.0000, +0.0031] | +0.0008 [+0.0000, +0.0026] |
| v31:c2′ | +0.0034 [+0.0003, +0.0073] | +0.0025 [+0.0001, +0.0060] |
| v31:c2″ | −0.0504 [−0.0683, −0.0354] | −0.0311 [−0.0446, −0.0191] |
| v31:c3 | +0.0013 [+0.0001, +0.0032] | +0.0004 [+0.0001, +0.0010] |
| v2h:c2b (fuera de v3.2) | −0.1725 [−0.2048, −0.1433] | −0.1087 [−0.1338, −0.0855] |
| moléculas con la puerta activa | 1,276 | 583 |
| verdades bajadas (filas) | c2b 123, c2″ 48, c2′ 11, c2 10, c1 326 | c2b 74, c2″ 29, c2′ 7, c2 7, c1 157 |
| moléculas con rr ↑ / ↓ | 39 / 168 | 20 / 101 |

- Todo el efecto está en el estrato con hit (mejor `lib_cos` ≥ 0.80). Fuera es 0 por construcción.
- La pérdida viene de c2″ y c2b. Ahí la verdad tiene sus espectros ocultos y un vecino de enveda-180 da un coseno ≥ 0.90. La verdad queda solo-PubChem y la puerta la manda al final.
- Las ganancias en c1, c2′ y c3 son reales (IC > 0), pero chicas: ≤ +0.0034.

**Veredicto: no pasa** (Δ < 0 con IC < 0). No se repitió en s3–4.

**Lectura.** La regla pública supone que un hit ≥ 0.90 identifica la estructura o su familia en train ∪ COCONUT. En el arnés, el tipo de molécula c2″ / c2b, cuya respuesta no tiene espectro pero sí un isómero o vecino con espectro casi idéntico, castiga esa suposición con fuerza. El tablero no se probó.

## Experimento 2: features de librería más ricas en el ranker

**Features nuevas**

Se calculan por (molécula, estructura candidata). Solo se escribieron las filas cuya estructura tiene espectros en la ventana: 85,995 filas, unidas a 91,563 de 7.68 M filas del export.

| feature | definición |
|---|---|
| `lib_ent_max`, `lib_ent_mean`, `lib_ent_2nd` | Para cada espectro de consulta, la mejor similitud de entropía contra los espectros de esa estructura del mismo modo (0 si no hay). Luego máximo, media y 2.º mejor sobre los espectros de consulta |
| `lib_cos256_max` | Coseno de raíz con hasta 256 picos, piso 0.2 %, ≥ 3 picos emparejados |
| `lib_mcos_max` | Coseno modificado, desplazado por la diferencia de precursor, ≥ 3 picos |
| `lib_same_adduct` | 1 si el mejor match de `lib_cos256` es del mismo aducto que su consulta |
| `lib_nspec` | Número de espectros de librería de la estructura en la ventana, en los modos de la molécula, después de la exclusión |

**Honestidad**
- Misma librería que los exports (`data/artifacts/library`: filas, índice por `struct_mass`, ±10 ppm, mismo modo).
- Mismo `exclude_rows` de cada holdout por molécula.
- Los picos se releyeron de `data/train.parquet` con la misma corrección de offset que la construcción. **Paridad:** la limpieza a 64 picos de lo releído reproduce los arreglos guardados en 5,000 de 5,000 filas muestreadas.
- Solo se compararon filas de estructuras candidatas del export (2.03 M comparaciones; cálculo en 57 s con 32 workers).
- No se usa `in_train`. No se reexportó nada; el lateral pesa poco.

**Receta**
- `ltr_union_cv.py`, features P1 (`ltr_gen_sel_v1_pop_top100`) + las 7 nuevas, 500 rondas, bolsa de 3, 5 folds.
- Dos pares con la misma semilla y bolsa:
  - semilla 0, candidato contra `enc_swap_D_2251291.json`;
  - semilla 1, candidato contra una referencia reentrenada con semilla 1.
- **Control de ruido:** reentrenar la referencia con semilla 0 reproduce `enc_swap_D` exactamente (Δ 0.0000 en todas las clases). El entrenamiento es determinista y el par de semilla 0 no tiene ruido de reentreno propio. La diferencia entre las semillas 0 y 1 mide ese ruido.
- Ciego: las líneas por clase con todas las semillas que imprime `ltr_union_cv` se filtraron del log. Solo se emparejó s0–2.

**Resultado (s0–2, n = 5,070; candidato − referencia)**

| | par semilla 0 | par semilla 1 |
|---|---|---|
| **v3.2** | **+0.0050 [+0.0018, +0.0080]** | **+0.0050 [+0.0020, +0.0080]** |
| v2h:c1 | **−0.0155 [−0.0305, −0.0030]** | −0.0086 [−0.0223, +0.0039] |
| v31:c1 | −0.0105 [−0.0247, +0.0023] | −0.0116 [−0.0263, +0.0015] |
| v2h:c2 (popular) | +0.0283 [+0.0171, +0.0393] | +0.0238 [+0.0131, +0.0346] |
| v31:c2′ | +0.0090 [−0.0023, +0.0199] | +0.0142 [+0.0051, +0.0234] |
| v31:c2″ | +0.0040 [−0.0032, +0.0113] | +0.0056 [−0.0033, +0.0141] |
| v31:c3 | +0.0029 [−0.0023, +0.0077] | +0.0050 [−0.0007, +0.0111] |
| v2h:c2b | −0.0027 [−0.0104, +0.0056] | −0.0004 [−0.0092, +0.0084] |
| **estrato con hit** (mejor `lib_cos` ≥ 0.80, 1,886 moléculas), aporte a v3.2 | +0.0016 [−0.0003, +0.0035] | +0.0005 [−0.0016, +0.0025] |
| **fuera del estrato** (3,184 moléculas), aporte a v3.2 | +0.0034 [+0.0008, +0.0058] | +0.0045 [+0.0022, +0.0066] |

Media dentro del estrato, semilla 0 (con la semilla 1 igual en signo):
- con hit: c1 −0.008 / −0.003, c2 popular +0.032 (117 moléculas), c2′ +0.047 (74);
- sin hit: c1 −0.061 / −0.049 (101 y 118 moléculas), c2 popular +0.027 (483).

**Veredicto: no pasa.**
- Cumple Δ ≥ +0.003 con IC > 0 en los dos pares.
- **Daña c1:** v2h:c1 −0.0155 con IC < 0 en el par de semilla 0, y las cuatro lecturas de c1 son negativas (−0.009 a −0.016).
- La regla pide «sin daño en c1». No se leyó s3–4.

**Lectura**
- **El lado con hit no gana.** El aporte del estrato con hit está en el ruido: +0.0016 y +0.0005, con IC que cruza 0. La señal de librería más rica no separa mejor a los isómeros con hit. Coincide con lo que ya se sabía (c1 0.92–0.96; «mejor hit primero» empata con el ranker en el tablero). Para la brecha de ≈ 0.10 del research, esta palanca no sirve.
- **La ganancia viene de fuera del estrato con hit**, sobre todo de c2 popular (+0.024 a +0.028).
- **Hipótesis, no medida (no hubo importancia por permutación):** el mecanismo es la «evidencia negativa». `lib_nspec` > 0 con similitud baja dice «esta estructura tiene espectro y no se parece, así que no es la respuesta». En el arnés, a la verdad de c2, c2′, c2″ y c3 se le ocultan **todos** sus espectros. El ranker aprende que tener espectro sin parecerse descarta, y eso cuesta en c1 cuando la verdad tiene espectros que no se parecen (c1 sin hit: −0.05 a −0.06).
- Es la misma señal que la auditoría del 11-24 descartó como regla dura porque bajaba c1. Como feature blanda conserva la ganancia en c2 y conserva el costo en c1.
- Que transfiera al tablero depende de que las respuestas ocultas no clase 1 casi nunca tengan espectros en train. Es la suposición del arnés y **no está verificada**.

## Desviaciones, límites y no verificado

- Exp. 1: «ni train» se aproximó con `lib_cos = 0` (ver arriba). Solo se midieron τ 0.90 y 0.95, como se pidió.
- Exp. 2: la entropía usa emparejamiento voraz 1 a 1 (mayor producto primero), no la fusión de picos del artículo; el test comprueba que coincide con la fórmula de Jensen-Shannon cuando los picos se emparejan exacto. Solo se usó la librería de train (`data/artifacts/library`), sin librerías externas.
- Exp. 2: no se midió la importancia por permutación de las features nuevas. El mecanismo de «evidencia negativa» es una inferencia de dónde cae la ganancia.
- Tests: el rojo se vio en `tests/test_lib_features.py` (ImportError al colectar). Esa interrupción impidió ver por separado el rojo de `tests/test_lib_hit_exp.py`, que no habría podido importar el módulo inexistente.
- Seguridad: durante la sesión se ejecutó por error `python3 -` con stdin vacío en el login node (una línea sin efecto). Se avisó en el informe y no se repitió.
- Archivos nuevos en Lustre: unos 25, contando 8 logs, 9 JSON, 1 parquet y 1 directorio de run. Es algo más que los ~20 indicados.

## Seguimiento del exp. 2: ranker por compuerta (pedido por el coordinador, 2026-12-02)

**Variante fijada de antemano, sin ajustes**
- En cada molécula, si su mejor `lib_cos` (`molecules.lib_cos_max`) es ≥ 0.80 se usa el orden del ranker de referencia (ens4).
- Si es < 0.80, se usa el orden del ranker con las 7 features nuevas.
- No se reentrenó nada. Se arma con el rr fuera de fold por molécula de los dos pares del job 2252328. Es exacto, porque la lista de una molécula depende solo de sus propios scores.
- Código: `scripts/lib_hit_exp.py gatepair` (`gate_rr`). Tests: rojo **2252517** (ImportError de `gate_rr`), verde dentro del job **2252519**.
- Salida: `reports/lessons/lib_feats_gated_s02_2252519.json`.

**Regla fijada:** en s0–2, Δ v3.2 ≥ +0.003 con límite inferior del IC > 0 en los dos pares, y ningún IC < 0 en c1 (v2h, v3.1) ni en c2 popular.

**Moléculas a cada lado de la compuerta (s0–2)**

| clase | con hit (≥ 0.80) | sin hit |
|---|---|---|
| v2h:c1 | 634 | 101 |
| v31:c1 | 617 | 118 |
| v2h:c2 (popular) | 117 | 483 |
| v2h:c2b | 192 | 408 |
| v2h:c3 | 77 | 523 |
| v31:c2′ | 74 | 526 |
| v31:c2″ | 82 | 518 |
| v31:c3 | 93 | 507 |

**Resultado (compuerta − referencia, s0–2)**

| | par semilla 0 | par semilla 1 |
|---|---|---|
| **v3.2** | **+0.0034 [+0.0008, +0.0058]** | **+0.0045 [+0.0022, +0.0066]** |
| v2h:c1 | **−0.0084 [−0.0187, −0.0008]** | −0.0044 [−0.0145, +0.0041] |
| v31:c1 | **−0.0079 [−0.0178, −0.0008]** | −0.0038 [−0.0129, +0.0022] |
| v2h:c2 (popular) | +0.0221 [+0.0131, +0.0319] | +0.0197 [+0.0109, +0.0288] |
| v31:c2′ | +0.0032 [−0.0073, +0.0126] | +0.0090 [+0.0016, +0.0168] |
| v31:c2″ | +0.0020 [−0.0047, +0.0085] | +0.0029 [−0.0051, +0.0104] |
| v2h:c2b | +0.0002 [−0.0061, +0.0071] | −0.0026 [−0.0090, +0.0033] |
| v31:c3 | +0.0021 [−0.0021, +0.0063] | +0.0037 [−0.0015, +0.0094] |
| v2h:c3 | −0.0019 [−0.0060, +0.0022] | +0.0013 [−0.0040, +0.0067] |

**¿Dónde estaba el daño a c1?** Δ medio de c1 dentro de cada lado, con el ranker de features nuevas sin compuerta frente a la referencia:

| | con hit, semilla 0 | con hit, semilla 1 | sin hit, semilla 0 | sin hit, semilla 1 |
|---|---|---|---|---|
| v2h:c1 | −0.0082 (634) | −0.0049 | **−0.0614 (101)** | −0.0317 |
| v31:c1 | −0.0031 (617) | −0.0094 | **−0.0492 (118)** | −0.0234 |

**El supuesto no se cumple.**
- Por molécula, el daño a c1 es entre 3 y 8 veces mayor del lado **sin** hit.
- En aporte a la media de la clase se reparte más o menos mitad y mitad: por ejemplo, v2h:c1 semilla 0 da −0.0071 con hit y −0.0084 sin hit.
- La compuerta quita la mitad con hit y conserva justo la mitad concentrada. Son las moléculas c1 cuya verdad tiene espectros en la librería que no se parecen (coseno < 0.80), que es donde la «evidencia negativa» castiga.

**Veredicto: no pasa.**
- Cumple Δ v3.2 ≥ +0.003 con IC > 0 en los dos pares.
- Pero en el par de semilla 0, c1 tiene IC < 0 en v2h (−0.0084) y en v3.1 (−0.0079).
- **No se leyó s3–4.** Como no pasó, no aplica la estimación de lo que haría falta para llevarlo al kernel.

## Última variante: evidencia negativa separada (pedida por el coordinador, 2026-12-03)

**Qué se midió, en un solo job (2252711)**

Tests: rojo **2252594** (faltaban `parse_perm_groups` y `perm_reports`), verde dentro de 2252711 y 2252840.

1. **Importancia por permutación**, solo informativa.
   - Sobre el ranker con features nuevas, semilla 0. Es el mismo modelo que `lib_feats_cv_cand_s0_2252328`: el entrenamiento es determinista y el par contra ese JSON da Δ 0.0000.
   - Cada grupo se permuta dentro de la molécula. Se lee permutado − intacto en s0–2; un valor negativo quiere decir que el grupo ayuda.
   - Código: `ltr_union_cv.py --perm-groups`, `lib_hit_exp.py perm`. Salida: `lib_feats2_perm_s02_2252711.json`.
2. **Variante fijada de antemano:** features nuevas **sin `lib_nspec`**.
   - **El NaN no hacía falta.** En la implementación, una estructura sin espectros de librería no tiene fila en el lateral y la unión rellena **0**.
   - Sin el conteo, «tiene librería y no se parece» y «no tiene librería» solo se distinguen por el valor de la similitud.
   - Rellenar con NaN haría lo contrario: le daría al modelo esa distinción por la ausencia del valor. Por eso la variante es solo quitar el conteo.
   - Dos pares (semilla 0 contra `enc_swap_D`, semilla 1 contra `ref_s1` de 2252328), sin compuerta y con compuerta 0.80.
   - Salidas: `lib_feats2_cv_nocnt_s{0,1}_2252711.json`, `lib_feats2_pair_nocnt_s{0,1}_s02_2252711.json`, `lib_feats2_gated_s02_2252711.json`.

**1. Permutación (s0–2, permutado − intacto)**

| grupo | v3.2 | v2h:c1 | v31:c1 | c2 popular |
|---|---|---|---|---|
| entropía (3) | −0.0014 [−0.0034, +0.0006] | −0.0103 [−0.0230, +0.0029] | −0.0140 [−0.0261, −0.0021] | +0.0021 [−0.0033, +0.0081] |
| cos256 | +0.0007 [−0.0001, +0.0018] | +0.0011 | +0.0014 | +0.0036 [+0.0008, +0.0074] |
| coseno modificado | −0.0003 [−0.0018, +0.0011] | −0.0067 | −0.0097 [−0.0189, −0.0008] | +0.0052 [+0.0019, +0.0094] |
| mismo aducto | +0.0001 | +0.0026 | +0.0007 | +0.0001 |
| **n.º de espectros** | **−0.0024 [−0.0048, +0.0001]** | −0.0006 | −0.0022 | **−0.0083 [−0.0151, −0.0015]** |

Lectura:
- La hipótesis se confirma en parte. El conteo es lo que más pesa en c2 popular, y también en c2′ y c3, con IC < 0. Es evidencia negativa pura.
- Las similitudes nuevas, en cambio, **sostienen c1**: al permutar la entropía o el coseno modificado, c1 baja.
- En c2 popular, cos256 y el coseno modificado trabajan algo en contra: permutarlos sube c2 popular.

**2. Variante sin `lib_nspec`**

Regla fijada: en s0–2, Δ v3.2 ≥ +0.003 con IC > 0 en los dos pares, y ningún IC < 0 en c1 (v2h, v3.1) ni en c2 popular.

| | sin compuerta, par 0 | sin compuerta, par 1 | compuerta 0.80, par 0 | compuerta 0.80, par 1 |
|---|---|---|---|---|
| **v3.2** | **+0.0048 [+0.0018, +0.0077]** | **+0.0031 [+0.0004, +0.0056]** | +0.0031 [+0.0008, +0.0053] | +0.0027 [+0.0006, +0.0047] |
| v2h:c1 | −0.0070 [−0.0204, +0.0050] | −0.0042 [−0.0173, +0.0088] | −0.0038 [−0.0119, +0.0001] | −0.0049 [−0.0131, +0.0012] |
| v31:c1 | −0.0041 [−0.0183, +0.0094] | −0.0056 [−0.0163, +0.0039] | **−0.0062 [−0.0157, −0.0003]** | −0.0026 [−0.0093, +0.0015] |
| c2 popular | +0.0177 [+0.0074, +0.0289] | +0.0128 [+0.0020, +0.0233] | +0.0138 | +0.0124 |
| c2′ | +0.0118 [+0.0024, +0.0216] | +0.0056 | +0.0065 | +0.0023 |
| c2″ | +0.0069 [+0.0006, +0.0135] | +0.0032 | +0.0058 | −0.0000 |
| c3 (v3.1) | +0.0045 | +0.0071 [+0.0032, +0.0116] | +0.0044 | +0.0060 |
| aporte del estrato con hit | +0.0017 [−0.0003, +0.0037] | +0.0004 | 0 | 0 |
| aporte de fuera del estrato | +0.0031 [+0.0008, +0.0053] | +0.0027 [+0.0006, +0.0047] | igual | igual |

- **Sin compuerta: pasa en s0–2.**
- **Con compuerta: no pasa.** En el par 0, v31:c1 tiene IC < 0; en el par 1, Δ +0.0027 < +0.003. Su s3–4 queda sellado.

**Confirmación en s3–4, leída una vez y solo para la variante sin compuerta** (job **2252840**; salidas `lib_feats2_pair_nocnt_s{0,1}_s34_2252840.json`)

| | par 0 | par 1 |
|---|---|---|
| **v3.2** | **+0.0051 [+0.0016, +0.0085]** | **+0.0048 [+0.0017, +0.0079]** |
| v2h:c1 | −0.0066 [−0.0198, +0.0052] | −0.0032 [−0.0166, +0.0105] |
| v31:c1 | −0.0072 [−0.0218, +0.0072] | −0.0074 [−0.0187, +0.0030] |
| c2 popular | +0.0158 [+0.0026, +0.0290] | +0.0221 [+0.0098, +0.0364] |
| c2′ | +0.0160 [+0.0051, +0.0276] | +0.0120 [−0.0001, +0.0238] |
| c2″ | +0.0005 [−0.0074, +0.0086] | −0.0008 [−0.0097, +0.0076] |
| c2b | −0.0044 [−0.0149, +0.0068] | +0.0010 [−0.0096, +0.0113] |
| c3 (v3.1) | +0.0137 [+0.0068, +0.0221] | +0.0063 [+0.0008, +0.0129] |
| c3 (v2h) | −0.0052 [−0.0131, +0.0020] | +0.0040 [−0.0042, +0.0135] |
| aporte con hit / sin hit | +0.0024 / +0.0027 | +0.0010 / +0.0039 |

**Veredicto: candidata.** Las 6 features nuevas sin `lib_nspec`, sin compuerta, pasan la regla en s0–2 y en s3–4, en los dos pares.

Reservas:
- Las ocho lecturas de c1 tienen punto negativo, entre −0.003 y −0.007, con IC que cruza 0. El costo en c1 es probable aunque no significativo.
- Se aplicó la regla tal como estaba fijada.
- Que transfiera al tablero depende de que las respuestas ocultas no clase 1 casi nunca tengan espectros en train, como supone el arnés. **No está verificado.**

**Qué haría falta para llevarla al kernel** (estimación; no se construyó nada)

- **Features en inferencia:** las mismas 6 funciones de `scripts/lib_features.py` (`window_rows` + `structure_features`), llamadas por molécula sobre las filas candidatas que puntúa el ranker. En el test no hay exclusión.
- **Tiempo:**
  - medido en Yuca: 2.03 M comparaciones para 8,450 moléculas en unos 8 s de pared con 32 workers, es decir **≈ 0.03 s de CPU por molécula**. En los ~400 visibles o ~3,600 ocultos son segundos o pocos minutos de CPU;
  - más una pasada de lectura de picos crudos: releer las filas necesarias de `train.parquet` tardó ~39 s en una sola lectura completa.
  - No está medido en Kaggle.
- **Datos:**
  - opción A, sin assets nuevos: releer los picos crudos de las filas de librería en la ventana desde el `train.parquet` de la competencia, que ya está en el input del kernel, usando `meta.src` de la librería empaquetada y la misma corrección de offset. Así se calculó aquí, con paridad 5,000/5,000;
  - opción B: empaquetar una librería de 256 picos con intensidades crudas. Según el research, unos ~5 GB, y la cuota está casi llena.
- **Modelo:**
  - reentrenar el ranker final con **todos** los exports (v2h + v3.1, todas las semillas) más el lateral `runs/2252328/lib_side.parquet` sin `lib_nspec`, con la receta de producción;
  - rehacer la cabeza (ICEBERG, `reorder` 2 %) sobre el orden del ranker nuevo, porque su umbral se calibró sobre ens4;
  - verificar la paridad entre las features de inferencia y las del arnés en el visible antes de cualquier envío.
- La etapa de cabeza no se midió encima de este ranker. El Δ de arriba es del ranker solo, sin cabeza.
