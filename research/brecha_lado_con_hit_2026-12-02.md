# ¿De dónde salen los ≈0.10 del «lado con hit»? Lectura de código, pública contra propia (2026-12-02)

**Tarea de solo lectura.** No se ejecutó Python ni se envió ningún job. Se leyó:
- la libreta base de la vía rápida, `~/casmi26/rapida/base/alexchilton_77arms/casmi26-0-511-what-moved-the-board-77-arms.ipynb` (= junlaii v35-kmax1, 0.511). Abajo, «77arms celda N:L» es la línea L (desde 1) del código de la celda N (índice de `cells`, desde 0);
- la libreta congelada de 0.465 que esa base ejecuta byte a byte (va en base64 en la celda 12; sha256 `d1e757c2…`). Hay copia en claro en `~/casmi26/runs/2251131/kernel_output/p2s_code/frozen_0465.ipynb`. «frozen celda N:L» usa la misma convención;
- el motor 1 de ahmedberatozer, que el commit del clon dejó en `~/casmi26/runs/2251131/kernel_output/v43_v4code/casmi/engine.py`. `library.py` y `spectra.py` de ese paquete **no** están en disco;
- nuestro `casmi/` y `kaggle/inference_gpu_ens4_head/infer.py`;
- `docs/CONTEXTO_YUCA.md`, `reports/lb_log.md`, `reports/lessons/`, `research/digest_notebooks_2026-11-29.md` y `~/casmi26/rapida/BITACORA.md`.

## 1. Aritmética de la brecha por estratos

### 1.1 Lo medido

Todo en el LB público, con unas ~125 moléculas.

| sonda | score | fuente |
|---|---:|---|
| linaje público, base de ishankarnick | 0.500 | digest §1.2 |
| ese 0.500, solo el «grupo débil» (lib_max < 0.825, sin cambio de líder por ExtLib/APRIOR, solo espectros +) | **0.127** | digest §1.2; definición en 77arms celda 53:115 |
| clon de la vía rápida (= 0.511 público) | 0.511 | BITACORA l.44 |
| nuestro 0.353 (59025810) | 0.353 | lb_log |
| ese 0.353, solo sin hit propio (coseno ≥ 0.80) y solo + (59138790) | **0.080** | lb_log l.23 |
| ese 0.353, solo el rank 1 (59132439) | 0.275 | lb_log l.21 |
| 0.321 (modelo anterior a la mezcla), solo con hit propio (58889500) | **0.103** | lb_log l.14 |
| 0.321, sin hit y con top 1 COCONUT (58925162) | 0.172 (el resto sin hit: 0.046) | lb_log l.17 |
| prefijo «hits ≥ 0.80 primero» frente a sin prefijo (58792113 → 58834990) | 0.320 → 0.321 | lb_log l.13 |
| producción actual de la vía propia (ens4 + cabeza, 59192183) | 0.375 | lb_log l.28 |

Las particiones son aditivas: las mismas listas, con relleno `C` fuera del estrato. Por eso las restas son exactas **dentro de cada submission**:
- público: lado con hit = 0.500 − 0.127 = **0.373**;
- nuestro: lado con hit = 0.353 − 0.080 = **0.273**.

### 1.2 Lo derivado y lo supuesto

| cantidad | valor | estatus |
|---|---:|---|
| brecha total (0.500 − 0.353) | 0.147 | medido |
| brecha en el grupo débil (0.127 − 0.080) | 0.047 | **supuesto:** que los dos grupos débiles sean las mismas moléculas (ver abajo) |
| brecha en el lado con hit (0.373 − 0.273) | 0.100 | mismo supuesto |
| brecha total hoy (0.511 − 0.375) | 0.136 | medido; sin reparto por estratos |
| nuestro lado con hit de librería (coseno ≥ 0.80) en el 0.353 | ≈ 0.10–0.11 | **supuesto:** se traslada el 0.103 del 0.321. La mezcla ganó sobre todo en c2′/c2″, que no tienen hit (CONTEXTO l.345–354) |
| nuestro «sin hit y con algún espectro negativo» en el 0.353 | ≈ 0.16–0.17 | derivado: 0.273 − (0.10–0.11) |
| reparto del 0.373 público entre «hit ≥ 0.825», «ExtLib/APRIOR cambió el líder» y «negativo sin hit» | **desconocido** | no existe la sonda |

**Por qué los dos «grupos débiles» no son el mismo conjunto:**
- El público llama hit a `library_max ≥ 0.825`. Es la similitud de tipo 0 del motor 1 (`engine.py:273-287`, `info['lib_max']` en :463), calculada con la limpieza de `SearchCfg`: hasta 256 picos, piso de 0.2 % y sin mínimo de picos emparejados, según los valores por defecto de la versión pública antigua del módulo; la versión exacta no es visible.
- Además cuenta como «confiable» la molécula cuyo rank 1 cambió entre antes del ExtLib y antes del UNIQ (77arms celda 53:110-115).
- Nosotros: coseno de raíz ≥ 0.80, top 64 picos con piso del 1 % y ≥ 3 picos emparejados (`casmi/ranker.py:110`, `casmi/library.py:77-101`, `casmi/spectra.py:11-29`). No tenemos overlay.
- El reparto 0.047 / 0.100 es aproximado y la dirección del sesgo se desconoce. El total de 0.147 sí es firme.

### 1.3 Lectura

Esto es inferencia, no medición.
- Nuestro «lado con hit» no es, sobre todo, «hit de librería». De los 0.273, unos 0.10–0.11 son moléculas con hit de librería y unos **0.16–0.17 son moléculas sin hit que tienen algún espectro negativo** (casi siempre dos modos).
- En el arnés el reparto es al revés: hit 0.147, sin hit con negativo 0.099 y grupo débil 0.115 (`reports/lessons/weak_group_anatomy_2026-11-30.md` §1 y §4).
- En el subconjunto con hit, dos datos dicen que estamos cerca de lo alcanzable:
  - «el mejor hit primero» empata con nuestro ranker en el LB (0.320 frente a 0.321);
  - c1 da 0.92–0.96 en el arnés.
- Hipótesis más probable: buena parte de los 0.10 está en moléculas de dos modos sin hit de librería. Ahí lo que cambia es la base entera (banco FPNet, segundo motor, canal PubChem, GLACIER), no un mecanismo de librería.
- **No está verificado** porque falta el reparto del 0.373 público. La sección 4 propone cómo obtenerlo.

## 2. Diferencias de mecanismo en el lado con hit

Las referencias de la columna «pública» remiten a los archivos listados al inicio.

### (a) Librerías y decisión de «hit»

| # | pública | nuestra | ¿probada? | evidencia |
|---|---|---|---|---|
| a1 | Librería = los 2.5 M espectros de train.parquet, más espectros de MassBank/MoNA/GNPS/MSnLib **solo de estructuras que ya están en train** (`in_train_structure`) | solo train.parquet | **en parte**: se midieron identidades nuevas (GNPS no propagado aporta 908; MassBank/MoNA ~1 %), no espectros extra para estructuras ya presentes | pública frozen celda 36:76-111; nuestra `scripts/build_library.py:18`; `reports/lessons/gnps_e180x_diag_2026-11-28.md` |
| a2 | Similitud por espectro de consulta, mismo modo, ventana por masa de estructura. Tipo 0 (`lib_max`) y tipo 1 (`lib_cos`); en la versión pública antigua del módulo, 0 = coseno y 1 = entropía. Limpieza hasta 256 picos, piso 0.002, sin mínimo de picos. El motor 2 usa entropía con pesos de entropía y, además, una **búsqueda desplazada por la diferencia de precursor** (otro aducto de la misma molécula) | coseno de raíz voraz a 0.01 Da, top 64, piso 1 %, ≥ 3 picos, mismo modo, ±10 ppm | **no** | pública `engine.py:261-305`; frozen celda 32 (desplegada), `molecule_channels`; nuestra `casmi/library.py:77-101`, `casmi/spectra.py:11-29` |
| a3 | Features de librería por candidato: `lib_max`, `lib_mean`, `lib_top3`, `lib_nspec`, `lib_cos` (2.º kernel), `lib_max_rank`, `lib_gap`, `lib_grp_max`, `lib_hit`, `lib_same_adduct`, `lib_x_fz`, `agree_lib`. El motor 2 añade `lib_mean`, `libsh` (desplazada) y `cnt` | `lib_cos` (máximo) y `lib_matched` | **no** | pública `engine.py:66-79`, `:301-305`, `:450-455`; motor 2 `blk_libx`; nuestra `casmi/ranker.py:96-99` |
| a4 | Umbrales: 0.90 = sin canal PubChem (`LIB_TAU`), escudo del líder frente a N-1c, ExtLib y regla de masa; 0.825 = estrato del tier | 0.80 solo define `first`, que hoy solo usan los diagnósticos (`prefix none`) | **sí** el prefijo (0.320 → 0.321); los escudos no aplican porque no tenemos esas etapas | frozen celda 26:12; 77arms celda 3:49, 56, 68; `casmi/gen_rank.py:369-394`; lb_log l.13 |

### (b) Qué va al rank 1 cuando hay hit

| # | pública | nuestra | ¿probada? | evidencia |
|---|---|---|---|---|
| b1 | LightGBM del motor 1 (160 features, 4 boosters), entrenado con su propia simulación: solo se oculta el representante de **la misma librería** (`exclude_lib`). En el visible pone la coincidencia exacta primera (MRR 0.99875) | LTR entrenado en el arnés, donde los hits de coseno ≥ 0.98 en c2b son señuelos (0 de 65). En el visible: 0.108 (0.353) y 0.0775 (ens4) | **en parte**: prefijo 0.80 en el LB solo con el modelo anterior a la mezcla (neutro); puerta 0.98 / 0.999 solo en el arnés (−0.0020 / −0.0001); nunca en el LB con ens4 | `engine.py:144-148`; foro `research/forum/all_threads.md` [M5]; `reports/lessons/visible_exact_match_2026-11-29.md`; CONTEXTO l.609 |
| b2 | Re-orden por popularidad del top 60 del motor 1: `z(score) + 0.15·(lsid + lpmid)`, con los generados en su sitio | `pop`, `log_nsid`, `log_npmid` como features del LTR | **sí**, de forma indirecta (variantes de popularidad, CONTEXTO §11–12) | frozen celda 39:6, 39-48 |
| b3 | RRF con el motor 2, `1/(3+r) + 0.6/(3+r)`; puede cambiar el rank 1 | no hay | **sí** (motor 2 barato, especialistas, fusión con el clon: ours-a 0.505, ours-c 0.508) | frozen celda 45:15-25, 36; CONTEXTO l.517-524, l.619; BITACORA l.204-231 |
| b4 | GLACIER solo en [M+H]+ y proxies [M+NH4]+ / [M−H2O+H]+ en el re-orden final | ICEBERG con líder bloqueado y cabeza al 2 % | **sí** GLACIER (cabeza v2 parada); **no** los proxies, que son sobre todo del grupo débil | frozen celda 41:120, 133-161, celda 45:43; CONTEXTO l.617 |
| b5 | Overlay ExtLib al rank 1 (τ 0.80, ≥ 4 picos, escudo 0.90; banda 0.72–0.80 → rank 2) | no hay | **sí** con MULTIPLEX (0.354, neutro) y con la cobertura de GNPS | 77arms celda 27; CONTEXTO l.492 |
| b6 | UNIQ: si dos moléculas reclaman el mismo rank 1, gana la de mayor coseno modificado contra train (mismo aducto) o, si no hay, la de mayor margen FPNet; la otra sube su rank 2 | no hay | **no** | 77arms celdas 34–35 |
| b7 | Regla de masa timsTOF: si el líder está a más de 5 ppm del centro −1.5 ppm y lib < 0.90, sube el rank 2–3 que esté a ≤ 3 ppm. Prior de masa en los ranks 2–25 (peso 0.15) | `mass_err_ppm` en el LTR, con 0.4–1 % de la ganancia | **no** | 77arms celda 3:43-49, celda 20:431-466; `reports/lessons/mass_leak_2026-11-30.md` §5–6 (verdad del visible a −2.09 ppm; arnés 0.19–1.46) |

### (c) Fuente de candidatos y prior

| # | pública | nuestra | ¿probada? | evidencia |
|---|---|---|---|---|
| c1 | Motor 1: pool train ∪ COCONUT (710k) a ±10 ppm (respaldo 30), más derivados de los 6 mejores análogos (sim ≥ 0.3, 2 pasos, ≤ 150). **Con lib_max ≥ 0.90 la lista no recibe ninguna estructura solo de PubChem** (`untouched`) | pool PubChem ∪ COCONUT ∪ train siempre (10/20/50 ppm) más generados | **en parte**: «COCONUT primero» en todas las moléculas, 0.320 → 0.310; pool solo NP, descartado. **La versión condicionada a lib ≥ 0.90 no** | `engine.py:173-233`; frozen celda 43:64-87; `casmi/ranker.py:19, 59-65`; lb_log l.12; `reports/auditoria_2026-11-24.md` |
| c2 | Canal PubChem si lib < 0.90: intercalado en puestos fijos, o en el rank 1 si `S > 6 y pop ≥ 5` o `rel > 150` | el LTR ordena PubChem junto con todo lo demás | **sí**, en lo esencial (el ranker decide; c2″ medido) | frozen celda 43:25, 71-87 |
| c3 | El motor 2 añade ChEBI, LIPID MAPS y PubChemLite | no | **sí** (curadas E4: +0.003/+0.004, cerrada) | frozen celda 32, `build_pool`; CONTEXTO l.595 |

### (d) Cómo se rellenan los puestos 2–25

| # | pública | nuestra | ¿probada? | evidencia |
|---|---|---|---|---|
| d1 | Consenso «Variant M» con scorers neurales v1 + v80 (rank 1 con `w_top`, el resto con `w_mid` 0.5–0.75) | ens4 + ICEBERG (λ 0.5, líder bloqueado) + cabeza | **sí**, por analogía (cabeza +0.013; tasas de la cabeza) | `research/core_engine/consensus.py:1-60`; CONTEXTO l.613, 621 |
| d2 | Red N-1c y D-L1 (λ 0.35, con anclas) | no en producción | **sí** (0.367, neutra) | CONTEXTO l.614, 622 |
| d3 | Sincronía de masa entre modos (ranks 2–25 fuera de 3 ppm al final) | no | **no**; techo ≤ +0.001 | 77arms celdas 3:61-62 y 25; digest §5 |
| d4 | P5 tail, FR 3-25, APRIOR, NPX, E180X, NPF y tier virtual con `fill [3, 8]` | — | APRIOR, E180X y tier **sí** (nulos o cerrados); NPF y NPX **no** (NPF con fuga en np2) | CONTEXTO l.287, 596, 625; `gnps_e180x_diag_2026-11-28.md` |

## 3. Diferencias no probadas que podrían valer ≥ +0.01

**Sin adornos:** no encontré ninguna diferencia no probada del lado con hit con evidencia de valer ≥ +0.01 en el tablero. Lo que más se le acerca son estas tres. Las doy por probabilidad descendente, que en las tres es baja.

### 3.1 Cómo se representa la búsqueda de librería (a2 + a3)

**Por qué podría valer.** El hit decide entre isómeros cuando varios tienen espectro en librería. Nuestro coseno de 64 picos deja casi idénticos a los isómeros de c2b (0 de 65 hits ≥ 0.98 son la verdad). La entropía con hasta 256 picos, el «mismo aducto», los agregados por espectro y la búsqueda desplazada por precursor son la señal de librería que tiene el motor público y nosotros no.

**En contra:** c1 del arnés ya da 0.92–0.96, y «el mejor hit primero» empata con el ranker en el LB.

**Reproducción con código propio.**
- Sin pesos ni tablas de terceros: la fórmula de la entropía espectral es pública (Li et al. 2021) y el código público solo sirve de receta.
- Funciones nuevas en `casmi/spectra.py`: `entropy_sim` con pesos de entropía y una versión desplazada por la diferencia de precursor.
- `SpectralLibrary.query` devolvería por estructura `ent_max`, `ent_mean`, `ent_top3`, `n_spec`, `same_adduct_max` y `shift_max`.
- **Disco:** la cuota está al 98.7 % y rehacer la librería a 256 picos ocuparía ~5 GB. Alternativa: calcular las features al vuelo desde `data/train.parquet` solo para las filas exportadas.

**Medición en el arnés.**
- `scripts/augment_export.py` sobre los exports honestos de ens4 (2251286 v2h, 2251282 v3.1), con `--mask-where is_generated` y la exclusión del arnés respetada (`exclude_rows`).
- `jobs/casmi_side_feature_cv.slurm`, pareado contra ens4 con 3 semillas en bolsa.
- Hay que leer v3.2, c1, c2 popular y los estratos «hit pos / hit neg» de `weak_group_anatomy`.
- Regla: IC > 0 en s3–4 y Δ por encima del ruido de reentreno (~0.003 en v3.2, ~0.015 por clase).

**Diagnóstico en el tablero.** Si pasa el arnés, dos envíos:
1. el candidato completo contra 0.375;
2. el mismo con `PRIOR_OVERRIDE {'answer_if': 'lib_hit'}`, frente al mismo diagnóstico de producción.

El segundo par aísla el Δ del lado con hit sin el ruido del resto.

### 3.2 Sin candidatos solo de PubChem cuando hay evidencia fuerte de librería (c1)

**Por qué podría valer.**
- Con `lib_max ≥ 0.90`, la lista pública se queda en train ∪ COCONUT ∪ derivados de análogos (frozen celda 43:68-69).
- En un test de productos naturales (0.172 de 0.218 del lado sin hit tiene top 1 en COCONUT), los isómeros de PubChem son sobre todo distractores.
- Nosotros siempre los mezclamos.

**En contra:**
- «COCONUT primero» en todas las moléculas perdió −0.010 en el LB (lb_log l.12; en el arnés c2″ −0.456).
- Hay verdades solo de PubChem en el oculto.
- La versión condicionada toca muchas menos moléculas.

**Reproducción.**
- Interruptor en `prior.json`, por ejemplo `{"lib_gate": 0.90}`, aplicado en `casmi/gen_rank.py` después de puntuar.
- Si el máximo de `lib_cos` de la molécula es ≥ 0.90, las filas con `in_coconut = 0`, `is_generated = 0` y `lib_cos = 0` bajan al final en orden estable.
- No usa `in_train`: `lib_cos > 0` es «esta estructura tiene un espectro de librería que emparejó», computable en inferencia.

**Medición.**
- Offline en minutos sobre `runs/2251291/oof_D.parquet` (ens4), con las columnas que ya trae.
- `lib_cos` del export está calculado **después** de la exclusión del arnés; hay que verificarlo antes con una fila de c2′ conocida.
- Umbrales 0.85 / 0.90 / 0.95; leer c1, c2 popular, c2′, c2″ y c3, y los estratos hit pos / neg.

**Diagnóstico en el tablero.** Un envío contra 0.375 con una sola diferencia. Bandas pre-registradas:
- ≥ 0.383: adoptar;
- 0.371–0.379: neutro;
- ≤ 0.370: descartar.

### 3.3 Puerta «coincidencia casi exacta primero» con el modelo actual (b1)

**Estatus:** probada en parte, no del todo.

**Por qué podría valer.**
- El motor público pone primero la estructura de librería cuando el espectro casi coincide.
- Nuestros modelos de la mezcla y ens4 lo hacen cada vez menos: visible 0.1126 → 0.0775.
- El único test en el LB (prefijo 0.80) fue con el modelo anterior a la mezcla.

**En contra:** con ens4 el visible bajó y el LB subió (0.366 → 0.375). Además el oculto no trae copias exactas.

**Reproducción.**
- Ya existe: `prior.json` `{"prefix": 0.98}` (`casmi/gen_rank.py:387-393`).
- La condición de ≥ 10 picos emparejados de la propuesta (`visible_exact_match_2026-11-29.md`) pide una línea más con `lib_matched`.

**Medición en el arnés.** Ya hecha: t 0.98 → v3.2 −0.0020; t 0.999 con ≥ 10 picos → −0.0001. Habría que repetirla con el orden fuera de fold de ens4.

**Diagnóstico.** Antes de gastar en la puerta, conviene el diagnóstico de la sección 4: si el lado con hit de ens4 + cabeza sigue en ≈ 0.10–0.11, la puerta no tiene de dónde ganar.

**Descartadas como palanca de ≥ 0.01** (no probadas, pero con techo bajo según lo medido):
- **UNIQ (b6):** en el visible del 0.353 hay 0 rank 1 duplicados por texto SMILES, contados con `awk`.
- **Regla de masa timsTOF (b7):** el ranker apenas usa `mass_err_ppm` y el techo de un juez de fórmula perfecto es +0.01.
- **Sincronía de modos (d3):** ≤ +0.001.
- **Proxies [M+NH4]+ para GLACIER (b4):** son del grupo débil.

## 4. Lo que falta para responder la pregunta con datos

El reparto «0.047 débil / 0.100 con hit» depende de que los estratos sean iguales, y no lo son. Además no se sabe qué parte del 0.373 público es hit de librería y qué parte es modo negativo. Tres diagnósticos lo resolverían. Los dos primeros ya están construidos en nuestro código; enviarlos lo decide el usuario y los sube la sesión de envíos:

1. Producción 0.375 con `PRIOR_OVERRIDE {'answer_if': 'lib_hit'}`: nuestro lado con hit de librería, hoy.
2. Producción 0.375 con `answer_if: no_lib_hit` y `ANSWER_MODE = 'has_neg'` (`kaggle/inference_gpu_weak/infer.py:65-75`): nuestro estrato sin hit con negativos.
3. **Vía rápida:** el clon con el modo sonda del tier (`VT_RULE` `probe`, 77arms celda 53:121-124), cambiando el estrato a «solo `library_max ≥ 0.825`».
   - Es su lado con hit de librería.
   - Requiere una línea nueva en la celda 53 del clon; lo decide la vía rápida y no toca `code/`.

Con 1 y 3 se sabe si los 0.10 están en hits de librería (entonces valen 3.1–3.3) o en moléculas de dos modos sin hit (entonces nada de esta tabla es la palanca).

## 5. No verificado

- `SearchCfg` y `casmi/library.py` / `spectra.py` del motor 1 no están en disco. La ventana en ppm, el número de picos, el piso y qué tipo de similitud es 0 o 1 se infieren de la versión pública antigua del módulo (`research/notebooks/beraterolelk__…analog-ranker`).
- Ni la composición del oculto ni la fracción de moléculas con espectros negativos.
- Que el 0.103 del modelo de 0.321 siga valiendo para el 0.353 / 0.375.
- Las condiciones exactas de la sonda de ishankarnick (con o sin `cmp1`, en qué base exacta). Se toman del digest.
