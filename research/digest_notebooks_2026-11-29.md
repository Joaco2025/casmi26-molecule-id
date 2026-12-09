# Digest de los 16 notebooks públicos del 2026-11-29: qué hay de nuevo desde el 11-23

**Fuentes:** código de 16 notebooks (`runs/2250937/kernels/`, `runs/2250938/kernels/`, solo `.ipynb` + `kernel-metadata.json`, sin salidas) y el listado del Code tab ordenado por score (`runs/2250934/lists/kernels_scoreDescending_p*.csv`). No se ejecutó nada, no se descargó nada. Lo ya descrito en `reports/intel_competencia.md` (APRIOR, E180X, NPX, N-1c/D-L1, overlay extlib τ 0.80, FR, P5) no se repite.

**Cómo leer los números.**
- "Medido" = una submission de su autor con una sola diferencia frente a una base, tal como la escribe en el notebook. 1 molécula de rank 2 a rank 1 ≈ +0.004 en el público (~125 moléculas); reruns del mismo código varían ±0.002.
- **Los títulos 0.512–0.522 no son scores medidos.** Ningún notebook "sovereign/apex" trae una tabla de envíos. El listado del Code tab ordenado por score los pone **por debajo** de los 0.509 verbatim: `jtheyogi/...congener-0522` está en el puesto 181, `gengsr` (fork 180), `adityaraj exp338` 173, `rajrajak99 v2450` 82, `mathleteutd dual-adduct` 100; los 0.509 (ishankarnick, goodpjw2008) están en los puestos 36–40, y los 0.510–0.511 (kmax 1) en los puestos 2–30. Los puestos 175–200 rondan 0.500–0.505 (`omerfarukmerey` 0.500 está en el 198). Es una inferencia del orden, no un score exacto, pero basta para decir que **congener, CE fix, sovereign, ENUM, FORMULA y NPF no tienen ganancia demostrada**.
- El techo **medido** del linaje público es **0.511** (alexchilton, ref 59029061 = junlaii `casmi26-v35-kmax1` verbatim).

Duplicados: `jtheyogi/...congener-0522` = `mraz1006/...0513-fork` byte a byte; ambos son `gengsr` + una celda CONGENER; `gengsr` = `adityaraj exp338` + el "CE fix" (una sola celda distinta); `rajrajak99 v2450` = `mathleteutd dual-neural-adduct-aware` con `_AXV_MODE='gate'` en lugar de `'add'`; `rishabh 0.518` = la cadena exp338 sin Stage 12/13 con `ENABLE_EXTLIB2=True`.

---

## 1. Tier de productos naturales virtuales (ishankarnick, 0.505 → 0.509)

### 1.1 Mecánica (celda `VIRTUAL NATURAL-PRODUCT TIER`, módulos `vt_core.py` y `vt_runner.py` embebidos en base64; decodificados y leídos)

**Construcción offline (dataset `casmi26-vt0`, sin código generador publicado):**
- Padres: las 710,701 estructuras del pool de ozertuu (train + COCONUT + LOTUS).
- Transformaciones: las 45 de un paso de `casmi/derive.py` (paquete de ahmedberatozer): metilo, OH, acetilo, azúcar puesto/quitado, doble enlace ±. La lista SMARTS completa de 46 pasos equivalente está en la celda CONGENER (§3): `hexose_O`, `methyl_O`, `hydroxyl_arom`, `deoxyhexose_O`, `pentose_O/Of`, `acetyl_O`, `glucuronyl_O`, `malonyl_O`, `methoxy_arom`, `hydroxyl_aliph`, `methyl_N`, `methyl_c`, `hexose_C`, `coumaroyl/caffeoyl/feruloyl/sinapoyl/galloyl/benzoyl_O`, `sulfate_O`, `prenyl_O/c`, `hydrogenate_CC/CO`, `dehydrogenate`, `oxidize_CHOH` y los 21 inversos (`dehexose`, `demethyl_O`, `dehydroxyl_arom`, …, `decarboxyl`). Cada producto se sanea, debe ser un solo fragmento y su masa exacta debe cuadrar con la Δ de la fórmula (±2 mDa).
- Se quitan los productos que ya están en el pool → **47.7 M** estructuras, ordenadas por masa (`vt_mass`, `vt_off`, `vt_smiles`), con `vt_npar` (nº de padres que lo producen), `vt_tfmask` (bit t = lo produce la transformación t) y `vt_pc` (también es compuesto de PubChem).
- Prior de ruta: tabla `TF_LOGODDS` de 45 valores = log-odds de que un producto de la transformación t sea él mismo una estructura conocida del pool (de −3.7 a +4.2). **En la configuración enviada no se usa** (`W_TF=0`, `W_NP=0`); solo se usa el prior aprendido `vt_lp_e1.npy` (un float16 por fila, dataset `casmi26-vtlp`, "entrenado leave-one-out en el pool"; sin código).

**Puntuación por molécula (inferencia):**
1. Masa objetivo = mediana de las masas neutras de sus espectros. Ventana del tier: error `(target − m)/m·1e6 ∈ [−3.0, +4.6]` ppm (sesgo timsTOF). Mediana ~2,800 filas.
2. `z` = logits de fingerprint de un banco de 3 FPNet (A, B, fold-0): `1.5 · 0.5 · (media por espectro + media del espectro fusionado por modo)`. Para cada fila `f·z` sobre los bits seleccionados del fingerprint binario, z-normalizado dentro de la ventana: `s = (f·z − μ_win)/σ_win + 0.25·lp`.
3. Se recorre por `s`, se colapsa por clave de la métrica, se descartan claves del pool, se guardan K=50.
4. Re-orden neural de los 40 (o 50) primeros: `s + Σ w_m · z_m`, con `z_m` = score del scorer espectro↔estructura m z-normalizado en esos 40; pesos `0.125` (bgunshui v2) + `0.375` (x1full, de ishankarnick) [+ `0.15` v80 en las variantes]. **Cada candidato conserva su `s` original para la regla de fusión** (el orden cambia, el umbral no).
5. Las respuestas de la lista del pipeline se puntúan con el mismo `f·z` y la misma normalización de ventana: `tz_i = (f·z_i − μ_win)/σ_win` (sin prior).

**Fusión (`vt_core.merge`, modo `score`):** se recorren a la vez la lista del pipeline L y los nuevos del tier (orden del paso 4). El candidato virtual j entra delante de la respuesta i si `s_j > tz_i + c`, con `c1 = 1.5` para el rank 1 y `c = 1.0` para los demás, como mucho `kmax` inserciones (10 en el 0.509). Después, `fill = [3, 8]`: los 8 primeros nuevos del tier que no quedaron por encima del rank 3 se colocan como bloque desde el rank 3, siempre por debajo de los ranks 1–2 originales del pipeline. Resultado: en las moléculas donde corre, **los ranks 3–10 son casi siempre del tier**.

**Dónde corre (`strat: 'notrestpos'`):** solo en moléculas con `library_max ≥ 0.825`, **o** cuyo rank 1 cambió el overlay de librería externa, **o** con algún espectro negativo. En el resto ("grupo débil": sin match > 0.825, sin cambio del overlay, solo positivos) no toca nada. Corre al final del pipeline (si NPX va después, hunde los insertos). Presupuesto 6,000 s, CPU (FPNet de 400 moléculas ~1 min), fallo → lista intacta.

### 1.2 Lo medido por su autor (cada fila una submission)

| base | base | con el tier | Δ |
|---|---:|---:|---:|
| l4 λ 0.35 (linaje 0.492) | 0.492 | 0.500 | +0.008 |
| la misma sin ExtLib | 0.485 | 0.493 | +0.008 |
| taeyangg4 0.495 | 0.495 | 0.497 | +0.002 |
| stack APRIOR 0.500 | 0.500 | 0.501 | +0.001 |
| stack 0.505 | 0.505 | 0.509 | +0.004 |

Variantes medidas (alexchilton y goodpjw2008, base 0.509):

| cambio | score | Δ |
|---|---:|---:|
| `c` 1.0 → 0.75 | 0.506 | −0.003 |
| `c` 1.0 → 1.25 | 0.508 | −0.001 |
| **`kmax` 10 → 1** (koushikrudra) | **0.510** | **+0.001** |
| sobre kmax 1: `kmax` 2 / `c1` 1.25 | 0.510 / 0.510 | 0 / 0 |
| tier sobre pablodiegoo v30, dennis6886 (`_AP_LAM` 0.53), ozertuu (`NPX_LAM` 0.38) | 0.509 los tres | 0 |
| E180X 1.0 → 1.1 con el tier | 0.509 | 0 |
| APRIOR término de aducto ausente ×0.5 | 0.505 | −0.004 |
| junlaii: 0.510 + ensamble neural v1/v80 + sync de modos + overlay "adduct-aware" | 0.511 | +0.001 (las tres juntas) |

**Sondas vacías (ishankarnick, una submission cada una):**
- Grupo débil = 0.127 del 0.500. Invertir sus listas → 0.006: **ahí la respuesta está en el rank 1 o no está**; reordenar no puede ayudar.
- Reordenar el grupo débil por similitud a análogos DreaMS de train: 0.500 → 0.472 (→ 0.423 con el doble de peso); los análogos como lista: 0.000.
- El top 25 del tier solo: 0.000 en el grupo débil, 0.024 fuera de él.
- Ordenar el tier por vecinos de red molecular o por prior taxonómico LOTUS: 0.000 las dos veces.
- E180X sobre el linaje 0.492 + APRIOR + tier: 0.501 antes y después.

### 1.3 Datos y reproducibilidad
- Reproducible: pool (train + COCONUT + LOTUS, públicos), transformaciones (SMARTS visibles en la celda CONGENER; `derive.py` es código MIT de ahmedberatozer, solo como receta), ventana, fusión y estrato.
- **No usable:** `casmi26-vt0` y `vtlp` (tablas de otro participante, sin generador), FPNet A/B/fold-0, scorers v2/x1full/v80. Hay que poner nuestro scorer.

### 1.4 ¿Lo tenemos?
- **Construcción, sí:** `scripts/virtual_tier.py` + `casmi.generate.one_step_products` (commit f1ad35c) → `data/artifacts/virtual_tier_v1`: 32.05 M productos (31.47 M nuevos), padres COCONUT + LOTUS, 14 ediciones. Recall (`reports/lessons/virtual_tier_2250973.json`, ventana 10 ppm): la verdad está en el tier en el 53–54 % de c2 popular y c3 (estricto), y **el 31–32 % de c3 que hoy no está en nuestra lista sí está en el tier** (unión lista ∪ tier: 0.29 → 0.61 en v2h c3; 0.32 → 0.63 en v3.1 c3). Ventana mediana ~1,400 filas.
- **Falta:** el scorer en la ventana (nuestro encoder: `f·p` o el LTR sin popularidad), la regla de fusión `c`/`c1`/`kmax`/`fill`, el estrato `notrestpos` y un prior de ruta propio (p. ej. `vt_npar` y la tabla de log-odds por edición, que sí podemos medir nosotros; el `vtlp` habría que re-entrenarlo nosotros).
- Diferencia de transformaciones: nos faltan los acilos fenólicos (cumaroil, cafeoil, feruloil, sinapoil, galoil, benzoil), malonilo, glucuronilo, sulfato, prenilo y metoxi aromático. Son baratos de añadir con los SMARTS de §3.

---

## 2. Variantes del tier

| variante | qué cambia (código) | medido |
|---|---|---|
| **kmax 1** (koushikrudra `lb-0-51-casmi2-kmax-1`; copiado por ozertuu, junlaii, alexchilton) | `kmax: 10 → 1`: una sola inserción por margen; el resto de los candidatos del tier entra por el bloque `fill [3, 8]` | **+0.001** (0.509 → 0.510) |
| **mathleteutd "reach rank 2 + gated rank 1"** | `c: 1.0 → 0.6`; `c1` dinámico con APRIOR: `Δll` = log-verosimilitud del patrón de aductos observado para el primer virtual nuevo menos la del líder (recortado a ±4 nats); `c1 = 1.25` si `Δll ≥ 0.5`, `2.0` si `Δll ≤ −1.5`, si no 1.5 | la regla de aductos sola: 0.509 (= base). El cambio de `c` "no se ha puntuado" según el autor; el Code tab lo pone en el puesto 34 (≈ 0.509). Ojo: `c` 0.75 ya perdió −0.003 en alexchilton |
| **mathleteutd "dual-neural + adduct-aware VNPs"** | `_AXV_MODE='add'`: suma `0.25·Δll` (el mismo peso que el prior aprendido) al `s` de los virtuales y a la `tz` de la lista; `_AXV_HOLD1=True`: los aductos solo pueden impedir que un virtual llegue al rank 1, nunca ponerlo | "no puntuado" según el autor; puesto 100 en el Code tab (≈ 0.505–0.509) |
| **rajrajak99 "adduct-gated VNPs 518"** | lo mismo con `_AXV_MODE='gate'`, `HOLD1=False` | sin tabla; puesto 82 |
| **rishabh "virtual tier consensus 0.518"** | `c1 1.5`, `fill [3, 8]`, `kmax 10`, 3 scorers (+v80 0.15), `NEURAL_K 50`, GPU, `ENABLE_EXTLIB2=True` (fuente C de librería) | sin tabla; puesto 37 (≈ 0.509). El "0.518" es un objetivo |
| **adityaraj/gengsr/jtheyogi** | `c1 1.35`, `fill [2, 10]`, `kmax 10`, 3 scorers. El texto dice "cero desplazamientos de ranks 1–2", pero con `c1 = 1.35` el modo `score` **sí** puede poner un virtual en el rank 1 (el `fill` solo protege la colocación del bloque) | sin tabla; puestos 173–181 (≈ 0.500–0.505) |

Lectura: la única variante con delta medido es **kmax 1 (+0.001, ruido)**. Bajar `c` pierde; tocar `c1` no mueve nada.

¿Lo tenemos? APRIOR propio sí (`casmi/aprior.py`, `data/artifacts/aprior_v2`; como señal de ranking fue nulo en np2: +0.002 [−0.002, +0.006]). La compuerta de aductos sobre el tier es trivial una vez que exista el tier fusionado.

---

## 3. CONGENER (kozykappa, celda final de jtheyogi "0522")

**Mecánica.**
1. Moléculas "confiables" = `library_max ≥ 0.825` o rank 1 cambiado por el overlay ExtLib. "Débiles" = no confiables y solo espectros positivos.
2. Para cada aducto `[M+H]+` y `[M−H]−`: pares (T no confiable, S cualquiera) cuya diferencia de precursor coincide con la Δ de uno de los 46 pasos de §1.1 (tolerancia `max(3 mDa, 8 ppm)`).
3. El par se acepta si el coseno modificado entre T y S (mismo aducto, código N-1c) es `≥ 0.70` con `≥ 6` picos.
4. Se aplica ese paso a la identidad de S (su rank 1, antes de UNIQ si S es confiable) con RDKit (`RunReactants`, ≤ 60 productos, un fragmento, masa exacta ±2 mDa).
5. Los productos se ordenan por: S confiable primero, presencia en el tier virtual, score del tier, fragscore (`frag_rescore`, ≥ 0.15 o estar en el tier para pasar), coseno.
6. Inserción: en T débil, hasta 2 productos en los ranks 2–3; en T no confiable pero no débil, 1 producto en el rank 3. **El rank 1 nunca cambia**; como mucho 2 estructuras nuevas por lista; tope de 900 s.

**Medido:** nada. El notebook no trae tabla; el Code tab lo pone en el puesto 181 (≈ 0.500–0.505), debajo del 0.509 sin congener. kozykappa tiene otro notebook (`casmi26-0511-combo-vt`, puesto 7) que no se descargó.

**Datos:** solo test + RDKit + la lista propia. 100 % reproducible.

**¿Lo tenemos?** No. Tenemos red test-test como feature del LTR (`casmi/netfeat.py`, sin ganancia en el arnés) y `fragscore`, pero no la generación "paso aplicado a la respuesta del vecino". El arnés no tiene series de congéneres del test, así que solo se puede medir en el LB.

---

## 4. "CE fix" y Stage 12 "Sovereign Proprietary Apex"

- **El "CE fix" (gengsr) es un bug de exp338:** su Stage 12 leía `test.parquet` con la columna `collision_energy`, que no existe; la celda fallaba cerrada y **nunca corría**. gengsr lee todas las columnas y toma la mediana de `collision_energy_ev` (si no hay, el primer número de `collision_energy_orig`; si no, 20 eV). Es la única celda distinta entre exp338 y gengsr.
- **Qué hace Stage 12** (solo ranks 3–25, ranks 1–2 bloqueados, orden `−1.5 ln(rank) + Δ`):
  - halógenos: `−2.0·n_Cl` y `−4.0·n_Br` si el espectro no tiene el par isotópico `prec + 1.997` con razón 0.15–0.60 (Cl) o 0.70–1.30 (Br). Como un MS2 aislado casi nunca contiene el M+2 del precursor, en la práctica **penaliza todo candidato halogenado**;
  - doble modo (aductos + y − en la molécula): `−1.8` si el candidato no tiene grupo ácido (SMARTS), `+0.5` si tiene ácido y base;
  - pérdidas neutras a CE ≤ 35 eV (hexosa, desoxihexosa, pentosa, glucurónido solo si el candidato tiene azúcar; CO₂, H₂O, acetilo): `+0.4·min(1.5, Σ peso·intensidad)`;
  - `+0.4` si su andamio genérico de Murcko es igual al del rank 1.
- **Medido:** nada. exp338 está en el puesto 173 y gengsr en el 180: arreglar el bug no movió el score de forma visible.
- **Reproducible:** sí, son reglas. **¿Lo tenemos?** No, y no vale la pena: es un APRIOR y un "isómero hermano del líder" hechos a mano, sobre ranks que valen poco.

---

## 5. Sincronía de masa neutra entre modos ([M+H]+ / [M−H]−)

**Mecánica** (`_dual_mode_mass_sync`, antes del overlay ExtLib): para las moléculas que tienen espectros `[M+H]+` **y** `[M−H]−`:
- `nm+ = (mediana(prec+) − 1.007276)·(1 − 1.5e−6)`;
- `nm− = (mediana(prec−) + 1.007276)·(1 − 1.5e−6)`;
- si los dos discrepan ≤ 25 ppm, `nm = (nm+ + nm−)/2`. Los candidatos de los ranks 2–25 con `|masa exacta − nm|/nm > max_ppm` van al final de la lista, en orden estable. Rank 1 fijo.
- `max_ppm`: 3.0 en junlaii/alexchilton (0.511) y mathleteutd; 4.5 en la cadena exp338/rishabh.

**Medido:** solo junto con otras dos capas (0.510 → 0.511). Sin delta aislado.

**¿Lo tenemos?** En parte: `casmi.ranker.molecule_mass` ya usa la mediana de las masas neutras de todos los espectros, sumando ambos modos, y el LTR tiene `mass_err_ppm`. No tenemos la regla dura de 3 ppm ni la corrección −1.5 ppm. Se puede medir en el OOF del arnés en minutos (las preguntas con ambos modos).

---

## 6. Overlay de librería externa "adduct-aware" (cadena v30/v31)

- El código de emparejamiento por masa neutra y aductos compatibles (11 aductos, `POS_COMPAT = {[M+H]+, [M+NH4]+, [M−H2O+H]+}`, `NEG_COMPAT = {[M−H]−, formiato, acetato}`, ventana `nm·12 ppm + 2 mDa`) existe, pero **está apagado en todos los notebooks leídos** (`EXTLIB_CROSS_ADDUCT = False`; `ENABLE_EXTLIB2 = False` salvo en rishabh). Corre la búsqueda por `precursor_mz` (10 ppm + 2 mDa) de siempre.
- Lo que sí corre y es posterior al 11-23:
  - un filtro de masa exacta de 15 ppm entre la estructura del match y la masa neutra de la consulta (rechaza el match si falla);
  - el filtro NIST (`source_library`);
  - el hedge de banda 2, con coseno en [0.72, 0.80) → rank 2.
  
  Lo demás es igual que antes: τ 0.80, ≥ 4 picos, escudo si el match propio ≥ 0.90, líder desplazado al rank 2.
- El coseno es de raíz de intensidades con emparejamiento voraz a 0.015 Da. **Medido:** nada aislado. Las cifras de su markdown (0.5447 → 0.5611) son de una simulación sintética.
- **¿Lo tenemos?** Sí: `casmi.overlay_stage` (MULTIPLEX, 59081101: 0.354, neutro). El filtro de masa exacta es una línea; conviene comprobar que lo tenemos.

---

## 7. NPF, prior de familia de producto natural (en la cadena v30+)

**Mecánica.**
1. A cada estructura de `natural_products.parquet` (tabla de dmitriigluzdov) se le asigna su `np_pathway` (vía NPClassifier).
2. `ratio_k = P(k | enveda-np-examples, suavizado con 20 pseudo-ejemplos) / P(k | tabla)`, solo para familias con ≥ 0.5 % de la tabla.
3. Los candidatos de la tabla llevan su familia; los demás, `p(k | estructura)` de un LightGBM multiclase (30k estructuras, features stereo-free de NPX).
4. `score = clip(ln Σ_k p_k·ratio_k, ±2)`; ranks 2–25 por `−1.5 ln(rank) + 0.35·score`. Compuerta: ≥ 100 ejemplos con familia, accuracy de holdout ≥ 0.6, `max |ln ratio| ≥ 0.25`.

**Medido:** nada en los notebooks leídos. Hay forks "kmax1+npf" (jiyuhao1213) y "npf-c125-512" (rajrajak99) que no se descargaron.

**Datos:** la vía NPClassifier viene en COCONUT/LOTUS, así que se puede reproducir con nuestra copia de COCONUT. **Riesgo para nosotros:** las 250 np-examples son nuestro panel np2; calibrar con ellas y medir con ellas es fuga.

**¿Lo tenemos?** No. Lo más parecido (diversidad forzada por familia en 2–25, `reports/lessons/slate_slots_2026-11-29.md`) pierde en el arnés.

---

## 8. FORMULA: posterior de fórmula estilo FIDDLE como seguro de rank 2

**Mecánica.**
1. Seis LightGBM regresores, uno por elemento (C, H, N, O, P, S), entrenados con 40k espectros de enveda-180 binneados a 0.5 Da (2,000 bins, máximo normalizado a 1).
2. Por molécula se promedia la predicción sobre todos sus espectros.
3. Posterior sobre las fórmulas únicas de su lista: `p ∝ exp(−‖n_pred − n_f‖²/(2·2²))`.
4. Si la fórmula del rank 1 tiene `p < 0.01` y alguna de los ranks 2–6 tiene `p > 0.90`, ese candidato pasa al rank 2.

**Medido por su autor (en el propio código):** "en el panel se activa 11–22 veces, **Δ MRR exactamente 0.00000**". No hay delta de LB.

**¿Lo tenemos?** No. Nuestro techo con un juez de fórmula perfecto es +0.01 (`reports/lessons/techos_isomeros_2026-11-26.md`). No prioritario.

---

## 9. Stage 13: enumeración biosintética de novo de un paso para la clase 3 (adityaraj exp338)

**Mecánica.**
1. Para cada molécula y cada transformación t de `derive._TRANSFORMS`, busca padres en `pool_popularity.csv` a masa `M − Δ_t` (10 ppm, mínimo 2 mDa).
2. Si hay más de 20, se queda con los 20 de mayor `f·z` (FPNet fold-safe) y aplica `derive.apply_transform` (≤ 12 productos por padre).
3. Puntuación: `RR(ln(1 + n_padres)) + RR(f·z)`, con RR = 1/(1 + rango).
4. Inserta los 6 mejores en los ranks 3–8 de **todas** las moléculas, sin compuerta. Hay UNIQ entre moléculas; los ranks 1–2 quedan bloqueados.

**Medido:** nada (puesto 173). Pisa los ranks 3–8 justo donde el tier (§1) ya pone su bloque `fill`.

**¿Lo tenemos?** Lo cubre nuestro tier virtual (§1.4), con más recall. No reimplementar aparte.

---

## 10. voidhydra FRIGID510

**Mecánica** (celdas de heliosli copiadas):
1. Un watcher en segundo plano espera a que el pipeline exporte `submission.csv`.
2. Toma la fórmula del rank 1 de cada molécula y lanza `frigid_runner.py` en la **segunda T4** (`CUDA_VISIBLE_DEVICES=1`) hasta `NB_T0 + 8.2 h` en el rerun (0.4 h en el commit, "para ahorrar cuota semanal de GPU").
3. El runner calcula el fingerprint "E1" (media sobre los espectros positivos) y genera con FRIGID-base (SAFE-GPT de datamol + `DLM.ckpt`) con filtro de fórmula; escribe una línea JSON por molécula.
4. Fusión al final: el primer candidato de FRIGID va al **rank 2** si su similitud al fingerprint predicho es ≥ 0.7 y tiene ≤ 30 átomos pesados. Se inserta (y cae el último) o se sube; el rank 1 nunca cambia.
- **Medido:** nada. El título dice "0.510 (attempt)". La base es la 0.488 (N-1c sobre la 0.487); en el Code tab, `voidhydra/casmi26-v31-exp338` está en el puesto 174. Ningún notebook muestra una ganancia de FRIGID en el LB.
- **Datos:** `heliosli/casmi26-frigid-e1` (modelo E1 y runner de otro participante, sin receta verificable) más los checkpoints FRIGID (CC BY-NC, aprobados por el host). E1 **no es usable** por nosotros; FRIGID con nuestro propio fingerprint sí lo sería, a costa de días de trabajo.
- **¿Lo tenemos?** Tenemos un decodificador de novo propio (Fase 3c, GD-nopop, 29.6 s/molécula). No tenemos FRIGID. No prioritario.

---

## 11. orel1986: "MRR25: recall ceiling, rank cliff, slots"

Es aritmética sin datos de la competencia:
- `MRR = r·q` (recall@25 × media de 1/rank dada la presencia), con `r/25 ≤ MRR ≤ r`;
- un 1→2 pierde 0.5 y toda la franja 5–25 vale 0.16;
- duplicar candidatos por InChIKey14 (5 copias) pierde ~30–40 % del MRR esperado en su modelo;
- un hueco vacío es una pérdida gratis.

Incluye un linter de submission (filas, ≤ 25, sin vacíos, identidades distintas). **No trae números sobre dónde está la masa del LB.** Los nuestros son mejores: `reports/lessons/slate_slots_2026-11-29.md` da el aporte r1 / r2–5 / r6–25 por clase. Su linter usa `MolToInchiKey` sin canonizar tautómeros, así que no coincide con la métrica.

---

## 12. pablodiegoo: asimetría del rank 1 y auditoría de tautómeros

Solo código, sin salidas. Mide sobre 120 consultas etiquetadas (`labelled_candidate_scores.parquet` de sanpier, de otro participante):
- (a) barrido `−ln(rank) + α·z(señal)` con y sin rank 1 bloqueado, contando degradaciones y promociones del rank 1;
- (b) **sensibilidad a empates**: MRR optimista frente a pesimista por canal, y cuántas consultas tienen la verdad empatada;
- (c) **multiplicidad**: cuántas `inchikey14` de train tienen varios SMILES por librería;
- (d) **discrepancia `ik14` crudo (InChIKey estándar) frente a `scorer_key` (TautomerEnumerator)** en 153,964 productos naturales (`candidate_joins.parquet`);
- (e) saturación de pools (fórmulas con > 25 isómeros).

No hay cifras en el código. **Clases de bug que hay que comprobar en nuestro código:**

1. **Join por InChIKey estándar en lugar de por identidad de la métrica.** El pool guarda `ik14 = std_ik14` (`casmi/candidates.py`), y `casmi/ranker.py:113` une los hits de librería al pool por `std_ik14(smi)`. Si el SMILES del hit es un tautómero de la fila del pool, el join falla y el candidato pierde `lib_cos`. Lo mismo vale para `in_coconut`, `pop` y `in_train` si se construyeron por `std_ik14`. **Test:** en el pool, agrupar por `identity()` las filas con más de un `std_ik14`. Medir cuántas hay y si sus banderas (`in_coconut`, `pop`, `n_sid`, `in_train`, `lib_cos`) difieren dentro del grupo. `assemble` se queda con la primera por identidad, que puede ser la "pobre".
2. **Exclusiones del arnés por `std_ik14`.** En c3, `exclude_ik14 = {std_ik14(truth)}` saca la verdad del pool, pero no a sus tautómeros con otro `std_ik14`. El rank final se limpia por `exclude_ident`, pero esas filas siguen dando features de contexto (z por ventana, vecinos). **Test:** para cada verdad de c3/c2′, que no quede ninguna fila del pool ni de la librería con `identity == truth` antes del ranker, no solo después de `assemble`.
3. **Versión de RDKit en el kernel.** `kaggle_setup()` solo instala `rdkit==2026.3.3` si `import rdkit` falla: si la imagen trae otra versión, `identity()` puede diferir de la métrica oficial (TautomerEnumerator cambia entre versiones). **Test:** imprimir y comprobar `rdkit.__version__ == '2026.03.3'` en el log del kernel. Más robusto: forzar la instalación del wheel, como hace hukumjailer con `--force-reinstall`.
4. **Empates.** Medir en el OOF de producción el MRR optimista frente al pesimista: cuántas veces la verdad empata en score con otro candidato y cómo rompe el empate `np.argsort` (estable sobre `rule_rank`).
5. **Listas cortas.** Contar en nuestras submissions las filas con < 25 identidades distintas y rellenarlas.
6. **Multiplicidad en fusiones** (sección 9 de la cadena v30): ninguna etapa debe sumar scores de varias formas SMILES de la misma identidad. Lo nuestro deduplica tomando la primera, pero conviene revisar `select` e `iceberg_stage`.

---

## 13. hukumjailer "Step B v2 MultiFP timsTOF dual encoder"

Notebook de entrenamiento, sin inferencia ni LB:
- **Arquitectura:** transformer de espectro de 6 capas, 384 dimensiones, con picos de 6 canales (incluida la pérdida neutra `(pmz − mz)/1000`) y 12 frecuencias senoidales. La torre de molécula es un MLP sobre 4,263 bits (Morgan r2 2048 + Morgan r3 1024 + RDKit topológico 1024 + MACCS 167).
- **Entrenamiento:** InfoNCE con muestreo de lotes "molécula única" (sin falsos negativos), 8 negativos duros por consulta (isómeros de la misma fórmula o de masa cercana) para 64 consultas por lote, peso ×2.5 a productos naturales y ×0.35 a enveda-180, SWA en las últimas 10 épocas, 50 × 600 pasos en 2 T4. El score de inferencia es `coseno/T + 0.6·(F·p)/bits`.
- **Resultado:** su "v1" daba val_mrr25 = 0.4144 en su propia validación. No hay LB.

¿Lo tenemos? Encoder propio con InfoNCE y cabeza FP (`casmi/encoder.py`), sin negativos duros de la misma fórmula ni repesado NP/enveda. Lo aplicable es solo esa idea, y la historia del linaje (7 de 7 FPNet re-entrenados perdieron en el LB) y la nuestra (encoders nuevos cerrados) dicen que no rinde salvo que mejore los pares verdad-isómero.

---

## 14. alexchilton: 205 envíos, 77 brazos de un solo parámetro

5 ganaron más de +0.002, 26 empataron, 9 subieron algo y 42 bajaron. Su mejor score subió copiando notebooks nuevos (39 de 52 escalones), no ajustando.

**Brazos > +0.002:**

| ref | base | cambio | Δ |
|---|---:|---|---:|
| 58141942 | 0.478 | overlay ExtLib τ 0.85 → 0.80 | **+0.006** |
| 58757554 | 0.501 | APRIOR `_AP_KEEP1` True → False (puede mover el rank 1; rama que protege líderes con librería) | +0.004 |
| 58380172 | 0.488 | N-1c λ 0.25 → 0.35 | +0.004 |
| 57682684 | 0.468 | consenso leader-safe `w_top 0.25`, `w_mid 0.75` | +0.004 |
| 57256635 | 0.446 | GBM de engine-2 `max_depth` 6 → 7 | +0.004 |

El mismo `_AP_KEEP1 False` dio +0.001 sobre la 0.498, 0.000 sobre pablodiegoo v30 y 0.505 = 0.505 en goodpjw2008 (58792496): **no es robusto**. `max_depth 7` perdió −0.006 sobre otras tres bases.

**Peores pérdidas:**

| ref | cambio | Δ |
|---|---|---:|
| 57621954 | peso neural 0.75, offset 3 (mover el rank 1 con el scorer) | **−0.047** |
| 57096476 | unir PubChem con `POP_LAM` 0.25 → 0 | −0.035 |
| 57438483 / 57479970 | FPNet / fe_D re-entrenados por ellos | −0.024 |
| 57621953 / 57622027 | peso neural 0.50 o offset 10 | −0.022 / −0.020 |
| 58078338 / 58078343 | `V8` RR / BOTH (reranker de isómeros aprendido) | −0.021 / −0.020 |
| 57717072 | `w_top` 0.25 → 0.35 | −0.020 |
| 57362608 | `gen_n_analog` 6 → 12 | −0.009 |
| 58967445 | APRIOR término de aducto ausente ×0.5 | −0.004 |
| 58540277 | red N-1c puede mover el rank 1 | −0.004 |

**Ideas descartadas por alexchilton, medidas en el LB:** inyección de transformaciones desde vecinos de red (C1: 1 de 250 moléculas del holdout gana); retador de entropía espectral en el rank 1 (= base); peso de borde por confianza del vecino + regla de masa (−0.001); retrieval de espectros de train tras el overlay (= base); corrección de label-shift de APRIOR (= base). Su panel de holdout prefería τ 0.85 por +0.018 y el LB prefirió 0.80 por +0.006: **un panel de espectros de librería no mide bien las capas de librería**.

---

## 15. Qué reimplementar primero

Ganancia esperada = el delta **medido por ellos** (sobre bases 0.49–0.51), no los títulos. Para nosotros puede ser mayor o menor: nuestra lista es distinta y la clase 3 nos pesa más (no tenemos su Engine 1 ni P5).

| # | idea | Δ medido por ellos | ¿lo tenemos? | coste | riesgo | cómo validar |
|---|---|---|---|---|---|---|
| 1 | **Fusión del tier virtual** sobre nuestro `virtual_tier_v1`: ventana −3/+4.6 ppm, scorer = encoder `f·p` z-normalizado en la ventana (las respuestas del ranker puntuadas igual), `c1 1.5`, `c 1.0`, **`kmax 1`**, `fill [3, 8]` por debajo de nuestros ranks 1–2, estrato `notrestpos` (lib_cos ≥ 0.825 o algún espectro negativo) | +0.001 a +0.008 en 5 bases (+0.004 sobre 0.505); kmax 1: +0.001 más | construcción sí (32 M, recall c3 en el tier 53 %); fusión, scorer y estrato no | 2 días (puntuar ~1.4–2.8k filas por molécula con el encoder; en Kaggle, ventana mmap + CPU) | bajo con el rank 1 casi fijo; el bloque `fill` empuja nuestros ranks 3–10 (aporte r6–25 ≤ 0.013; r2–5 ≈ 0.07–0.09 en c2, así que el `fill` desde el 3 sí cuesta algo) | arnés: c3 (v2h y v3.1), c1 y c2pop no deben bajar; probar `fill` en el 3 frente al 6 y el estrato. Después, 1 submission sobre el 0.353 |
| 2 | **Prior de ruta propio** para el tier: log-odds por edición (fracción de productos de la edición e que son estructuras conocidas) + `ln(n_padres)`; opcional, un LightGBM leave-one-out que imite `vtlp` | sin delta aislado (en su configuración solo va el prior aprendido, peso 0.25) | no | 0.5–1 día | bajo | arnés c3 (recall@25 y MRR del tier solo) |
| 3 | **Transformaciones que faltan** (acilos fenólicos, malonilo, glucuronilo, sulfato, prenilo, metoxi) con los SMARTS de §3 | entra en el +0.004 del tier | parcial (14 de ~46) | 0.5 día + reconstruir el tier (jobs) | bajo; el tamaño del tier crece | recall del tier en c3 |
| 4 | **Sincronía de modos**: rank 2–25 fuera de 3 ppm de la masa neutra de consenso (+/−, corrección −1.5 ppm) al final | ≤ +0.001 (junto con 2 capas más) | parcial (masa mediana + `mass_err_ppm` en el LTR) | 0.25 día | bajo | OOF del arnés en minutos (preguntas con ambos modos) |
| 5 | **CONGENER** (paso de un vecino espectral aplicado a su respuesta; ranks 2–3, rank 1 fijo) | ninguno medido; la versión "0522" puntúa ≈ 0.50 | no | 1 día | medio: el arnés no tiene series, así que no se puede validar offline | solo LB: diagnóstico con una sola diferencia; antes, contar cuántas moléculas del test visible se activan |
| 6 | **Compuerta de aductos para el rank 1 del tier** (mathleteutd: `c1` 1.25 / 2.0 según `Δll` de APRIOR) | 0 (la regla de aductos sola: 0.509 = base) | APRIOR propio sí | 0.25 día una vez hecho #1 | bajo | arnés (cambios de rank 1 del tier en c1 y c2pop) |
| 7 | Filtro de masa exacta de 15 ppm en nuestro overlay | sin aislar | revisar `overlay_stage` | 0.1 día | nulo | test unitario |
| 8 | NPF (familia NP) | ninguno | no | 1 día | fuga con np2; la diversidad de familia ya perdió en el arnés | arnés sin np2; o no hacerlo |
| 9 | FORMULA (fórmula FIDDLE, rank 2) | 0.00000 en su panel | no | 0.5 día | nulo y sin ganancia (techo +0.01) | no prioritario |
| 10 | FRIGID con fingerprint propio | ninguno en ningún notebook | no | 3+ días, GPU | alto | no |
| — | ENUM (exp338), Stage 12 sovereign, "CE fix", 3.er scorer | ninguno (≈ 0.50 en el Code tab) | — | — | — | no hacer; ENUM lo cubre #1 |

**Sondas del tablero más informativas para nosotros**:
- El "grupo débil" (sin match > 0.825, sin cambio del overlay, solo positivos) aporta 0.127 de su 0.500 y, con las listas invertidas, 0.006. Es decir, ahí todo está en el rank 1. Encaja con nuestro arnés (el r1 lleva 0.43 de 0.54 en c2′).
- El tier solo vale 0.000 en el grupo débil y 0.024 fuera.
- Reordenar con análogos DreaMS o por taxonomía LOTUS da 0.000 o pierde (0.500 → 0.472).
- τ del overlay 0.80 frente a 0.85: el LB y el panel de librería discrepan en signo.

Consecuencia para nosotros: el tier debe ir **donde hay evidencia de librería o espectro negativo**, no en las moléculas sin evidencia. Nuestra partición del 0.321 (sin hit de librería y top-1 COCONUT = 0.172) sugiere que nuestro "grupo débil" pesa más que el suyo; conviene una submission `answer_if` con su definición exacta de estrato (`lib_cos ≥ 0.825 | algún negativo`) para saber cuánto score vive en el estrato donde corre el tier.
