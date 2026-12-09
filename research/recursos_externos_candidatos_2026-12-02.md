# Recursos externos candidatos para una señal nueva de isómeros (2026-12-02)

Solo investigación documental. No se descargó ningún peso, dato ni código, no se lanzó ningún job y no se instaló nada. **Nada de esto está aprobado.** Traer cualquiera de estos recursos lo decide el usuario y, si lo aprueba, se registra en `data/external/SOURCES.md`.

Leyenda de procedencia de cada afirmación:
- **[L]**: leído hoy en una página web (URL en la última sección).
- **[R]**: leído hoy en el repo (`research/forum_digest.md`, `research/forum/all_threads.md`, `research/github_sota.md`, `docs/CONTEXTO_YUCA.md`, `reports/lessons/`).
- **[M]**: de memoria, sin comprobar hoy.

Contexto de partida [R]: la vía propia está en 0.375. En los pares verdad contra líder (c2p + c2, s0–2) el encoder y el juez propios aciertan ~51 % (J512 0.508, JHN 0.513) e ICEBERG MSG 68 % (0.683) donde cubre. En el test visible ICEBERG cubre 371 de 400 moléculas (92.75 %); el hueco son 27 moléculas solo en modo negativo (6.75 %, `negative_mode_judge_sizing_2026-12-01.md`). Aviso de sesgo: el líder lo elige un ranker que ya usa las features del encoder, así que cualquier señal que esté dentro del ranker tiende a ~50 % en estos pares. Una señal externa no tiene ese sesgo, y por eso el corte de ≥ 60 % es justo para ella.

## 1. Qué exige el host a un modelo o dataset externo (5 líneas) [R]

1. **NIST prohibido**, también sus derivados y los pesos entrenados con él (750330, 744470). También METLIN y las librerías de fabricantes (742193). La única excepción es GNPS-NIST14-MATCHES (745832, 749217).
2. **Público y con licencia válida**; CC BY-NC permitido desde el 2026-10-17 (750330). La lista de aprobados no es exhaustiva (748552). «Models trained only on public libraries … allowed»; SIRIUS/CSI:FingerID **no** (751373).
3. **Reproducibilidad**: pesos de terceros solo con su código de entrenamiento público y datos permitidos (745072, 748882). Si el autor publicó el código, sus pesos valen sin reentrenar (748882). Los intermedios necesitan su código generador (753662, 756893).
4. **Aprobados por nombre**: MassSpecGym y los modelos entrenados con él (742991); ICEBERG/GLACIER MSG; DreaMS; MIST de Zenodo 23303289, incluida la variante `aug` («yes allowed», 751373 del 10-26; 757307); FRIGID (CC BY-NC); DiffMS/DualLGD; CFM-ID 4 tal cual se distribuye, aunque se entrenó con METLIN (743774: «CFM ID 4 is fine»).
5. **Sanción y práctica**: se puede retirar del LB una submission no reproducible (748882). En la vía propia, además, todo se registra en `SOURCES.md` y lo aprueba el usuario (CLAUDE.md). NIST queda prohibido también en la vía rápida.

**Ya cerrado en el repo, no se vuelve a proponer** [R]:
- DreaMS como features de análogos y afinado: nulo.
- GLACIER: solo [M+H]+; aporta únicamente moviendo ~10 % de los líderes, el régimen que el LB castigó.
- ICEBERG afinado con timsTOF: peor.
- Atlas ICEBERG de PubChem: la verdad se retiene en el 73 % de los casos.
- MassBank/MoNA/GNPS/MULTIPLEX como librería: ~1 % de identidades nuevas; overlay neutro.
- Juez de modo negativo: dimensionado en +0.0004 a +0.0025 en el LB, no vale la pena.
- J512 afinado con negativos duros: falla los cortes A y B.

## 2. Tabla de candidatos, ordenada

Orden: (probabilidad de señal independiente de ICEBERG y del encoder) × (legalidad clara) / (coste de integración).

| # | recurso | qué aporta | datos de entrenamiento / ¿NIST? | licencia código / pesos | tamaño | coste de inferencia (~3,600 mol × 10–50 cand.) | resultado publicado vs ICEBERG | veredicto |
|---|---|---|---|---|---|---|---|---|
| 1 | **MIST 4M-aug** (`mist_msg_aug.ckpt`, Zenodo 23303289, repo coleygroup/MIST) | Espectro + fórmula del precursor → huella Morgan 4096 bits r2 (probabilidades), con un transformer de subfórmulas | MSG real + espectros sintéticos de GLACIER-MSG «data-safe» sobre ~3.9 M moléculas [L]. **Sin NIST** (MSG solo usó NIST23 para filtrar; el host acepta MSG) [R] | MIT / MIT (record Zenodo) [L]; aprobado por el host [R] | 289 MB cada ckpt; el record entero ocupa 16 GB, pero solo hace falta el ckpt y quizá `msg_compact` (15.7 MB) [L] | **Una pasada por (espectro, fórmula)**, no por candidato: en los pares de isómeros basta 1 por consulta. Segundos en GPU, minutos en CPU [M] | MSG, pista con fórmula (isómeros), tabla corregida de «MSG in the Wild»: **hit@1 40.3 vs ICEBERG 36.2**; hit@5 58.9 vs 60.7; hit@20 73.0 vs 78.8 [L] | **Probar primero** |
| 2 | **FIORA OS v1.0.0** (BAMeScience/fiora, pesos dentro del paquete) | Modelo directo (estructura → MS/MS) GNN por enlace; modo positivo **y negativo** | **MSnLib v7**, solo HCD; precursores [M+H]+, [M-H]-, [M]+, [M]- (leído en `fiora_OS_v1.0.0_params.json`) [L]. MSnLib es una librería abierta medida por sus autores, sin NIST [M]. El paper evalúa con NIST17 y MS-Dial como test, no para entrenar [L] | MIT / en el repo MIT [L]; el host permite «FIORA-OS» como modelo entrenado solo con librerías públicas (751373) [R] | `fiora_OS_v1.0.0.pt` + state; tamaño no visible [L]; arquitectura RGCN de 10 capas y 300 dim. (pequeña) [L] | Una pasada por candidato y aducto. El README dice «few seconds» por predicción típica en CLI [L]. Unos 90–180 k pares en total: sin medir; probablemente horas en 4 CPU y minutos en GPU [M] | El paper dice que supera a ICEBERG y CFM-ID en calidad de predicción (resumen de búsqueda; no pude leer el paper completo) [L parcial]. Sin número en MSG retrieval. idealfeng lo cargó sin ganancia en el LB [R] | **Probar segundo** |
| 3 | **MARASON** (ms-pred, ICML 2025) | ICEBERG con recuperación: condiciona la predicción con espectros de referencia de estructuras parecidas. Podría usar train.parquet timsTOF como referencias **sin afinar** | El pipeline del README entrena con NIST'20 **y** MSG; habría que entrenarlo **solo con MSG** [L]. Con NIST sería prohibido | MIT (código) / **no hay checkpoint publicado** [L] | — | Como ICEBERG más la búsqueda de vecinos | NIST20: top-1 19 % → 27–28 % frente al ICEBERG sin RAG [L, resumen de búsqueda] | Solo si hay días de GPU; hoy está bloqueado |
| 4 | CFM-ID 4 (Docker `wishartlab/cfmid`) | Modelo directo; modelos [M+H]+ y [M-H]- | METLIN (el host lo permite igual, 743774) [R]; ~12 k espectros [M+H]+ y ~6 k de otros aductos, CE 10/20/40 [L] | LGPL [R] / distribuidos con la herramienta | Imagen Docker | **Lento** (C++; del orden de segundos por molécula [M]); en Kaggle sin Docker habría que compilarlo | Peor que ICEBERG y FIORA según JESTR y FIORA [L, resúmenes] | Descartar salvo para modo negativo; probabilidad baja |
| 5 | FRIGID (Zenodo 19685145) | De novo (recupera candidatos de c3), no isómeros | MIST-MSG + refinado ICEBERG-MSG [R] | Apache-2.0 / CC BY-NC, aprobado [R] | grande [M] | ~8 h en una T4 según el foro [R] | De novo MSG: top-1/top-10 9.05 %/12.23 % en IK14 [L] | Otro objetivo (recall de c3, techo +0.025 en el arnés); fuera de esta lista corta |

## 3. Los tres primeros con su experimento

En los tres, el experimento reutiliza el corte A de `reports/lessons/judge_hard_negatives_2026-12-01.md`. Ese corte toma los pares verdad-líder de `scripts/judge_pairs.py rows` sobre `runs/2251291/oof_D.parquet` (c2p + c2, s0–2) y los mide con `judge_pairs.py measure --cols <señal>`. Se compara con J512 0.508 e ICEBERG 0.683 sobre los mismos pares. Todo corre en CPU (partición `cpu`), sin GPU, por los nodos drenados.

### 3.1 MIST 4M-aug

- **Por qué puede aportar:**
  - Es el único modelo público y aprobado que en la pista de isómeros de MSG supera a ICEBERG en hit@1 (40.3 frente a 36.2) [L].
  - Es otra modalidad (espectro → huella con anotación de subfórmulas), no un modelo directo.
  - En inferencia es casi gratis (una pasada por consulta).
  - Frente a nuestro encoder: no lo ve el ranker, así que no arrastra el sesgo del líder; además está entrenado con ~78 M de espectros sintéticos.
- **Riesgos:**
  - (a) Está destilado en parte de GLACIER-MSG, así que su error puede correlacionar con GLACIER/ICEBERG.
  - (b) Está fuera de dominio: timsTOF, productos naturales.
  - (c) Probablemente solo sirve para aductos positivos [M+H]+/[M+Na]+ [M]; no lo confirma la documentación [L].
  - (d) El repo no documenta cómo convertir una consulta nueva en features: hace falta la fórmula del precursor y la asignación de subfórmulas (60 picos → los 10 más intensos asignados) [L]. Hay que escribir ese featurizador propio, con test.
  - (e) idealfeng vio una versión anterior «input-insensitive» por un bug de integración [R]. Hay que comprobarlo con una prueba de sensibilidad (espectro barajado → la huella cambia).
- **Experimento más barato:**
  1. Bajar solo `mist_msg_aug.ckpt` y `mist_msg_noaug.ckpt` (~580 MB) y el código MIT en un commit fijo.
  2. Montar un venv CPU (torch ≥ 2.7 CPU, Python ≥ 3.10) por job.
  3. Usar el featurizador con la fórmula de la verdad (es la misma que la del líder en los pares de isómeros).
  4. Calcular la puntuación como Tanimoto continuo o coseno entre las probabilidades y la huella Morgan 4096 r2 sin quiralidad de cada SMILES.
  5. Llevarla a `judge_pairs.py measure --cols MISTA MISTN`.
- **Cortes** (fijados antes de mirar):
  - (A1) ≥ 0.60 en todos los pares cubiertos;
  - (A2) en los pares donde ICEBERG falla, ≥ 0.55 (complementariedad);
  - (A3) un voto simple ICEBERG + MIST (suma de z) > 0.683 en los pares con ICEBERG.
  - Si pasa, se aplica el corte B habitual: feature de la etapa de cabeza, s0–2 ≥ +0.002 y confirmación en s3–4.
- **Coste:** ~1 día de código (featurizador + tests). Un job CPU de < 1 h para unos miles de pares. Una descarga de ~0.6 GB que necesita aprobación.

### 3.2 FIORA OS v1.0.0

- **Por qué puede aportar:**
  - Es un modelo directo con otra arquitectura (GNN por enlace) y **otros datos** (MSnLib, no MSG), así que su error debería estar menos correlacionado con ICEBERG que el de GLACIER.
  - Cubre el modo negativo, el único hueco de ICEBERG en el test.
  - Depende de torch 2.6 + torch_geometric 2.6.1, sin DGL ni torch-scatter [L]: corre en la CPU de yuca y probablemente en la imagen py3.13 de Kaggle sin el venv aparte.
- **Riesgos:**
  - Está entrenado solo con HCD Orbitrap, con otra escala de CE que el timsTOF.
  - El modo negativo pesa poco en el test (6.75 % del visible; techo dimensionado de +0.0004 a +0.0025).
  - idealfeng no le sacó ganancia en el LB [R].
  - No pude verificar la tabla del paper: PMC pide verificación de navegador, Nature redirige a login y la copia en researchhub falló por certificado; ver §5.
- **Experimento más barato:**
  1. Clonar el repo en un commit fijo (los pesos van dentro) e instalar torch_geometric en `pydeps` por job.
  2. Predecir con FIORA los pares de 3.1 en los dos modos. Para la CE, usar la nominal de la consulta (si falta, la mediana del train timsTOF).
  3. Puntuar con el mismo coseno con tolerancia que usa la etapa ICEBERG.
  4. Medir con `judge_pairs.py measure --cols FIORA`.
- **Cortes:**
  - (A1) ≥ 0.60 en todos los pares;
  - (A2) ≥ 0.55 donde ICEBERG falla;
  - (A3) suma de z con ICEBERG > 0.683;
  - (A4) en pares solo negativos (sin ICEBERG) ≥ 0.60. Solo informativo: aunque lo pase, el techo de ese estrato es < +0.0025.
  - Medir también el tiempo por predicción en CPU. Para Kaggle (4 CPU / T4) el presupuesto es ~700 s para unas 18–50 k predicciones, como la etapa ICEBERG actual.
- **Coste:** medio día de integración y un job CPU de 1–4 h (estimación [M]; se mide en el propio job). Necesita aprobación para clonar el repo y los pesos.

### 3.3 MARASON (entrenado solo con MSG)

- **Por qué puede aportar:** es la única forma documentada de usar los espectros timsTOF de train como **contexto** sin afinar los pesos (afinar ICEBERG empeoró). En NIST20 sube el top-1 de 19 % a 27–28 % frente a ICEBERG [L].
- **Por qué va tercero:**
  - No hay checkpoint publicado [L]. Hay que entrenarlo con MSG (sin NIST) en GPU durante días.
  - Hoy los nodos MI210 `amdgpu-hpc-01/02` están drenados y el DGL de yuca es solo CPU [R].
  - Nuestras features de análogos espectrales (`lib_cos`, análogos DreaMS) ya explotan parte de la idea «espectro de una estructura parecida», y la versión DreaMS fue nula [R].
- **Experimento más barato** (sin recurso externo, antes de pedir nada):
  1. Tomar los pares de 3.1.
  2. Para cada SMILES (verdad y líder), buscar los k = 5 vecinos Tanimoto más parecidos con espectro timsTOF en train (excluyendo la propia identidad y las verdades del pliegue).
  3. Puntuar el coseno de la consulta con esos espectros de referencia.
  4. Pasarlo a `judge_pairs.py measure`.
  - Si ese proxy no llega a 0.55, MARASON tiene poco margen y no vale la pena pedir GPU.
  - Coste: medio día de código y un job CPU corto. Usa solo datos propios, así que no necesita aprobación.

## 4. Descartados y motivo

| recurso | motivo |
|---|---|
| ICEBERG 2.1 NIST'23 | Entrenado con NIST: **prohibido**. Solo se entrega con prueba de licencia NIST [L] |
| MassFormer | El paper entrena con **NIST 2020** (prohibido); el ckpt demo es de MoNA, pero el modelo es de espectro binned y más débil que ICEBERG [L/M] |
| FraGNNet | BSD-2, pero **no encontré pesos publicados** [L]. Del paper recuerdo que entrena con NIST20 y MSG [M]. Habría que reentrenarlo con MSG en GPU. Coseno MSG ~0.52 según un tercero [L] |
| SIRIUS / CSI:FingerID | **No permitido** por el host (751373) [R] |
| JESTR, MVP, FLARE | Contrastivos, el mismo paradigma que nuestro encoder y por debajo de ICEBERG en MSG (hit@1 11.8 / 14.0 / 22.7 frente a 36.2) [L]. Pesos no confirmados [L] |
| MIST sin aug (`mist_msg_noaug`) | hit@1 9.6 en MSG [L]; solo sirve como control del experimento 3.1 |
| MIST-CF | Predice la fórmula, no distingue isómeros |
| SpecBridge, GLMR, DreaMS + ChemBERTa | Resultados inflados por artefactos del conjunto de candidatos; corregidos dan ~6.7 % de hit@1 [L]. Pesos no confirmados |
| MS-GPT (2607.23607), MS-BART, MADGEN, DiffMS, DualLGD, test-time tuned LM | De novo, no ayudan en pares de isómeros. Pesos de MS-GPT no encontrados [L]. DiffMS/DualLGD están aprobados, pero rinden ~2–4 % en MSG [R] |
| MS2DeepScore 2, MS2Query | Similitud o análogos espectro-espectro; la línea de análogos DreaMS ya dio nulo [R] |
| CSU-MS2 | No encontré pesos, datos ni resultados en MSG en el tiempo disponible: sin evaluar |
| Reranker «support-gated» de MSG v1.5 (2611.28096) | No es un modelo descargable: es un pipeline DreaMS + huellas + features de factibilidad de masa (Recall@1 31 %); además dice que gran parte de la señal no depende del espectro [L] |

## 5. Lo que no pude verificar

- **Paper de FIORA:** no pude leer la tabla con números frente a ICEBERG y CFM-ID.
  - PMC devolvió una pantalla de verificación de navegador y Nature redirige a login.
  - La copia del preprint en `storage.prod.researchhub.com` **falló por certificado** («unable to verify the first certificate»). Me detuve ahí, sin desactivar TLS ni reintentar ese sitio.
  - Lo único verificado son los datos de entrenamiento de FIORA OS v1.0.0 (MSnLib v7, HCD, 4 tipos de precursor), leídos en su `params.json`.
- **Licencia de MSnLib** y si `pluskal_ms2` del train.parquet ya contiene MSnLib (si es así, FIORA OS se entrenó con espectros que el ranker ya ve como librería): [M], sin comprobar.
- **MIST:** si los ckpts aceptan [M-H]- (creo que no [M]); cómo se featurizan consultas nuevas (no hay comando documentado) [L]; licencia de los pesos fuera de la etiqueta MIT del record [L].
- **Checkpoints «data-safe» de MSG v1.5:** si los ICEBERG/GLACIER que menciona «MSG in the Wild» son distintos de nuestros `msg_all` de ms-pred. El README de MassSpecGym enlaza un Dropbox de ICEBERG del 10/27/2025 que puede ser otro distinto [L]. Si lo fuera, es un cambio barato de checkpoints que vale la pena revisar; sin confirmar.
- **FraGNNet** (datos y pesos), **CSU-MS2**, **FLARE** (pesos): sin confirmar.
- Todos los costes de inferencia en CPU/GPU son estimaciones [M], salvo el de ICEBERG, que está medido en el repo [R].
- No consulté el foro de Kaggle en vivo: la lectura de las reglas sale de la copia en `research/forum/` y de `research/forum_digest.md` [R].

## 6. Franqueza

- **Ningún recurso público y legal promete con claridad superar a ICEBERG en nuestro dominio.**
- MIST 4M-aug es el único con un número publicado mejor que ICEBERG en isómeros de MSG (+4 puntos de hit@1, pero peor en hit@5/20), y en parte es un destilado de GLACIER.
- FIORA OS es la señal con más independencia (otros datos y otra arquitectura, cubre negativos), sin número comparable verificado.
- Lo razonable es medir los dos con el corte A en CPU, que cuesta poco. Si ninguno pasa de 0.60, o de 0.55 donde ICEBERG falla, la conclusión es que no hay recurso externo disponible que rompa el techo de ~51 % / 68 %.

## URLs consultadas

- https://github.com/coleygroup/ms-pred (README: checkpoints de ICEBERG 2.1 MSG/NIST'23, GLACIER, MARASON sin ckpt)
- https://github.com/coleygroup/MIST · https://raw.githubusercontent.com/coleygroup/MIST/main/docs/data.md · https://github.com/coleygroup/MIST/tree/main/docs
- https://zenodo.org/records/23303289 (ckpts MIST/GLACIER, MIT)
- https://arxiv.org/html/2606.19624 (MassSpecGym in the Wild, tabla corregida de retrieval)
- https://arxiv.org/abs/2611.28096 (auditoría de dos etapas en MSG v1.5; el PDF no se pudo extraer)
- https://github.com/BAMeScience/fiora · https://raw.githubusercontent.com/BAMeScience/fiora/main/README.md · https://github.com/BAMeScience/fiora/tree/main/fiora/resources/models · https://raw.githubusercontent.com/BAMeScience/fiora/main/fiora/resources/models/fiora_OS_v1.0.0_params.json · https://raw.githubusercontent.com/BAMeScience/fiora/main/requirements.txt
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11889238/ (bloqueado por verificación de navegador) · https://www.nature.com/articles/s41467-025-57422-4 (redirige a login) · https://storage.prod.researchhub.com/uploads/papers/2025/11/21/2024.04.22.590551v1.full.pdf (**fallo de certificado**) · https://cran.r-universe.dev/fioRa/doc/readme (403)
- https://github.com/FraGNNet/fragnnet · https://arxiv.org/html/2404.02360v2 (resultado de búsqueda)
- https://github.com/pluskal-lab/MassSpecGym
- https://arxiv.org/abs/2502.17874 · https://proceedings.mlr.press/v267/wang25dg.html (MARASON, resultado de búsqueda)
- https://github.com/yunyicheng/massformer · https://zenodo.org/records/8399738 · https://arxiv.org/pdf/2111.04824 (MassFormer, resultado de búsqueda)
- https://hub.docker.com/r/wishartlab/cfmid · https://pubmed.ncbi.nlm.nih.gov/34403256/ · https://pmc.ncbi.nlm.nih.gov/articles/PMC9064193 (CFM-ID 4, resultado de búsqueda)
- https://github.com/HassounLab/JESTR1 · https://arxiv.org/html/2411.14464v3 (JESTR, resultado de búsqueda)
- https://arxiv.org/html/2607.23607 (MS-GPT, resultado de búsqueda)
- Repo: `research/forum_digest.md` §1, `research/forum/all_threads.md` (hilos 751373, 743774, 757307, 745134), `research/github_sota.md`, `docs/CONTEXTO_YUCA.md`, `data/external/SOURCES.md`, `reports/lessons/negative_mode_judge_sizing_2026-12-01.md`, `reports/lessons/judge_hard_negatives_2026-12-01.md`.
