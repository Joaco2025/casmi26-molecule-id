# Digest del foro — Enveda CASMI 2026 (174 hilos, leídos al 2026-11-19)

Fuente: `research/forum/all_threads.md`. Entre corchetes, el id del hilo. "Host" = David Healey / Marie Killian (Enveda) o staff de Kaggle.

---

## 1. Fallos del host (reglas efectivas)

### 1.1 Datos externos
- **NIST prohibido**, incluidos derivados y pesos: "any solution using or trained on NIST will be disqualified" [744470]; "NIST is not permitted… including derivatives such as model weights" [750330]. También METLIN y librerías de fabricantes (Thermo, Bruker, SciEx) [742193].
- **Excepción**: GNPS-NIST14-MATCHES está permitido "for library matching and training" porque lleva años en GNPS; pero "any newly created such datasets" se consideran derivados prohibidos [745832, 749217].
- **CC-BY-NC permitido desde 2026-10-17**: "solutions can use external data that is open sourced with noncommercial provisions" [750330]. NPAtlas y HMDB son aceptables [745072, 750252]. Una licencia NC "does not automatically make a solution ineligible for prizes or medals" [745615].
- **train.parquet se trata como open source**; "any model trained on it is fine, redistributed artifacts are fine" [745841, 742265, 743236].
- **Aprobados explícitamente**: MassSpecGym y modelos entrenados en él [742991]; GLACIER/ICEBERG (checkpoints MSG) [744338, 749217]; DreaMS, incluido `ssl_model.ckpt` [745604, 748799, 754610]; checkpoints oficiales de FRIGID (CC BY-NC) [746430, 748882]; MIST de Zenodo 23303289 (MSG) [751373, 757307]; CFM-ID 4 [743774]; TabPFN v2/2.5 [748882]; DiffMS/DualLGD (preentrenados con HMDB) [750252]; PubChem (estructuras, subconjuntos y conteos CID-PMID/SID/Patent como features) [741857, 748882, 749209, 750461]; PubChemLite [751373]; COCONUT [743234, 759916]; LOTUS y NPAtlas [748882]; ChEBI y LIPID MAPS [745841]; Enveda-180 de Zenodo [743569, 745148]; versiones más nuevas de GNPS/MassBank/MoNA, con registros CC BY-SA [745228]; modelos químicos de lenguaje o de grafos preentrenados solo con estructuras [751373].
- **ICEBERG PubChem atlas** (espectros predichos para 91M estructuras de PubChem por un ICEBERG entrenado con NIST'23): permitido como librería, como lista de membresía **y como datos de entrenamiento o teacher**, siempre que se incluya el código de descarga [745134].
- **No permitidos**: SIRIUS/CSI:FingerID [751373]; derivados de terceros (fine-tunes) sin receta publicada [749217].
- La lista de aprobados **no es exhaustiva**: vale cualquier dataset público que cumpla las reglas [748552].
- Se permiten datasets privados de Kaggle [749799, 749209] y cómputo privado externo para entrenar (Hugging Face) [741876].
- Se permite **procesamiento transductivo y no supervisado entre espectros del test** (clustering, propagación entre molecule_ids) [752297, 751373]. También se puede usar la fórmula del candidato como input de un modelo [745832].

### 1.2 Reproducibilidad: la regla que más pesa
- Pesos de terceros (incluidos los de otros competidores entrenados con train.parquet): "A team cannot use shared weights without the original training code. Alternatively, teams may retrain equivalent models themselves" [745072, 10-14]. Sobre fpnet-full1 y ranker-features: "Without the original training code, these components are not eligible. But if you retrain equivalent models with your own published code and permitted data, that would satisfy the rule" [745072, 10-27]. Lo mismo en [750612, 742265, 756893 (11-16)].
- **Intermedios** (tablas del ranker, filas simuladas, pools de candidatos): "Intermediates also need to be reproducible. All solutions need to be fully provenanced to their data" [753662, 11-04]; "Use others' intermediate data artifacts at your own risk" [753662, 11-11]; "Solutions that load intermediate data artifacts without being able to reproduce those artifacts are not reproducible" [756893, 11-11]. Para `fp_bits.npy` y listas de índices basta "a description of how the bit-index was chosen" [754610, 758233].
- No hace falta reproducción bit a bit: basta con código + datos permitidos + versión o fecha de descarga [751373]. Si el autor original publicó el código, se pueden usar sus pesos sin reentrenar ("Yes, that is sufficient") [748882, 10-27]. Siguen sin respuesta los casos de semillas no registradas o scripts editados después del run [748882 11-05, 760397, 756893 11-17].
- **Sanción**: "We reserve the right to remove submissions that are not reproducible from the leaderboard, regardless of ranking, which would affect the final leaderboard and medal eligibility"; el LB se re-rankearía [748882, 752541]. Las submissions anteriores no reproducibles no descalifican a las futuras si estas cumplen [745841, 748882 10-21]. La revisión puede cubrir "any and all submissions" [748882]. Si solo una de las dos finales es reproducible, el host respondió "I believe so" (se compite con esa) [748065]. Según la comunidad, en la práctica solo se revisa a los premiados o al oro [752541, 744470].

### 1.3 Métrica y test
- La métrica se actualizó a **RemoveStereochemistry** el 2026-10-07 (retroactivo) [746878]. El scorer en vivo es idéntico al publicado (v13) [742265, 748882]. Añadir guesses después del rank 1 nunca baja la fila; las entradas vacías (`A;;B`) se descartan [742274, 748882]. Las soluciones se evalúan sin estereoquímica [744556].
- **Clase 3 = ausente de PubChem Y de COCONUT** [742274, 748552].
- **Rerun del test (2026-10-07)**: se corrigió un error del tamaño de la masa de un electrón en el test oculto [746954]. Solo se aplicó al test oculto; para alinear Enveda-180 de train y de Zenodo hay que **restar 0.000548 Da a los m/z en modo positivo** [748882, origen en 743395]. Re-scoring completado el 10-14 [749430].
- No hay solapamiento de molecule_id entre train y test ni entre el test visible y el oculto [745715]. El test oculto no tiene CCS/1/K0 [743368, 743569]. La collision energy es nominal y una lista significa adquisiciones fusionadas [753419]. El test oculto tiene un tamaño similar al visible [756064].
- No se revelará la proporción de clases; las tres clases están tanto en el public como en el private [748882, 745758, 750684]. Sobre la clase 3, el host: "our hope is that there are enough novel structures to make it worth working on them" [745758].

---

## 2. Hallazgos técnicos con evidencia

### 2.1 El public LB es casi ruido
- Public ≈ 31% ≈ **125–132 moléculas**. Pasar una molécula de rank 2 a 1 ≈ +0.004; de fuera del top-25 a rank 1 ≈ +0.008 [748524, 748068, 753525]. El error estándar de la diferencia entre dos submissions es ≈ 0.016, así que diferencias menores de ~0.03 son invisibles [743254]. Muchos tratan ±0.02 como ruido [758541].
- Simulación [753511]: con 10% de moléculas cambiando, una mejora real de +0.005 aparece como pérdida el 31% de las veces; quedarse con el mejor de 7 probes infla el public en +0.019 y en el private aporta 0.
- La semilla del ranker por sí sola mueve ±0.006 [742088, 742055]. Las etapas GPU no son bit-reproducibles (0.437 vs 0.440 con el mismo código) [748029].

### 2.2 Proporción de clases (estimaciones de la comunidad, sin confirmar)
- Por probing del LB (prvsiyan): **16% / 45% / 39%**. Una submission solo de library search da 0.151 [741597].
- Ajuste con CV calibrada al LB: **28% / 20% / 52%** [748524]. Otro participante: "casi la mitad son arquitecturas nuevas" [748029].
- Se especula que la clase 3 se concentra en el **private** (el split 31/69 no es redondo; precedente: Bengali.AI) [755039]. Implicación: elegir rankers dando más peso a la clase 3 en la validación.

### 2.3 El cuello de botella son los isómeros de misma fórmula
- En el ~98% de los errores con la verdad en el pool, el candidato que gana tiene la misma fórmula [743254].
- Oráculo en clase 2 (n=249): eliminar los bloqueadores de misma fórmula sube el MRR de 0.73 a 0.987, es decir, **el 95% del gap**; el recall vale 0.013 [742055]. Ranking vs recall ≈ 17:1. La similitud de Tanimoto mediana entre la verdad y el ganador es 0.48: son andamios distintos, no vecinos.
- **Siete intentos dirigidos a separar isómeros dieron ~0 marginal** sobre el ranker (MetFrag-lite +0.0025, conectividad, profundidad de CE, neutral losses, ICEBERG como feature +0.0015, ring-cut). DreaMS gana solo en 20/42 de los pares bloqueados [742055].
- Fragmentación: la parsimonia ("cuántos pocos cortes necesita") ayuda; las reglas químicas escritas a mano no. Da +0.065 in-sample y **+0.023 en held-out**, y en el LB nada (0.341→0.336) [743254]. En otra pipeline, el feature de fragmentos relativo al mejor candidato fue el más importante del LambdaRank (0.502→0.627 en un split sin espectros públicos), pero en el LB solo dio +0.03–0.04 [748524, 749251].
- No vale la pena re-hipotetizar aductos: las etiquetas de Enveda están limpias (0/250 fallan) y los mal etiquetados de formiato son un artefacto de GNPS/MassBank [742087]. El M+1 isotópico da el número de carbonos ±25%, pero solo aporta +0.011 [743254].

### 2.4 Priors y pool de candidatos
- **Trampa del prior de popularidad**: +0.50 de MRR en CV contra +0.075 en el LB. Por popularidad, la respuesta es #1 en el 67% de enveda-np-examples pero en ~0% de las moléculas de enveda-180 sin espectros públicos (más parecidas a la clase 2) [748068, 748524]. Toda CV construida con moléculas de librería sobreestima los priors.
- **PubChem a ciegas perjudica**: clase 2 de 0.52 a 0.35 [741659]; 0.335→0.205 en el LB [743254]; insertar PubChem en ranks fijos dio +0.01–0.02 local pero bajó el LB de 0.295 a 0.288 [748524]. En cambio, hay quien lo encontró neutral o levemente positivo cuando el ranker sabe manejar isómeros [743254, 742088].
- COCONUT, ChEBI, LIPID MAPS, NPAtlas y LOTUS **no aportan cobertura más allá de PubChem∪COCONUT** (unión +0.1%) [743254, 748552, 742055]. Las flags de pertenencia a DBs curadas lucen bien en holdout y perjudican en el LB [743254].
- Un pool de 97M estructuras dio +0.113 local y **+0.003 en el LB** [752735].

### 2.5 Validación (consenso de los participantes más rigurosos)
- Holdout por **InChIKey14 (canónico tras tautómeros) en todas las librerías**; comprobar que la library search sobre el holdout dé 0 auto-matches. enveda-np-examples está contaminado: sus 250 estructuras tienen 55.6k espectros en otras librerías [741597, 742055].
- Igualar la distribución de espectros por molécula del test (~3.03), promediando ≥5 sorteos (un solo sorteo varía ±0.011) [742055, 748524].
- Simular la clase 1 **entre instrumentos**: no hay espectros timsTOF de productos naturales en librerías públicas, y la similitud real ronda 0.90 frente a 0.99 [756504].
- Simular la clase 3 quitando además los vecinos con Tanimoto ≥ 0.7 (en COCONUT el vecino más cercano tiene Tanimoto mediano 0.81, así que quitar solo la molécula es demasiado fácil) [748524, 756504]. Los modelos entrenados con MSG se evalúan solo sobre estructuras fuera de MSG (ICEBERG: +0.02 aparente, ~0 real) [748524].
- Bootstrap pareado y varias semillas [748524]. Usar un split S2 de enveda-180 sin espectros públicos como proxy de la clase 2 [748524, 749251].
- Aun así, la CV local predice mal el LB: de tres cambios, uno rindió de más, otro 30× de menos y otro cambió de signo [752735]. Las proxies de clase 3 se mueven y el LB no [751300].

### 2.6 Clase 3 / generación de novo
- **Nadie reporta ganancias claras en el LB.** [751300]: locales sí, LB plano; un usuario dice tener "+.003-.004" sostenido.
- Biotransformación con 65 reglas sobre los 15 análogos espectrales [753400]: genera la verdad en 46% / 32% / 16.5% (según el Tanimoto máximo del análogo), pero el MRR de clase 3 es 0.08 / 0.056 / 0.03; ganancia esperada +0.004–0.010.
- Generación MC de grafos guiada por fingerprint: +0.006–0.011 local, 0 en el LB. Los isómeros generados no son menos estables (GFN2-xTB); la hipótesis es la alcanzabilidad biosintética. El autor obtiene mejores resultados con propuestas tipo "X + modificación → Y" validadas con el espectro de X [755089].
- El generador del Engine-1 público **puede producir la verdad en 100/130** moléculas ausentes si recibe buenos padres, pero usa solo 6 [750241]. Ensanchar la generación sin gate costó −0.010 en el LB; "genfix" (insertar sin re-puntuar los originales) evita desplazar rank-1 [752356].
- Asimetría de MRR: un falso positivo que empuja un rank-1 correcto cuesta 0.5, y recuperar una clase 3 en rank 5 vale 0.2. Se necesita gating y calibración [741659].
- Idea "forward model": entrenar SMILES→MS/MS para puntuar candidatos o generar datos [744343]. El atlas de ICEBERG está permitido como teacher [745134].

### 2.7 Historia del linaje público
- Los saltos grandes y repetibles (+0.008 cada uno) vinieron de dar evidencia de **ICEBERG/GLACIER a más moléculas** (proxies N1A, N1 challenger). Los umbrales de promoción de PubChem dieron +0.006 una vez; ~20 retoques más fueron planos [752356].
- Los componentes añadidos después de 0.43 **nunca se validaron con CV**: ICEBERG se adoptó por "+0.013" y después se quitó; el umbral rel>250 viene de un "LB 0.403 rule" [748068].
- Insertar el top-1 del Engine 2 en rank 2 da +0.002 en dos bases [749412]. Fijar la imagen Docker evita perder hasta 0.014 [749908].
- Quien lleva un pipeline desde cero ve que **Engine 2 es lo que más separa** su baseline de los forks, y sospecha overfit al public [758596]. Library search puro con CPU: 0.091 en el LB contra 0.78 en una CV ingenua [758596].
- Rerankear con LLMs fracasa, sobre todo con glicósidos [759873, 745468]. Un intento de fine-tune de Qwen 4B fue pobre [760387].

### 2.8 Trampas operativas
- Los forks con `IS_RERUN`/detección de scoring pueden ejecutar en silencio un camino no-op [760172]. Un `assert` sobre 400 moléculas hace que Kaggle puntúe el `submission.csv` anterior [749412]. Los artefactos filtrados por masas del test visible no sirven en el rerun [744172].
- SMILES de relleno inválidos dieron 0.000 [742088], aunque el host dice que el scorer no cambió. Candidatos con Si podrían causar "Scoring Error" (sin resolver) [760327]. Para el OOM, probar moléculas de 1159 Da y con 16 espectros [756912].

---

## 3. Pistas sobre los equipos top (0.52–0.55) frente al monocultivo público (~0.495)

No hay write-ups de los top. Lo que se infiere:
- A principios de octubre un líder estaba en ~0.484 con "very few submissions", cuando los notebooks públicos iban por ~0.44 [745072, 746302]. Su estimación: techo analítico ~0.76 y realista ~0.55 [746302]. Nada indica que usen el linaje público.
- Los GMs/top "build from the ground up with their own validation" y superarán a los forks [755373, 755319]. La comunidad espera un shake-up porque cientos de equipos con la misma submission "will move together" [755319, 753511].
- Los únicos levers con efecto repetido en el LB eran **señal nueva**: cobertura de forward models, candidatos nuevos de un motor independiente fusionados por RRF con el top-1 protegido (+0.001) [749251], y propagación transductiva entre espectros del test (permitida [752297]). Varios coinciden en que el margen restante está en la clase 3 o en candidatos fuera del pool [748029, 742088].
- Si el private tiene más clase 3 [755039], los top probablemente tienen generación o edición de análogos con gating, que los notebooks públicos no tienen.

---

## 4. Leaks y peculiaridades de los datos
- **El test visible son filas de enveda-180 copiadas byte a byte de train** (1213/1213) [741756, 742278, 741404]. Es intencional: es un placeholder sin valor para el score [741404 (host)]. Su rango de masas (246–439) y sus aductos (7 de 10) difieren del oculto [741423].
- "Leak" de molecule_id (un notebook hardcodeaba los 400 pares id→SMILES, 0.402→0.417) [745715]: el host dice que no hay solapamiento de ids. La subida era ruido.
- Enveda-180 de Zenodo: **816 InChIKey14** con aductos estándar no están en train (y ~2.900 más solo con aductos de fuente). El host dice "likely filtered out" y que su uso está permitido [745148]. Dos intentos de usarlos (overlay de 3.719 estructuras) no movieron el LB (según notebooks, no el foro).
- **Offset de un electrón** en modo positivo en Enveda-180 (+0.55 mDa) [743395]. Corregido solo en el test oculto [748882]: restar 0.000548 Da en train.
- La columna `inchikey14` de train **no está canonicalizada por tautómeros**: el 4.4% cambia de clave y ~1 de cada 22 estructuras tiene un gemelo para el scorer [742042]. Además, ~8% de las verdades tienen una copia tautomérica bajo otra clave de PubChem [743254]: hay que deduplicar con la clave del metric.
- Hay 22 pares de espectros idénticos con etiquetas distintas (msdial vs riken, p. ej. bergapten/xantotoxina) [744446]. Se re-subió el train con aductos de pérdida de agua (09-15) [741471]. En el test, el 93% de los picos está por debajo del 1% (mediana de 230 picos → 18) y el precursor aparece solo en el 56% [741423]. El 99% de los precursores timsTOF está a menos de 5 ppm [743254], y la masa neutra multi-aducto concuerda a 1.3 ppm [741423].
- En train, timsTOF ≈ enveda-180 (química drug-like) más 1.184 espectros de np-examples. "Fine-tune en timsTOF" equivale a "fine-tune en química drug-like", y bajó el LB de 0.337 a 0.328 [742055].

---

## 5. Riesgo de inelegibilidad de los assets públicos reutilizados
Regla: pesos e intermedios deben tener código generador y datos permitidos; si no, la submission puede ser **eliminada del LB** (no solo perder el premio) [748882, 756893, 753662].

| Asset | Estado según el foro |
|---|---|
| `prvsiyan/casmi26-fp-models-v2` | Scripts publicados el 31-oct (github cubres/enveda-casmi-2026 y `prvsiyan/casmi26-generation-code`, Apache-2.0), pero no bit-exactos y con inputs que ya no existen. Pregunta abierta [750330 11-19, 753662]. Por [748882 10-27] probablemente OK. |
| `prvsiyan/casmi26-ranker-features` | Hay builder público, pero no el código de los FP-logits de entrada [750330]. El host, sobre tablas sin generador: "not reproducible" [756893, 754292]. **Alto riesgo.** |
| `megayak/casmi26-simulated-ranker-rows` | Sin generador público, solo README de diseño [756893, 753900]. **Alto riesgo.** |
| `ahmedberatozer/*` (v4b, v3, fpnet-full1, v2-pool, pubchem-tier) | `ahmedberatozer/casmi26-training-code` (MIT, 10-19) con huecos declarados: semillas no registradas y scripts editados tras el run [748882 11-05, 760397]. Pregunta abierta; riesgo medio. `fe_D` es un fine-tune de DreaMS ssl (aprobado como base) [760397]. |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | Contiene copias byte a byte de ranker-features y sim-ranker-rows, así que hereda su riesgo [754292]. |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | Incluye scripts de entrenamiento (Apache) y logs; preguntado sin respuesta, riesgo bajo-medio [748882 11-05]. |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | Publica scripts de build [754574]. **Pregunta abierta**: la flag `src_spectral_library` incluye al depositante NIST MSDC; ¿es un derivado de NIST? Hay quien ya la apagó [760328]. |
| `sanpier/casmi-spectrum-model-v1` | Un participante dice que es un "spectrum model trained from scratch on train.parquet with its training code" [754292]; no lo verifiqué en el foro. |
| `popwenman/casmi26-scorer-train-v80` | Es un kernel de entrenamiento público (sin discusión específica), presumiblemente reproducible. |
| `takumuhata/casmi26-extlib` (CC0) | Sin procedencia ni código de build; pregunta abierta [760376]. **Riesgo.** |
| `taeyangg4/casmi26-extlib-gnps-full` | BUILD.json y procedencia por registro. Sus 117 filas de GNPS-NIST14-MATCHES caen en la excepción permitida. Están marcados registros `is_casmi_subset` (abierto) [760376]. |
| ICEBERG/GLACIER packages (`ahmedberatozer/casmi26-iceberg/-glacier`) | Los pesos MSG están aprobados; los shims y runners sin licencia son una pregunta abierta [753662 11-06]. |

Conclusión del debate: el monocultivo público (≥0.46) se apoya casi entero en intermedios con trazabilidad incompleta. Para una submission final segura conviene **reentrenar o reconstruir con código propio** (el host lo acepta explícitamente [745072, 748065]) y evitar las tablas del ranker sin generador.
