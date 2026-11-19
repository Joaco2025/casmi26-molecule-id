# GitHub + SOTA MS/MS→estructura — investigación para CASMI 2026

Fecha: 2026-11-19. Fuentes: `gh search`, repos clonados en `research/github/`, búsqueda web, y cruces con los notebooks/foro ya descargados (`research/notebooks`, `research/forum/all_threads.md`).

## 1. Repos de GitHub de la competencia

Búsquedas: "CASMI 2026", casmi26, "enveda casmi", "CASMI26 kaggle", "enveda-CASMI26", casmi-2026, CASMI2026 → ~70 repos, **todos con 0–2 ★**. Ningún miembro del top-10 del LB tiene repo público identificable. La mayoría son esqueletos o forks del pipeline público.

### Clonados (`--depth 1` en `research/github/<owner>__<repo>/`)

| Repo | Push | Enfoque | Score reportado | Valor para nosotros |
|---|---|---|---|---|
| idealfeng/Enveda-CASMI-2026 | 11-17 | Reproduce el linaje público (Flexonafft, prvsiyan, canqiang…) + ablaciones con bootstrap pareado. `docs/LESSONS.md` = registro de rutas fallidas | Public **0.488** | **Alto**: lista de negativos (MIST release "input-insensitive", ranker agresivo −, libs externas promovidas a rank 1 −, generación ampliada −0.015), FIORA cargado OK |
| Satsuki-Tam/CASMI2026 | 10-30 | Linaje público (0.464) + baseline propio B1 (LambdaRank) + generación de análogos biosintéticos (36 ediciones, 1–2 pasos) para clase 3; colaboración Claude+Codex | Public 0.464 (E0), B1 0.379 | **Alto**: experimento E2b "forward vs FP en no-vistos" (FP+GL MRR 0.715 vs FP 0.679 vs ICE 0.656 vs GL 0.625, n=200 NP); tesis "clase 2 = NP poco documentados → el prior de popularidad pesa menos de lo que la panel sugiere"; generación gt3 +0.027 en C3 local |
| shiferaxa/casmi26 | 10-13 | Harness local del pipeline prvsiyan con máscaras clase 1/2/3 sobre `enveda-np-examples` | 0.119→0.290 (sept) | Medio: el ranker LGBM varía ±0.05 LB según versión de features; el FP model es la palanca individual más grande (+0.08) |
| frapercan/casmi26 | 11-12 | **Propio**: Transformer de picos con preentrenamiento JEPA (no etiquetado) + cabezas InfoNCE / predicción de latente de un PLM químico congelado (ChemBERTa-77M-MTR) / Morgan FP / SAE top-k | Val clase-2 (1,500 NP held-out): FP-head 0.440 → **ensemble 0.500** | **Alto**: única evidencia pública de que alinear espectro→embedding de LM molecular supera al FP-head (+0.06 MRR en clase 2). No en LB |
| senanurcetin/enveda-casmi26 | 11-12 | Retrieval + LambdaRank con evaluación por clase y bootstrap | Interno: C1 0.867 / C2 0.839 / **C3 0.037**; LB 0.309 | Medio: confirma que C3 ≈ 0 para todo pipeline basado en retrieval |
| OctaLuna/enveda-casmi-2026 | 11-16 | Plan en 3 pilares (DreaMS+FAISS, MIST, DiffMS/MARLIN) — en español | sin LB | Bajo (diseño, poca evidencia) |
| sweeden-ttu/casmi-2026 | 11-19 | FPNet + LGBM + propagación por red, entrenamiento en Colab | sin LB | Bajo |
| GiantWizard/casmi26 | 11-07 | notebooks sin README (GiantWizard está en LB 0.507) | — | Revisar si hay tiempo |

Otros relevantes no clonados: billylu24 (reproducciones Flexonafft 0.441), akmalkhaniub (Stein-Scott + neutral-loss CSR), kcirtapfromspace (explicador Rust/WASM).

**Conclusión §1**: GitHub no aloja nada por encima del pipeline público. Las dos señales "nuevas" con evidencia son (a) **frapercan: espectro→latente de LM químico (JEPA+PLM) supera FP en clase 2** y (b) **Satsuki: generación de análogos biosintéticos + FP gate da señal en C3**.

## 2. Métodos SOTA (fuera de Kaggle)

Leyenda: R = retrieval/ranking de candidatos, DN = de novo, FW = forward (estructura→espectro). "Kaggle" = uso en notebooks públicos (conteo de `grep` en 37 notebooks descargados / menciones en foro).

| Método | Tipo | Resultado reportado (MassSpecGym salvo nota) | Código / pesos | Licencia | Costo | Uso en Kaggle público |
|---|---|---|---|---|---|---|
| **FPNet** (prvsiyan, Kaggle) | R (espectro→FP) | — | Kaggle datasets | competencia CC BY-NC | bajo | **Núcleo** de todo el linaje |
| ICEBERG (ms-pred) | FW | NP retrieval top-1 29% vs 20% siguiente; "MSG in the Wild": hit@1 36% | coleygroup/ms-pred ★174 | MIT | medio-alto (GPU) | **Sí**, rerank intra-fórmula (34 nb) |
| GLACIER (ms-pred) | FW | Mass Challenge 3: 69.95 | ms-pred | MIT | medio | **Sí** (34 nb) |
| DreaMS (Pluskal) | R/embedding (SSL en GeMS, ~700M espectros) | fuerte en similitud / análogos | pluskal-lab/DreaMS ★223, pesos Zenodo | MIT | bajo-medio | **Solo como "recurso de candidatos" (hengck23)**; en el pipeline congelado la rama DreaMS está **anulada por un bug `NameError: Path`**. Los embeddings NO se usan como señal de ranking |
| MIST | R (espectro→FP, transformer de fórmulas de subpicos) | hit@1 14.6 (formula-known, MCES split); formula split 46.8 | samgoldman97/mist ★83 | MIT (ojo: checkpoints originales entrenados con NIST → **no permitidos**; usar los de MassSpecGym/FRIGID) | medio (necesita anotación de subfórmulas) | Casi no (1 nb); idealfeng: release congelado daba FP constante (bug de integración) |
| MIST-CF | fórmula molecular desde MS/MS | — | samgoldman97/mist-cf | MIT (verificar datos de entrenamiento: NIST) | bajo | No |
| JESTR | R (embedding conjunto) | ~11.8 hit@1 (formula unknown) | HassounLab/JESTR1 | MIT | bajo | 1 mención |
| SpecBridge (2026) | R: DreaMS fine-tune → espacio latente de ChemBERTa congelado | dice +16% R@1 sobre GLMR; aggregator 84.7 R@1 (**sospechoso**: el audit v1.5 muestra >82% explotando artefactos del set de candidatos) | HassounLab/SpecBridge (pesos no confirmados) | ? | bajo | **No** |
| GLMR (AAAI 2026) | R contrastivo + LM generativo | +40% top-1 vs baselines | ? | ? | medio | No |
| MSAlign | R | formula split 53.8 | ? | ? | ? | No |
| FraGNNet | FW (grafo de fragmentos) | retrieval 31.9 (formula split), 46.6 MC3 | FraGNNet/fragnnet ★13 | BSD-2 | medio | No |
| FIORA | FW (GNN sobre enlaces) | — | BAMeScience/fiora ★56 | MIT | bajo-medio | Mencionado en 13 nb, idealfeng solo "componente admitido" sin ganancia LB |
| CFM-ID 4 | FW | — | — | modelos entrenados con METLIN → **probablemente no elegible** (hilo 743774) | alto | 2 nb |
| MS2DeepScore 2 | similitud espectral aprendida | — | matchms/ms2deepscore ★89 | Apache-2.0 | bajo | 5 nb (marginal) |
| MS2Query | búsqueda de análogos | — | — | Apache-2.0 | bajo | 1 nb |
| SIRIUS / CSI:FingerID | R (FP+fórmula) | referencia histórica | sirius-ms/sirius | AGPL-3.0, pero CSI:FingerID es **servicio web con cuenta** y modelos NIST → **inviable offline / no elegible** | — | No |
| MSNovelist | DN (FP→SMILES LSTM) | ~0% top-1 MSG | meowcat/MSNovelist | AGPL-3.0, depende de FP de CSI:FingerID | medio | No |
| Spec2Mol / SMILES-Transformer | DN | ~0% top-1 MSG | — | — | — | No |
| MADGEN | DN (andamio+atención) | 1.31% (MSG), 2.10% (CANOPUS) | público | ? | alto | No |
| **DiffMS** | DN (difusión de grafos con fórmula) | 2.30% top-1 / 4.25% top-10 | coleygroup/DiffMS ★128, pesos Zenodo 15122968 | MIT; preentrenado con HMDB → **host: permitido** | alto | No (8 menciones en foro; un usuario lo abandonó por MC) |
| Test-time tuned LM (Mismetti, ICLR 2026) | DN (enc-dec SMILES + TTT) | 3.16% MSG, **12.88% NPLIB1** | ? | ? | alto | No |
| **FRIGID** (Coley, ICML 2026) | DN: MIST-enc → diffusion LM sobre SAFE + **refinamiento guiado por ICEBERG** (remask de fragmentos alucinados), escalado log-lineal con rondas de inferencia | SOTA de novo reportado en MSG/NPLIB1 (ver paper 2604.16648) | coleygroup/FRIGID ★26, ckpt Zenodo 19685145 | código Apache-2.0, ckpt CC BY-NC — **host lo autorizó explícitamente** (hilos 746430, 748882) | alto (2ª T4, ~8h) | **Solo heliosli (0.496)** como canal C3 en GPU secundaria; flexonafft dice que el dataset público tiene "demo weights" |
| **MIST + MolForge** (NeurIPS 2025, "One Small Step with Fingerprints") | DN: FP predicho → umbral binario → decoder FP→SMILES (MolForge) | **28–31% top-1, 36–40% top-10 en MSG** (decoder entrenado con ~3M moléculas) | MIST y MolForge públicos; código propio no encontrado | MIT (MIST) / verificar MolForge | medio | **No** |
| DualLGD (2605.07048) | DN (difusión line-graph) | mejora sobre DiffMS/MADGEN | pesos Zenodo 20281201 | CC BY 4.0 (preentreno HMDB, permitido) | alto | No |
| FlowMS (2603.18397) | DN (flow matching) | — | ? | ? | alto | No |
| BioTransformer / MINE / reglas biosintéticas | generación de candidatos por reglas | — | públicos | varias | bajo | Parcial: `derive.py` del motor 1 (transformaciones de análogos) y "P5 tail"; foro 753400 reporta negativo con reglas puras |

### Advertencia de evaluación
"MassSpecGym in the Wild" (ICML 2026, arXiv 2606.19624) audita 26 papers: 17 con leakage, shortcuts o bugs. Ordenar por el orden por defecto de PubChem (sin mirar el espectro) da >49% hit@1; artefactos del set de candidatos permiten >82%. En su tabla corregida ICEBERG (36% hit@1) supera a MIST (9.6%). Los números de retrieval de SpecBridge/GLMR deben leerse con esa cautela; el resultado 28–31% de MIST+MolForge también necesita validación propia.

## 3. Qué NO está explotado por la monocultura pública (y tiene evidencia)

| Señal | Clase objetivo | Evidencia | Estado público |
|---|---|---|---|
| Decoder FP→estructura (MIST+MolForge / umbral de FP) | **3** | 28–31% top-1 MSG (paper NeurIPS 2025) — orden de magnitud sobre DiffMS | Nadie lo usa |
| FRIGID con refinamiento ICEBERG, bien integrado (no "demo weights") | **3** | ICML 2026, escala con cómputo; autorizado por el host | Solo heliosli, parcialmente |
| Espectro→latente de LM químico (SpecBridge / JEPA+ChemBERTa de frapercan) | **2** | frapercan: clase 2 0.440→0.500 (+0.06) sobre FP-head | Nadie en Kaggle |
| Embeddings DreaMS como feature de ranking / análogos | 1–2 | MIT, SSL masivo, base de SpecBridge | Rama rota por bug en el pipeline congelado |
| Forward models adicionales (FraGNNet, FIORA) en ensemble con ICE/GL | 2 (isómeros) | Satsuki E2b: FP+GL > cualquiera solo; GLACIER lidera MC3 | FIORA probado sin ganancia; FraGNNet no |
| Generación de análogos biosintéticos con gate de FP/forward | 3 | Satsuki gt3: +0.027 C3 local, sin dañar C1/C2 | Solo "P5 tail" (+0.002 LB) |

No viables: SIRIUS/CSI:FingerID (servicio web, NIST), CFM-ID (METLIN), checkpoints MIST originales (NIST).

## Fuentes
- [DiffMS](https://www.alphaxiv.org/abs/2502.09571) · [MADGEN](https://arxiv.org/html/2501.01950v3) · [One Small Step with Fingerprints](https://arxiv.org/html/2508.04180v3) · [Test-Time Tuned LMs](https://arxiv.org/abs/2510.23746) · [DualLGD](https://arxiv.org/pdf/2605.07048) · [FlowMS](https://arxiv.org/pdf/2603.18397)
- [FRIGID paper](https://arxiv.org/html/2604.16648v1) · [coleygroup/FRIGID](https://github.com/coleygroup/FRIGID)
- [MassSpecGym in the Wild](https://arxiv.org/html/2606.19624) · [msms-models HF](https://huggingface.co/harrylau/msms-models) · [MassSpecGym](https://arxiv.org/pdf/2410.23326)
- [SOTA2 MassSpecGym retrieval](https://www.sota2.com/research/task/molecule-retrieval) · [SpecBridge](https://arxiv.org/html/2601.17204v1) · [GLMR](https://arxiv.org/pdf/2511.06259)
- [DreaMS README](https://raw.githubusercontent.com/pluskal-lab/DreaMS/main/README.md)
- Licencias verificadas con `gh api repos/...` (DreaMS, MassSpecGym, mist, mist-cf, ms-pred, DiffMS, JESTR1, ms2deepscore, fiora: MIT/Apache; MSNovelist y SIRIUS: AGPL-3.0; fragnnet: BSD-2).
- Foro: hilos 746430, 748882, 750330 (FRIGID/HMDB/NIST), 751300 (clase 3), 755089 (MC isomers), 753400 (reglas biotransformación negativo).
