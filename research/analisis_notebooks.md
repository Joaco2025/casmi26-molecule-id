# Análisis de notebooks públicos — Enveda CASMI 2026 (2026-11-19)

## Estado del tablero
- Leaderboard público (top): 0.552, 0.540, 0.537, 0.532, 0.524 ... rank 20 ≈ 0.507. 5,599 equipos.
- Mejor notebook público: ~0.495–0.498 (varias copias). Oro (rank ~20) ≈ 0.503–0.507.
- Public LB ≈ 31% del test ≈ 125 moléculas → mover 1 molécula de rank 2→1 ≈ +0.004. Diferencias de 0.001–0.003 son ruido.
- Private LB ≈ 275 moléculas, distintas. Lo que se tunea a +0.002 en público puede perderse en privado.

## Hallazgo central: monocultivo
- 103/112 notebooks ≥0.460 (y 122/133 una semana después) adjuntan el mismo dataset `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`.
- 17 de los 37 notebooks descargados contienen una celda **byte-idéntica** de 529 KB (hash 4e358c75): el pipeline público de 0.465 embebido en base64 + 8 módulos (`runner, export_evidence, neural_scores, submission, ranking, bundle, consensus, outsiders`). Otros 7 contienen una variante casi idéntica (36fa0046).
- Copias exactas entre "autores distintos": `alexchilton 60-arms` = `kozykappa evidence-gated` = `taeyangg4 0.495`; `adityaraj exp320` = `moranzavdi v147`.
- Según alexchilton/busyaprime: **ningún miembro del top-10 del LB es autor de ninguno de los ~1,000 notebooks públicos.** El top real usa otra cosa.

## Arquitectura del pipeline monocultivo (0.465 → 0.498)
1. **Engine 1 (principal)**: candidatos a ±10 ppm (30 ppm fallback) desde un *pool* (PubChem tier + COCONUT + ChEBI/LIPID MAPS + PubChemLite) + estructuras **generadas modificando análogos espectrales** (biotransformaciones sobre vecinos de librería). Ranking con FPNet (spectrum→fingerprint, prvsiyan/ahmedberatozer) + 4 LightGBM. Reorden por `z(ranker)+0.15·pop`.
2. **Canal PubChem**: FPNet A+B + fold-safe ranquean PubChem fuera del pool; `S = z(fp) + 0.15·pop` con bonus por depositante espectral, NP (COCONUT/LOTUS/NPAtlas), refs LOTUS, sinónimos. Se intercala en ranks 2,4,6… y puede tomar rank 1 si `S>6 & pop≥5` o margen>150.
3. **Engine 2**: library matching + analog propagation + fingerprints + fragment matching, 2 GBM rankers (depth 6).
4. **Fusión** reciprocal-rank, colapso por InChIKey14.
5. **Orden final**: top-40 reordenados dentro de misma fórmula por **GLACIER / ICEBERG** (forward models ms-pred, Coley lab) o MetFrag-lite.
6. Capas posteriores (cada una +0.001…+0.006):
   - Neural scorer de sanpier (RR fusion, w_top 0.25 / w_mid 0.75) → 0.466–0.472
   - Fragment check "Spectral Parallax" (leader moves) → 0.477
   - Mass-accuracy prior timsTOF → ~0.481
   - External library overlay (GNPS/MassBank, TAU 0.80) → 0.484–0.487
   - FR 3-25 (re-ranker de fragmentos aprendido) → 0.488
   - P5 tail (nuevos candidatos del Engine 1) → 0.490
   - **Red de vecinos test-test** (N-1c, modified cosine ≥0.6, voto Tanimoto, λ 0.35) → 0.492–0.494
   - Anclas de train + 2 pasos de propagación (D-L1) → 0.495

## Lecciones empíricas (170 submissions de alexchilton, 13 de busyaprime, 18 de flexonafft)
- De 60 "knobs" sobre una base fija: 4 ganaron >+0.002; máximo +0.006; 34 perdieron; peor −0.047.
- **Cambiar entradas de partes calibradas pierde** (FPNet distinto en el ranker: −0.015; modelo neural "long-trained" con mejor CV offline: −0.019; isomer reranker NX: −0.058).
- **Mover el rank-1 es donde se gana y se pierde todo.** Dar más peso al neural en rank 1 → 0.448 / 0.359.
- Añadir librerías externas promoviendo a rank 1 → pierde (0.478 vs 0.492).
- Las ganancias reales vinieron de **señales nuevas**: re-ranker de fragmentos aprendido, nuevos candidatos generados, red test-test, jueces de rank-1 nuevos, generador de estructuras.
- CV offline (panel de 250 enveda-np-examples) **no** correlaciona bien con LB.

## Notebooks diferenciados (no puro monocultivo)
- **heliosli 0.496**: sobre la base añade componentes propios: FRIGID (generador de-novo condicionado por fórmula + fingerprint, SAFE-GPT, en 2ª T4, inserta su top-1 en rank 2 si sim≥0.7), RR3 (reranker de isómeros graph+transformer con corrección de estructuras de train), M5 (juez de isómeros M2+ICE-T+M3), joint ranker. flexonafft advierte que **los datasets públicos de heliosli tienen pesos demo** → el 0.496 público puede no reproducirse.
- **inversion (tutorial de-novo, 515 votos)**: transformer encoder (picos con embeddings sinusoidales) → decoder SMILES BPE. Línea base de-novo pura, sin retrieval. Score bajo.
- Familia antigua (prvsiyan / ahmedberatozer / canqiang E006, 0.40–0.446): mismos componentes en versión temprana (ICEBERG/GLACIER, DreaMS de hengck23, FPNet, analog ranker).

## Riesgo de elegibilidad
Casi todo el monocultivo depende de pesos públicos (prvsiyan fp-models, sanpier spectrum model, popwenman scorer v80, dmitriigluzdov assets) cuya reproducibilidad (código+datos de entrenamiento) está en debate en el foro. Ver `forum_digest.md`.
