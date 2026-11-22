# Fase 3 — generador de novo condicionado por fórmula (diseño)

Fecha: 2026-11-22. Objetivo: Clase 3 (verdad fuera de todo pool, peso 0.39) > 0. Meta del proyecto: 0.60 LB el 12-14,
lo que exige c3 ≈ 0.25–0.30. Este documento fija el diseño de la ruta pesada (decoder fingerprint+fórmula → SMILES);
la ruta rápida de ediciones RDKit (`casmi/generate.py`) es de otro agente y se compara/fusiona después.

## Idea
Estilo MSNovelist / "One Small Step with Fingerprints" (MIST+MolForge, 28–31 % top-1 en MSG con un FP bueno):
el encoder ya predice Morgan-2048 (`casmi/encoder.py`); un decoder transformer entrenado desde cero traduce
(probabilidades de bits, fórmula) → SMILES canónico sin estereo. Todo se entrena en yuca con datos públicos permitidos.

## Datos (scripts/build_generator_data.py, job CPU)
- Estructuras: `data/artifacts/candidates.parquet` (PubChem ∪ COCONUT ∪ train, ya en el rango de masa del test).
  Se toman todas las de COCONUT/train y una muestra determinista (hash) de PubChem (~5 M en total).
- Canonicalización: RDKit, sin estereo, un solo fragmento, carga neta 0, elementos C H N O P S F Cl Br I,
  SMILES ≤ 150 tokens. Fingerprint con `casmi.fingerprints.morgan_packed` (idéntico a inferencia).
- **Exclusión honesta:** fuera toda estructura con InChIKey14, identidad de la métrica o Tanimoto ≥ 0.85 respecto a
  cualquier verdad de Clase 2/2b/3 de `holdout_v2_s0..4` (misma regla que `encoder_excl.json`, extendida a PubChem
  y COCONUT, no solo a la librería).
- Salida: shards → `tokens.npy` (uint8), `fps.npy` (uint8 empaquetado, 256 B), `formula.npy` (conteos), `vocab.json`,
  `calib.npz`. Estimado ≤ 3 GB.
- Calibración del ruido: cuantiles de la probabilidad predicha por el encoder en bits verdaderos 1 y 0, medidos en las
  moléculas de **Clase 2/2b** (`enc_pred_2247113`); la Clase 3 queda solo para evaluar.

## Modelo (casmi/generator.py)
- Memoria del decoder: MLP(2048 probs → 1024) → 16 tokens de d_model, más 1 token por elemento (embedding de elemento
  + embedding del conteo). Decoder transformer pre-norm con caché KV propia (para decodificar rápido en CPU).
- Entrenamiento (scripts/train_generator.py, 1 MI210, ≤ 24 h): teacher forcing, AdamW, warmup + coseno, bf16.
  Todos los arrays viven en la GPU. Entrada ruidosa: 10 % bits limpios, 90 % probabilidades muestreadas de los
  cuantiles calibrados (bit 1 → cuantil "on", bit 0 → cuantil "off").
- Dos tamaños en paralelo: S (d=384, 6 capas) y L (d=512, 8 capas).

## Decodificación con restricción de fórmula
- Cada token sabe qué átomos pesados aporta (C, c, [nH], Cl, …). Se enmascaran los tokens que excedan los conteos
  restantes y EOS solo se permite cuando todos quedan en 0. Al terminar: RDKit parsea y se exige la fórmula exacta
  (incluye H). Beam search (y muestreo con temperatura como alternativa), dedupe por `casmi.metric.identity`.
- Puntaje de los generados: log-prob del decoder + soft-Tanimoto con las probabilidades del encoder
  (`casmi.ltr.encoder_features`).

## Evaluación (scripts/generate_candidates.py)
- Moléculas de Clase 3 de `holdout_v2_s0..4`, probs de `enc_pred_2247113`, fórmula de la verdad (oráculo) y, como
  caso realista, fórmulas del pool rankeado (`c3_eval`).
- Métricas: recall de identidad exacta top-1/10/25/100, Tanimoto del mejor generado a la verdad, tiempo CPU por
  molécula (4 hilos). Fusión: insertar generados tras el puesto k del ranking LTR existente, con compuerta por
  confianza; medir c1/c2/c2b/c3 y `mrr_lb_est` (no debe empeorar c1/c2/c2b).

## Riesgos
- El encoder es débil (val Tanimoto ≈ 0.37): el techo del decoder depende de él. Mitigación posterior: afinar el
  decoder con predicciones reales del encoder sobre la librería, y encoders mejores (jobs 2247236/7/8).
- Presupuesto Kaggle: decodificar ~1,200 moléculas en 4 CPU; se mide y se ajustan beam/longitud.
