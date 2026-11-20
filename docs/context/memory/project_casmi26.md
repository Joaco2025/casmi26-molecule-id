---
name: project-casmi26
description: "Enveda CASMI 2026 Kaggle competition context — deadline, LB state, reproducibility rule, research files location"
metadata:
  node_type: memory
  type: project
  originSessionId: 1baf9039-858c-4015-993f-efa61ef98bfe
  modified: 2026-11-19T20:59:22.099Z
---

User competes in Kaggle "enveda-CASMI26-molecule-id-mass-spectra" (MS/MS → SMILES, MRR@25 on InChIKey14). Final deadline 2026-12-14 (entry/merge 2026-12-07). User communicates in Spanish.

State on 2026-11-19: LB top 0.552, gold ≈0.503–0.507, best public notebooks ≈0.495 — all one monoculture pipeline (dmitriigluzdov v4g assets + sanpier neural + overlays). Public LB ≈125 molecules (1 molecule ≈ 0.004).

**Why:** Host rule — weights/intermediates without generating code + permitted data can get submissions removed from LB (forum 748882, 756893). NIST banned; CC-BY-NC ok; FRIGID ckpts explicitly allowed.
**How to apply:** Prefer self-trained, reproducible components; treat public intermediates (prvsiyan ranker-features, megayak sim rows) as high risk. Research lives in research/ (analisis_notebooks.md, forum_digest.md, github_sota.md). Kaggle CLI in .venv (token in ~/.kaggle/access_token). See [[feedback-kaggle-official-api]].
