---
name: reference-yuca
description: "Yuca = HPC cluster ACARUS (UniSon), SLURM, AMD MI210 GPUs (ROCm 7.2), SSH alias yuca; skill yuca-hpc-ops installed in this project"
metadata:
  node_type: memory
  type: reference
  originSessionId: 1baf9039-858c-4015-993f-efa61ef98bfe
  modified: 2026-11-20T05:37:46.488Z
---

**Yuca** is the HPC cluster at ACARUS, Universidad de Sonora (`yuca.unison.mx`). SSH alias `yuca` configured on the user's machine. The yuca-hpc-ops skill was written for `owen`, but **this user works on yuca as `jcastro`** (said 2026-11-20). CASMI lives at `/lustre/home/jcastro/casmi26` (`CASMI_ROOT`, default `$HOME/casmi26`), and the guard hook takes its user from `YUCA_GUARD_USER` or the real login.

## Hardware
- GPUs: AMD Instinct MI210 (gfx90a, 64 GB VRAM each) — **ROCm 7.2, NOT CUDA**. PyTorch must be a ROCm build.
- CPU nodes: AMD EPYC; GPU node: `amdgpu-hpc-02`
- Scheduler: SLURM, project account `p082`
- Storage: Lustre at `/lustre/proyectos/p082/` (700 GB quota); `/scratch` on compute nodes purges every 7 days

## Network caveat
UniSon proxies all HTTPS through a Fortinet with SSL inspection (CA not installed for user). Downloads from cluster can fail with cert errors — **never disable TLS verification**; stage downloads from outside or ask admins.

## How to operate (skill installed)
The skill `yuca-hpc-ops` is now at `.claude/skills/yuca-hpc-ops/` in this project. Load it with the Skill tool (`yuca-hpc-ops`) before any task that touches yuca or sends jobs there.

**How to apply:** I do NOT SSH to yuca myself. I prepare SLURM job scripts, commit them, and the user pushes via git + `ssh yuca 'sbatch ...'`. For this CASMI project, scripts go to `deploy/yuca/` or a `jobs/` dir; use the job template at `.claude/skills/yuca-hpc-ops/assets/job_template.slurm`. See [[project-casmi26]].
