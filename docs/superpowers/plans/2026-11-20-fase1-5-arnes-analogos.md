# Fase 1.5 — Arnés v2 + propagación por análogos · Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Medir con honestidad dónde se pierde el MRR (arnés v2: Clase 2b timsTOF, Clase 3 sin vecinos, recall/rango de la verdad, varias semillas, bootstrap pareado, sin `in_coconut` implícito) y dar a la Clase 2 su primera señal espectro→estructura sin redes neuronales: vecinos espectrales por modified cosine → similitud de Tanimoto del candidato con esas estructuras.

**Architecture:** Tres piezas nuevas en `casmi/`: `fingerprints.py` (Morgan empaquetado en `uint64` + Tanimoto con `np.bitwise_count`), `analogs.py` (`AnalogIndex`: vectores binned consenso por estructura y modo → preselección por producto punto → modified cosine exacto sobre las filas de la librería) y `diagnostics.py` (estadísticas del pool por consulta). `validation.py` gana la Clase 2b, la exclusión de vecinos en la Clase 3 y métricas nuevas; `ranker.py` gana pesos explícitos (`RankWeights`) y la feature `analog`. Todo corre en CPU en yuca por `sbatch`.

**Tech Stack:** Python 3.12 (`.venv` offline desde `bundle/`), numpy 2.5 (`np.bitwise_count`), pandas, pyarrow, numba, rdkit==2026.3.3, pytest. **Sin dependencias nuevas.**

**Spec:** `docs/superpowers/specs/2026-11-19-ruta3-hibrida-design.md` (esta fase se inserta entre la Fase 1 y la Fase 2; razones en la sesión de ideación del 2026-11-20: la Clase 2 no tiene ninguna señal espectral y el arnés premia `in_coconut`).

## Global Constraints

- Todas las de `docs/superpowers/plans/2026-11-19-fase1-fundaciones.md` siguen vigentes (RDKit `2026.3.3`, clave de identidad de la métrica, formato de submission, corrección de enveda-180 `0.00054858` Da, NIST prohibido, reproducibilidad por script).
- **Nunca** `in_train` como feature ni como peso (lo guarda `test_ranking_ignores_in_train_flag`; esta fase añade la misma guarda para `RankWeights`).
- **En yuca nada de Python/pytest en el login.** Cada paso "Run" se ejecuta como `TESTS='<selector>' sbatch jobs/casmi_tests.slurm` (Task 1) y se lee `logs/casmi-tests_<jobid>.out`; antes de cada envío: `python3 .claude/hooks/check_slurm.py jobs/<job>.slurm` y `sbatch --test-only`. `squeue`/`sacct` como mucho cada 60 s.
- Fingerprint de análogos: Morgan radio 2, 2048 bits (`rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)`), empaquetado en 32 × `uint64`.
- Bins de `AnalogIndex`: fragmentos `floor(mz + 0.3)` para 1 ≤ bin < 1200 y pérdidas neutras `floor(precursor_mz − mz + 0.3)` para 1 ≤ bin < 600 → vector de 1,800 dims, `float16`, normalizado L2 sobre intensidades `sqrt`.
- El índice de validación se construye **sin** filas `ingest_lib == 'enveda-np-examples'` (las consultas de la Clase 1 salen de ahí); el de Kaggle **con** todas las filas. Ambos los genera `scripts/build_analogs.py`.
- Valores iniciales de la propagación: `top_n = 200` por producto punto, `k = 10` vecinos por modified cosine, tolerancia 0.01 Da, `min_matched = 4`, `min_mcos = 0.5`, peso `w = mcos²`, `analog_score = Σ w·T / Σ w` (0 si no hay vecinos).
- Pesos del ranker: `RankWeights(pop=1.0, coconut=1.0, lib=2.0, analog=0.0)` por defecto (idéntico a la Fase 1); los valores finales se deciden en la Task 9 con el arnés, no en el LB.
- Estimación de LB local: `mrr_lb_est = 0.16·c1 + 0.45·c2b + 0.39·c3` (mezcla 16/45/39, hilo 741597).
- Criterio de salida de la fase: Clase 2b con análogos ≥ Clase 2b sin análogos + 0.08 (IC 95% del bootstrap pareado > 0) y Clase 1 sin pérdida > 0.005.

## Review Focus

1. **Consulta sin vecinos espectrales** (masa o química sin análogos, espectro de ≤ 3 picos) → `analog_score` = 0 para todos los candidatos y el orden cae a los demás términos, sin excepción. Test en Task 7.
2. **Fuga de la verdad por el índice de análogos**: en Clases 2, 2b y 3 la estructura de la verdad (y en la 3 sus vecinos Tanimoto ≥ 0.7) nunca puede aparecer como vecino. Test en Task 6 y Task 3.
3. **Aducto fuera de `ADDUCT_DELTA` en la librería** (no se puede reconstruir el precursor para modified cosine) → esa fila se ignora, no rompe la consulta. Test en Task 6.
4. **Candidato con SMILES que RDKit no parsea** → fingerprint nulo (todo ceros), Tanimoto 0, sin excepción. Test en Task 2.
5. **Holdout v1 guardado sin los campos nuevos** → `Holdout.load` lo carga con `exclude_lib_ik` vacío y la evaluación sigue funcionando. Test en Task 3.

---

## File Structure

```
casmi/fingerprints.py      # NUEVO: morgan_packed, tanimoto_one_to_many, tanimoto_matrix
casmi/spectra.py           # + modified_cosine (numba)
casmi/analogs.py           # NUEVO: binned_vector, AnalogIndex (build/save/load/query), analog_score
casmi/validation.py        # + Clase 2b, vecinos en Clase 3, exclude_lib_ik, reciprocal_ranks, paired_bootstrap
casmi/diagnostics.py       # NUEVO: pool_stats por consulta (E1/E2), oráculo de análogos (E3)
casmi/ranker.py            # + RankWeights, analog feature
scripts/build_analogs.py   # NUEVO: fingerprints de la librería + AnalogIndex (val y kaggle)
scripts/build_holdout.py   # + --n-c2b, --c3-neighbour-tanimoto, --fps
scripts/diagnose_pool.py   # NUEVO: E1–E4 → reports/diagnose_<tag>.json
scripts/run_validation.py  # + --holdouts (varios), --weights (grid), bootstrap contra la línea base
kaggle/inference/infer.py  # + carga opcional de analogs/ y RankWeights
scripts/stage_kaggle_assets.sh  # + analogs/
jobs/casmi_tests.slurm     # NUEVO: pytest con selector, 4 CPU, 20 min
jobs/casmi_phase15.slurm   # NUEVO: build_analogs, 5 holdouts v2, diagnose, grid de validación, timing
tests/test_fingerprints.py, tests/test_analogs.py, tests/test_diagnostics.py  # NUEVOS
tests/test_spectra.py, tests/test_validation.py, tests/test_ranker.py        # ampliados
```

---

### Task 1: Job de tests en yuca

**Files:**
- Create: `jobs/casmi_tests.slurm`

**Interfaces:**
- Produces: `TESTS='<selector pytest>' sbatch jobs/casmi_tests.slurm` → log `logs/casmi-tests_<jobid>.out` con la salida de `.venv/bin/pytest -q $TESTS` (sin `TESTS`, la suite completa).

- [ ] **Step 1:** Escribir `jobs/casmi_tests.slurm` copiando la cabecera de `jobs/casmi_setup.slurm` (`-A p082`, `-p cpu`, `-J casmi-tests`, 4 CPU, 8G, `--time=00:20:00`, logs en `logs/%x_%j.*`, `set -euo pipefail`, `cd "$ROOT/code"`), imprime commit y ejecuta `.venv/bin/pytest -q ${TESTS:-}`.
- [ ] **Step 2:** `python3 .claude/hooks/check_slurm.py jobs/casmi_tests.slurm` → OK; `sbatch --test-only jobs/casmi_tests.slurm` → "to start at".
- [ ] **Step 3:** `sbatch jobs/casmi_tests.slurm`; esperar (≤ 1 consulta/60 s). Expected: `60 passed`.
- [ ] **Step 4: Commit** `git add jobs/casmi_tests.slurm && git commit -m "jobs: pytest job with selector for yuca"`

---

### Task 2: Fingerprints empaquetados y Tanimoto

**Files:**
- Create: `casmi/fingerprints.py`
- Test: `tests/test_fingerprints.py`

**Interfaces:**
- Produces:
  - `N_BITS = 2048`, `N_WORDS = 32`
  - `morgan_packed(smiles_list: list[str]) -> np.ndarray` de forma `(n, 32)` `uint64`; SMILES inválido → fila de ceros.
  - `tanimoto_one_to_many(q: np.ndarray[(32,)], db: np.ndarray[(n,32)]) -> np.ndarray[(n,)] float32`; unión 0 → 0.
  - `tanimoto_matrix(a: (m,32), b: (n,32)) -> (m,n) float32`, en bloques de 4,096 filas de `b`.

- [ ] **Step 1: Write the failing tests**

```python
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator, MolFromSmiles
from casmi.fingerprints import morgan_packed, tanimoto_one_to_many, tanimoto_matrix
from conftest import CAFFEINE, THEOBROMINE, GLUCOSE

def test_tanimoto_matches_rdkit():
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref = DataStructs.TanimotoSimilarity(gen.GetFingerprint(MolFromSmiles(CAFFEINE)),
                                         gen.GetFingerprint(MolFromSmiles(THEOBROMINE)))
    fp = morgan_packed([CAFFEINE, THEOBROMINE])
    assert fp.shape == (2, 32) and fp.dtype == np.uint64
    assert abs(tanimoto_one_to_many(fp[0], fp[1:])[0] - ref) < 1e-6

def test_invalid_smiles_gives_zero_row_and_zero_similarity():
    fp = morgan_packed(['C1CC(', CAFFEINE])
    assert not fp[0].any()
    assert tanimoto_one_to_many(fp[0], fp).tolist() == [0.0, 0.0]

def test_matrix_agrees_with_one_to_many():
    fp = morgan_packed([CAFFEINE, THEOBROMINE, GLUCOSE])
    m = tanimoto_matrix(fp, fp)
    assert np.allclose(np.diag(m), 1.0) and np.allclose(m[1], tanimoto_one_to_many(fp[1], fp))
```

- [ ] **Step 2:** `TESTS=tests/test_fingerprints.py sbatch jobs/casmi_tests.slurm` → FAIL (`ModuleNotFoundError: casmi.fingerprints`).
- [ ] **Step 3:** Implementar en `casmi/fingerprints.py`: bits con el generador de Morgan (`GetFingerprintAsNumPy`) → `np.packbits(..., bitorder='little').view(np.uint64)`; Tanimoto con `np.bitwise_count(a & b).sum(-1)` / `np.bitwise_count(a | b).sum(-1)`.
- [ ] **Step 4:** Re-ejecutar → PASS.
- [ ] **Step 5: Commit** `feat: packed Morgan fingerprints and vectorized Tanimoto`

---

### Task 3: Holdout v2 (Clase 2b timsTOF, vecinos en Clase 3, `exclude_lib_ik`)

**Files:**
- Modify: `casmi/validation.py` (`Holdout`, `build_holdout`)
- Modify: `scripts/build_holdout.py`
- Test: `tests/test_validation.py`

**Interfaces:**
- Consumes: `morgan_packed`, `tanimoto_one_to_many` (Task 2).
- Produces:
  - `Holdout.exclude_lib_ik: dict[str, set[str]]` — identidades que el índice de análogos debe ignorar por molécula; guardado en `exclusions.json` bajo `'lib_ik'`; `load` sin esa clave → `{}`.
  - `build_holdout(meta, train_path, np_iks, n_per_class=200, seed=0, n_c2b=0, lib_fps=None, c3_neighbour_tanimoto=None) -> Holdout`
    - `cls == 4` es la Clase 2b: estructuras (`ik`) cuyas filas elegibles son **todas** `ingest_lib == 'enveda-180'`, disjuntas de las Clases 1–3; consultas de enveda-180; `exclude_rows` = todas las filas del `ik`; la estructura sigue en el pool.
    - `lib_fps = (iks: np.ndarray[str], fps: np.ndarray[(n,32)])`. Con `c3_neighbour_tanimoto = t`, para cada molécula de Clase 3 se añaden a `exclude_rows` todas las filas de los `ik` con Tanimoto ≥ t frente a la verdad.
    - Para Clases 2, 4 y 3: `exclude_lib_ik[mid] = {ik}` (∪ vecinos en la 3). Clase 1: vacío.
    - Las moléculas 2b se añaden **al final** del `plan`, de modo que con `n_c2b=0` y `c3_neighbour_tanimoto=None` el holdout es idéntico al de la Fase 1.
- `scripts/build_holdout.py`: flags `--n-c2b` (default 0), `--fps` (dir de `build_analogs.py`, Task 8), `--c3-neighbour-tanimoto` (default ninguno).

- [ ] **Step 1: Write the failing tests** (en `tests/test_validation.py`; el fixture `val_train` gana 5 alcoholes extra `C{n}O` con n = 40..44 que solo tienen filas `enveda-180`)

```python
def test_v1_holdout_unchanged_by_new_defaults(val_meta, val_train): ...
    # build_holdout(..., 5, 0) == build_holdout(..., 5, 0, n_c2b=0): mismas queries y exclusiones

def test_class2b_is_enveda180_only_and_hidden(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0, n_c2b=3)
    q = h.queries[h.queries.cls == 4]
    assert q.molecule_id.nunique() == 3
    for mid, g in q.groupby('molecule_id'):
        ik = identity(g.truth_smiles.iat[0])
        assert set(val_meta.ingest_lib[val_meta.ik == ik]) == {'enveda-180'}
        assert set(h.exclude_rows[mid]) == set(val_meta.row[val_meta.ik == ik])
        assert h.exclude_lib_ik[mid] == {ik} and mid not in h.exclude_ik14

def test_class3_neighbours_are_hidden_from_library(val_meta, val_train):
    iks = val_meta.drop_duplicates('ik')
    fps = (iks.ik.to_numpy(), morgan_packed(iks.smiles.tolist()))
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0, lib_fps=fps, c3_neighbour_tanimoto=0.7)
    mid = h.queries[h.queries.cls == 3].molecule_id.iat[0]
    assert len(h.exclude_lib_ik[mid]) > 1          # alcoholes homólogos son vecinos ≥ 0.7
    assert set(val_meta.row[val_meta.ik.isin(h.exclude_lib_ik[mid])]) <= set(h.exclude_rows[mid])

def test_load_v1_exclusions_without_lib_ik(tmp_path, val_meta, val_train):
    # guardar, borrar la clave 'lib_ik' del json, cargar → exclude_lib_ik == {}
```

- [ ] **Step 2:** `TESTS=tests/test_validation.py sbatch jobs/casmi_tests.slurm` → FAIL en los cuatro nuevos.
- [ ] **Step 3:** Implementar en `casmi/validation.py` con las firmas de arriba; actualizar el docstring del módulo (Clase 2b y vecinos) y `scripts/build_holdout.py`.
- [ ] **Step 4:** Re-ejecutar → PASS (incluidos los 7 tests previos).
- [ ] **Step 5: Commit** `feat: holdout v2 with timsTOF class 2b and class-3 neighbour removal`

---

### Task 4: Métricas v2 y bootstrap pareado

**Files:**
- Modify: `casmi/validation.py` (`evaluate`)
- Test: `tests/test_validation.py`

**Interfaces:**
- Produces:
  - `reciprocal_ranks(ranked: dict, truth: dict, k=25) -> dict[str, float]` (0.0 si no aparece).
  - `evaluate(ranked, holdout) -> dict` añade, sin cambiar las claves existentes: `mrr_c2b`, `recall25_c{1,2,3,2b}`, `mrr_mean_b = mean(c1, c2b, c3)`, `mrr_lb_est = 0.16·c1 + 0.45·c2b + 0.39·c3`, `rr: dict[mid, float]`. Si no hay moléculas de una clase, sus métricas valen 0.0.
  - `paired_bootstrap(rr_a: dict, rr_b: dict, n=2000, seed=0) -> dict(diff, lo, hi)` sobre las moléculas comunes; `diff = mean(b − a)`, IC 95% por percentiles.

- [ ] **Step 1: Write the failing tests**

```python
def test_evaluate_reports_c2b_recall_and_lb_estimate(): 
    # holdout sintético: 1 molécula por clase {1,2,3,4}; ranked con la verdad en pos 1 (c1), 2 (c2b), ausente (c2, c3)
    assert r['mrr_c2b'] == 0.5 and r['recall25_c2b'] == 1.0 and r['recall25_c3'] == 0.0
    assert r['mrr_lb_est'] == pytest.approx(0.16 * 1.0 + 0.45 * 0.5)

def test_paired_bootstrap_detects_uniform_gain():
    a = {f'm{i}': 0.0 for i in range(50)}; b = {k: 1.0 for k in a}
    out = paired_bootstrap(a, b)
    assert out['diff'] == 1.0 and out['lo'] == out['hi'] == 1.0

def test_paired_bootstrap_zero_when_identical():
    a = {f'm{i}': i / 50 for i in range(50)}
    assert paired_bootstrap(a, dict(a))['diff'] == 0.0
```

- [ ] **Step 2:** Ejecutar → FAIL.
- [ ] **Step 3:** Implementar; `mrr_at_k` de `casmi/metric.py` no cambia (se reutiliza `identity`).
- [ ] **Step 4:** Ejecutar → PASS.
- [ ] **Step 5: Commit** `feat: per-molecule reciprocal ranks, class-2b/recall metrics and paired bootstrap`

---

### Task 5: Pesos explícitos del ranker (`RankWeights`)

**Files:**
- Modify: `casmi/ranker.py`
- Test: `tests/test_ranker.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) RankWeights(pop=1.0, coconut=1.0, lib=2.0, analog=0.0)`; `RankWeights.parse('pop=1,coconut=0,lib=2,analog=3') -> RankWeights` (claves desconocidas → `ValueError`; **`in_train` no es una clave válida**).
  - `rank_molecule(group, lib, idx, tau=0.80, exclude_rows=None, exclude_ik14=None, exclude_ident=None, weights: RankWeights = RankWeights(), analogs=None, exclude_lib_ik=None) -> list[str]` — `score = pop·w.pop + in_coconut·w.coconut + lib_cos·w.lib + analog·w.analog`. Con los defaults la salida es idéntica a la de la Fase 1. `analogs`/`exclude_lib_ik` se usan en la Task 7.

- [ ] **Step 1: Write the failing tests**

```python
def test_default_weights_reproduce_phase1(caffeine_group, tiny_library, tiny_index):
    assert rank_molecule(caffeine_group, tiny_library, tiny_index) == \
           rank_molecule(caffeine_group, tiny_library, tiny_index, weights=RankWeights())

def test_coconut_weight_zero_ignores_flag(...):
    # pool donde dos isómeros sin popularidad difieren solo en in_coconut: con coconut=0 el orden
    # no depende de in_coconut (se invierte el flag y el resultado no cambia)

def test_weights_reject_in_train():
    with pytest.raises(ValueError):
        RankWeights.parse('in_train=1')
```

- [ ] **Step 2:** Ejecutar `tests/test_ranker.py` → FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Ejecutar → PASS, incluido `test_ranking_ignores_in_train_flag`.
- [ ] **Step 5: Commit** `feat: explicit ranker weights; in_coconut weight configurable`

---

### Task 6: Modified cosine y `AnalogIndex`

**Files:**
- Modify: `casmi/spectra.py`
- Create: `casmi/analogs.py`
- Test: `tests/test_spectra.py`, `tests/test_analogs.py`

**Interfaces:**
- Consumes: `clean_peaks`, `_greedy_cosine` (spectra), `SpectralLibrary` (`mz`, `it`, `npk`, `meta` con `row, ik, smiles, struct_mass, adduct, mode, ingest_lib`), `ADDUCT_DELTA`.
- Produces:
  - `modified_cosine(mz_a, it_a, prec_a, mz_b, it_b, prec_b, tol=0.01) -> (float, int)` — emparejamiento greedy uno a uno sobre pares directos (`|Δmz| ≤ tol`) y desplazados (`|mz_a − (mz_b + prec_a − prec_b)| ≤ tol`); misma normalización que `cosine`.
  - `binned_vector(mz, it, precursor_mz) -> np.ndarray[(1800,)] float32` con los bins de Global Constraints.
  - `AnalogIndex.build(lib: SpectralLibrary, exclude_libs=('enveda-np-examples',), workers=16) -> AnalogIndex` — un vector consenso (media de `binned_vector`, renormalizado) por `(ik, mode)`; filas con aducto fuera de `ADDUCT_DELTA` o de `exclude_libs` no entran. Atributos: `vec (n,1800) float16`, `keys: DataFrame[ik, smiles, mode]`, y `rows_by_key` (filas de librería por clave, sin las excluidas).
  - `AnalogIndex.save(path)` / `AnalogIndex.load(path, mmap=True)` — `vec.npy`, `keys.parquet`, `rows.npy` + `rows_ptr.npy` (CSR).
  - `AnalogIndex.query(spectra: list[tuple[mz, it, precursor_mz]], mode: str, lib: SpectralLibrary, exclude_ik=None, top_n=200, k=10, min_matched=4, min_mcos=0.5) -> DataFrame[ik, smiles, mcos, matched]` — preselecciona `top_n` claves del modo por producto punto (máximo sobre los espectros de la consulta), luego modified cosine exacto contra las filas de librería de cada clave (máximo por clave), filtra y devuelve los `k` mejores ordenados por `mcos`. Sin espectros o sin vecinos → DataFrame vacío con esas columnas.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_spectra.py
def test_modified_cosine_matches_shifted_analog():
    a = (np.array([100., 150., 200.]), np.array([1., 1., 1.]) / np.sqrt(3), 300.0)
    b = (np.array([100., 164., 214.]), np.array([1., 1., 1.]) / np.sqrt(3), 314.0)   # +CH2 en el precursor
    assert cosine(a[0], a[1], b[0], b[1])[0] < 0.5
    assert modified_cosine(*a, *b)[0] == pytest.approx(1.0) and modified_cosine(*a, *b)[1] == 3

# tests/test_analogs.py
def test_query_finds_structure_and_respects_exclusion(tiny_library, tiny_query_caffeine): 
    idx = AnalogIndex.build(tiny_library, exclude_libs=(), workers=1)
    spectra = [(m, w, 195.087652) for m, w in tiny_query_caffeine]
    hits = idx.query(spectra, 'positive', tiny_library, min_matched=3)
    assert hits.ik.iat[0] == identity(CAFFEINE)
    hits = idx.query(spectra, 'positive', tiny_library, exclude_ik={identity(CAFFEINE)}, min_matched=3)
    assert identity(CAFFEINE) not in set(hits.ik)

def test_build_skips_excluded_libs_and_unknown_adducts(tiny_library):
    idx = AnalogIndex.build(tiny_library, workers=1)   # default excluye enveda-np-examples
    rows = ...  # todas las filas de rows_by_key
    assert not (tiny_library.meta.ingest_lib.iloc[rows] == 'enveda-np-examples').any()
    # una fila con aducto '[M+X]+' añadida al fixture no aparece en rows

def test_save_load_roundtrip(tmp_path, tiny_library): ...
def test_query_without_spectra_returns_empty_frame(tiny_library): ...
```

- [ ] **Step 2:** Ejecutar `tests/test_spectra.py tests/test_analogs.py` → FAIL.
- [ ] **Step 3:** Implementar `modified_cosine` como un `@numba.njit` hermano de `_greedy_cosine` (concatenar pares directos y desplazados antes del orden por peso); `AnalogIndex` en `casmi/analogs.py`. El precursor de una fila de librería es `struct_mass + ADDUCT_DELTA[adduct]`.
- [ ] **Step 4:** Ejecutar → PASS.
- [ ] **Step 5: Commit** `feat: modified cosine and consensus AnalogIndex`

---

### Task 7: `analog_score` y su uso en el ranker

**Files:**
- Modify: `casmi/analogs.py`, `casmi/ranker.py`
- Test: `tests/test_analogs.py`, `tests/test_ranker.py`

**Interfaces:**
- Consumes: `morgan_packed`, `tanimoto_matrix` (Task 2); `AnalogIndex.query` (Task 6); `RankWeights` (Task 5).
- Produces:
  - `analog_score(cand_fps: (n,32), neigh_fps: (k,32), neigh_mcos: (k,)) -> np.ndarray[(n,)] float32` = `Σ_k mcos_k²·T(c, n_k) / Σ_k mcos_k²`; `k == 0` → ceros.
  - En `rank_molecule`, si `analogs is not None and weights.analog != 0`: consulta por modo de ionización (como `library_hits`), une vecinos (máximo `mcos` por `ik`), excluye `exclude_lib_ik`, calcula `morgan_packed` del pool (+ `only_lib`) y suma `weights.analog·analog_score`.

- [ ] **Step 1: Write the failing tests**

```python
def test_analog_score_weights_by_mcos():
    fp = morgan_packed([CAFFEINE, THEOBROMINE, GLUCOSE])
    s = analog_score(fp, fp[[1]], np.array([0.9]))
    assert s[1] == pytest.approx(1.0) and s[0] > s[2]

def test_analog_score_without_neighbours_is_zero():
    assert not analog_score(morgan_packed([CAFFEINE]), np.zeros((0, 32), np.uint64), np.zeros(0)).any()

def test_analog_weight_promotes_analog_of_neighbour(tmp_path, caffeine_group):
    # fixture propio: librería con UN espectro de teobromina = fragmentos de la cafeína − 14.01565 (CH2),
    # precursor 181.072002, y ninguno de cafeína (vecino por modified cosine = 1.0, 5 picos);
    # pool = tiny_pool_frame() con ISOCAFFEINE n_sid = n_pmid = 10**6.
    # weights pop=1,coconut=0,lib=2,analog=0 → ISOCAFFEINE primero; analog=50 → CAFFEINE primero

def test_no_neighbours_leaves_order_unchanged(...):
    # espectro sin picos coincidentes: misma salida con analog=0 y analog=5
```

- [ ] **Step 2:** Ejecutar → FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Ejecutar la suite completa (`sbatch jobs/casmi_tests.slurm`) → PASS.
- [ ] **Step 5: Commit** `feat: analog-propagation score as a ranker feature`

---

### Task 8: Scripts de build, diagnóstico y validación

**Files:**
- Create: `scripts/build_analogs.py`, `casmi/diagnostics.py`, `scripts/diagnose_pool.py`
- Modify: `scripts/run_validation.py`
- Test: `tests/test_diagnostics.py`

**Interfaces:**
- Consumes: Tasks 2–7.
- Produces:
  - `scripts/build_analogs.py --library DIR --out DIR [--keep-np-examples] --workers N` → `DIR/vec.npy, keys.parquet, rows.npy, rows_ptr.npy` y `DIR/fps.npy` + `DIR/fps_ik.parquet` (fingerprints de todas las identidades de la librería, para la Task 3). Default de validación: `data/artifacts/analogs_val`; Kaggle: `data/artifacts/analogs` con `--keep-np-examples`.
  - `pool_stats(group, idx, truth_smiles, exclude_ik14=None) -> dict(n_pool, n_same_formula, truth_in_pool, random_mrr)` en `casmi/diagnostics.py`; `random_mrr = Σ_{r=1}^{min(n,25)} (1/r) / n` sobre `n = n_same_formula` (0 si la verdad no está).
  - `analog_oracle(group, analogs, lib, truth_smiles, exclude_lib_ik) -> dict(max_tanimoto, n_neighbours)` en `casmi/diagnostics.py` (E3).
  - `scripts/diagnose_pool.py --holdout DIR --candidates P --analogs DIR --tag T` → `reports/diagnose_<fecha>_<tag>.json` con, por clase: medianas y cuartiles de `n_pool`, `n_same_formula`, `truth_in_pool`, media de `random_mrr`; histograma de `max_tanimoto` en bins (≥0.85, 0.7–0.85, 0.5–0.7, <0.5); y E4: fracción de identidades 2b (`cls == 4`) con `in_coconut` en el pool.
  - `scripts/run_validation.py`: `--holdouts DIR [DIR ...]` (default `data/artifacts/holdout`), `--weights STR [STR ...]` (strings de `RankWeights.parse`, default `pop=1,coconut=1,lib=2,analog=0`), `--analogs DIR` opcional, `--tau` una sola cifra (default 0.8). Pasa `exclude_lib_ik=h.exclude_lib_ik.get(m)` a `rank_molecule`. Para cada pesos × holdout guarda `evaluate` sin `rr`; agrega media ± desviación entre holdouts; y `paired_bootstrap` de cada configuración contra la primera de `--weights` (concatenando las `rr` de todos los holdouts con prefijo de semilla). Escribe `reports/validation_<fecha>_<tag>.json`.

- [ ] **Step 1: Write the failing tests** (`tests/test_diagnostics.py`)

```python
def test_pool_stats_counts_isomers_and_random_mrr(tiny_index, caffeine_group):
    s = pool_stats(caffeine_group, tiny_index, CAFFEINE)
    assert s['truth_in_pool'] and s['n_same_formula'] == 2
    assert s['random_mrr'] == pytest.approx((1 + 1 / 2) / 2)

def test_pool_stats_truth_hidden(tiny_index, caffeine_group):
    s = pool_stats(caffeine_group, tiny_index, CAFFEINE, exclude_ik14={'RYYVLZVUVIJVGH'})
    assert not s['truth_in_pool'] and s['random_mrr'] == 0.0
```

- [ ] **Step 2:** Ejecutar → FAIL.
- [ ] **Step 3:** Implementar `casmi/diagnostics.py` y los tres scripts (los scripts no llevan tests propios; se ejercitan en la Task 9).
- [ ] **Step 4:** Ejecutar la suite completa → PASS.
- [ ] **Step 5: Commit** `feat: analog build, pool diagnostics (E1-E4) and multi-holdout validation with bootstrap`

---

### Task 9: Job de la fase, corrida y decisión

**Files:**
- Create: `jobs/casmi_phase15.slurm`
- Modify: `kaggle/inference/infer.py`, `scripts/stage_kaggle_assets.sh`, `reports/fase1_ledger.md` (sección nueva "Fase 1.5")

**Interfaces:**
- Consumes: todo lo anterior.
- Produces:
  - `jobs/casmi_phase15.slurm` (32 CPU, 96G, 6 h, `POOL=reduced|full` como en `casmi_phase1.slurm`, artefactos en `$SCR` y luego `mv`, reportes en `$ROOT/runs/$SLURM_JOB_ID`): (1) `build_analogs.py` val y kaggle si faltan; (2) cinco holdouts v2 `data/artifacts/holdout_v2_s{0..4}` con `--n-c2b 200 --c3-neighbour-tanimoto 0.7 --fps data/artifacts/analogs_val`; (3) `diagnose_pool.py` sobre `s0`; (4) `run_validation.py --holdouts …s0..s4 --analogs data/artifacts/analogs_val --weights` con la grilla: `pop=1,coconut=1,lib=2,analog=0` (Fase 1), `pop=1,coconut=0,lib=2,analog=0` (honesta), y `pop=1,coconut=0,lib=2,analog={1,3,10}`; (5) timing de `infer.py --local` con análogos sobre el test visible, 4 workers.
  - `infer.py`: flags `--weights` (default = el elegido en el Step 4, escrito como constante `DEFAULT_WEIGHTS`) y carga de `analogs/` si existe en los assets (`materialize(assets, 'analogs')`); sin `analogs/` funciona como antes.

- [ ] **Step 1:** Escribir el job y los cambios de `infer.py`/`stage_kaggle_assets.sh`; `check_slurm.py` + `sbatch --test-only` → OK; suite completa por `casmi_tests.slurm` → PASS. Commit `jobs: phase-1.5 pipeline; infer loads analog index`.
- [ ] **Step 2:** `POOL=reduced sbatch jobs/casmi_phase15.slurm`. Expected en el log: holdouts con `per_class` {1: 245, 2: 200, 3: 200, 4: 200} (± lo que permita la elegibilidad), reportes `diagnose_*` y `validation_*` escritos, timing visible < 30 min.
- [ ] **Step 3:** Leer los reportes y anotar en el ledger, con media ± sd entre semillas: c1, c2, c2b, c3, `mrr_lb_est`, recall25 por clase, E1–E4 y el bootstrap de cada configuración contra la honesta.
- [ ] **Step 4: Decisión (criterio de salida de Global Constraints).**
  - Si `analog=w*` cumple c2b ≥ honesta + 0.08 con `lo > 0` y c1 no baja > 0.005 → `DEFAULT_WEIGHTS` = esa configuración; si no, `DEFAULT_WEIGHTS` = la honesta y se anota por qué (con el histograma E3: si < 30% de las consultas 2b tienen `max_tanimoto ≥ 0.7`, el techo es bajo y se pasa directo al encoder de la Fase 2).
  - `coconut` queda en 0 salvo que la configuración con `coconut=1` gane también en c2b (donde la verdad no está garantizada en COCONUT).
- [ ] **Step 5:** Si existe el pool completo, repetir con `POOL=full` y anotarlo. Commit `report: phase-1.5 harness v2 and analog propagation (job <id>)`.
- [ ] **Step 6:** Submission al LB **solo con confirmación explícita del usuario** (staging en el laptop: `scripts/stage_kaggle_assets.sh` + `kaggle datasets version`); registrar en `reports/lb_log.md`.
