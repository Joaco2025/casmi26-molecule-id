# Fase 1 — Fundaciones reproducibles · Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Un pipeline propio y 100% reproducible que produce una submission válida para CASMI 2026: búsqueda en librería espectral (Clase 1) + recuperación por masa en PubChem∪COCONUT con prior de popularidad propio (Clase 2), evaluado con un arnés local de tres escenarios y empaquetado como notebook de inferencia en Kaggle.

**Architecture:** Paquete Python `casmi/` con módulos pequeños (métrica, química, espectros, datos, librería, candidatos, ranker, validación). Scripts en `scripts/` construyen los artefactos (librería de referencia en `.npy`, pool de candidatos en parquet ordenado por masa) desde datos públicos descargados por scripts. Los artefactos y el código se suben como dataset de Kaggle y un kernel script CPU (internet off) genera `submission.csv`.

**Tech Stack:** Python 3.12 (`.venv` con uv), numpy, pandas, pyarrow, duckdb (joins out-of-core de PubChem), numba (coseno con emparejamiento greedy), rdkit==2026.3.3 (pin de la métrica), pytest, Kaggle CLI 2.2.5.

**Spec:** `docs/superpowers/specs/2026-11-19-ruta3-hibrida-design.md`

## Global Constraints

- RDKit exactamente `rdkit==2026.3.3` (la métrica canonicaliza con esa versión; `rdkit.__version__ == '2026.03.3'`).
- Clave de identidad = InChIKey14 tras `Chem.RemoveStereochemistry` + `rdMolStandardize.TautomerEnumerator().Canonicalize` (copiado de la métrica oficial `metric/casmi-mean-reciprocal-rank`).
- Submission: columnas `molecule_id,smiles`; cada `molecule_id` del test exactamente una vez, en el orden de `sample_submission.csv`; 1–25 SMILES no vacíos separados por `;`; sin duplicados por clave de identidad.
- Kaggle: internet off, ≤ 9 h, archivo `/kaggle/working/submission.csv`. Fase 1 corre en CPU (no gasta cuota GPU).
- Reproducibilidad: todo artefacto lo genera un script del repo desde datos públicos; cada descarga se registra en `data/external/SOURCES.md` (URL, fecha UTC, tamaño, sha256). Ningún dataset de otro participante se usa como input. NIST prohibido.
- Local: pico de RAM < 10 GB por script (máquina de 14 GB, sin GPU); disco libre ≈ 23 GB → archivos grandes de PubChem se procesan en streaming y no se guardan crudos (`CID-InChI-Key.gz` 7.4 GB, `CID-SID.gz` 2.0 GB).
- Datos de la competencia (CC BY-NC 4.0) nunca se commitean: `data/` va en `.gitignore`.
- Licencia del código: MIT.
- Corrección de datos: restar `0.00054858` Da a `precursor_mz` y `ms2_mzs` de las filas de train con `ingest_lib == 'enveda-180'` e `ionization_mode == 'positive'`.
- Aductos del test y su delta (neutral `M = precursor_mz − delta`, z = 1):

| aducto | delta (Da) |
|---|---|
| `[M+H]+` | +1.007276 |
| `[M+NH4]+` | +18.033826 |
| `[M-H2O+H]+` | −17.003288 |
| `[M-2H2O+H]+` | −35.013853 |
| `[M+Na]+` | +22.989221 |
| `[M+K]+` | +38.963158 |
| `[M-H]-` | −1.007276 |
| `[M-H2O-H]-` | −19.017841 |
| `[M+CH2O2-H]-` | +44.998203 |
| `[M+Cl]-` | +34.969401 |

## Review Focus

1. **Molécula sin candidatos en 10 ppm** (masa rara, aducto mal asignado) → debe devolver igualmente ≥ 1 SMILES: ventanas 10 → 20 → 50 ppm y, si aún no hay nada, los 25 candidatos más cercanos en masa. Una fila vacía invalida toda la submission. Test en Task 7.
2. **SMILES del pool que RDKit no parsea** → se descarta ese candidato sin romper la molécula; la deduplicación final usa la clave de la métrica. Test en Task 7.
3. **Espectro que queda sin picos tras la limpieza** → se ignora en el coseno; una molécula sin espectros útiles cae al prior de popularidad. Test en Task 3 y Task 7.
4. **Memoria en Kaggle** (~29 GB RAM, pool de ~100 M filas) → el índice carga solo la columna de masa y lee filas por row-group; el inferidor procesa 400 moléculas sin cargar el pool entero. Test de tiempo en Task 9.
5. **Orden e identidad de filas de la submission** → mismo orden y conjunto que `sample_submission.csv`, sin duplicados. Test en Task 9.

---

## File Structure

```
pyproject.toml                 # paquete casmi, deps, pytest config
.gitignore                     # data/, research/notebooks/, research/github/, research/forum/, .venv/
casmi/__init__.py
casmi/metric.py                # identidad y MRR@25 (port de la métrica oficial)
casmi/chem.py                  # masa monoisotópica por fórmula, tabla de aductos, masa neutra
casmi/spectra.py               # limpieza de picos, coseno greedy (numba)
casmi/data.py                  # lectura en streaming de train/test parquet + corrección enveda-180
casmi/library.py               # SpectralLibrary: build/save/load/query
casmi/candidates.py            # CandidateIndex sobre candidates.parquet (consulta por masa)
casmi/ranker.py                # rank_molecule: fusión librería + prior → ≤ 25 SMILES
casmi/validation.py            # arnés de 3 escenarios + evaluación por clase
casmi/submit.py                # make_submission(test_df, ...) -> DataFrame
scripts/download_competition.sh
scripts/download_external.sh   # PubChem Extras (streaming) + COCONUT → data/external
scripts/build_library.py       # data/train.parquet → data/artifacts/library/
scripts/build_candidates.py    # data/external + train → data/artifacts/candidates.parquet
scripts/build_holdout.py       # → data/artifacts/holdout/
scripts/run_validation.py      # imprime MRR por clase, escribe reports/validation_<fecha>.json
kaggle/assets/dataset-metadata.json
kaggle/inference/kernel-metadata.json
kaggle/inference/infer.py
tests/conftest.py              # fixtures sintéticas: mini train/test parquet, mini pool
tests/test_metric.py  tests/test_chem.py  tests/test_spectra.py  tests/test_library.py
tests/test_candidates.py  tests/test_ranker.py  tests/test_validation.py  tests/test_submit.py
data/external/SOURCES.md       # (ignorado por git salvo este archivo: excepción en .gitignore)
```

---

### Task 1: Repo, entorno y métrica

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `casmi/__init__.py`, `casmi/metric.py`, `tests/test_metric.py`

**Interfaces:**
- Produces: `identity(smiles: str) -> str | None` (InChIKey14 de la métrica); `std_ik14(smiles: str) -> str | None` (`Chem.MolToInchiKey(mol)[:14]` sin quitar estereo ni canonicalizar tautómeros: es la clave estándar que traen PubChem, COCONUT y la columna `inchikey14` de train, y con la que se indexa el pool); `mrr_at_k(ranked: dict[str, list[str]], truth: dict[str, str], k: int = 25) -> float` (`ranked`: molecule_id → SMILES en orden; `truth`: molecule_id → SMILES correcto; moléculas ausentes en `ranked` cuentan 0).

- [ ] **Step 1:** `git init`; `.gitignore` con `.venv/ data/ !data/external/SOURCES.md research/notebooks/ research/github/ research/forum/ __pycache__/ *.npy *.parquet reports/*.parquet`. Instalar deps: `uv pip install --python .venv/bin/python numpy pandas pyarrow duckdb numba rdkit==2026.3.3 pytest`.
- [ ] **Step 2: Write the failing tests** en `tests/test_metric.py`:

```python
from casmi.metric import identity, std_ik14, mrr_at_k

def test_identity_ignores_stereo():  # ejemplo del overview
    a = identity('OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O')
    b = identity('OCC1OC(O)C(O)C(O)C1O')
    assert a == b == 'WQZGKKKJIJFFOK'

def test_identity_bad_smiles_is_none():
    assert identity('not_a_smiles(') is None
    assert identity(None) is None

def test_std_ik14_caffeine():
    assert std_ik14('CN1C=NC2=C1C(=O)N(C)C(=O)N2C') == 'RYYVLZVUVIJVGH'

def test_mrr_first_hit_only():
    truth = {'m1': 'CCO', 'm2': 'c1ccccc1', 'm3': 'CC(=O)O'}
    ranked = {'m1': ['CCO', 'OCC'], 'm2': ['CCO', 'c1ccccc1'], 'm3': ['CCN']}
    assert abs(mrr_at_k(ranked, truth) - (1 + 0.5 + 0) / 3) < 1e-9

def test_mrr_respects_k():
    truth = {'m1': 'CCO'}
    assert mrr_at_k({'m1': ['C'] * 25 + ['CCO']}, truth) == 0.0
```

- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_metric.py -v` → FAIL (`ModuleNotFoundError: casmi`).
- [ ] **Step 4:** Implementar `casmi/metric.py`: `identity` es `canonicalize_smiles_to_ik14` de `research/metric/` (mismo orden: MolFromSmiles → RemoveStereochemistry → TautomerEnumerator.Canonicalize → MolToInchiKey[:14]; captura `ValueError, RuntimeError, TypeError`), con `functools.lru_cache(maxsize=1_000_000)` y `RDLogger.DisableLog('rdApp.*')`. `mrr_at_k` trunca a `k`, compara claves, primera coincidencia.
- [ ] **Step 5:** Run `.venv/bin/pytest tests/test_metric.py -v` → 4 PASS.
- [ ] **Step 6: Commit** `git add pyproject.toml .gitignore casmi tests && git commit -m "feat: project scaffold and official-metric identity/MRR"`

### Task 2: Química — masas y aductos

**Files:**
- Create: `casmi/chem.py`, `tests/test_chem.py`

**Interfaces:**
- Produces: `ADDUCT_DELTA: dict[str, float]` (los 10 de Global Constraints); `formula_mass(formula: str) -> float | None` (monoisotópica; None si hay un elemento fuera de la tabla o carga en la fórmula); `neutral_mass(precursor_mz: float, adduct: str) -> float | None` (None si el aducto no está en la tabla); `ppm(a: float, b: float) -> float` = `(a − b) / b · 1e6`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from casmi.chem import ADDUCT_DELTA, formula_mass, neutral_mass, ppm

def test_formula_mass_caffeine():
    assert formula_mass('C8H10N4O2') == pytest.approx(194.080376, abs=1e-6)

def test_formula_mass_unknown_element():
    assert formula_mass('C6H6Xx') is None

@pytest.mark.parametrize('adduct,mz', [('[M+H]+', 195.087652), ('[M+Na]+', 217.069597),
                                       ('[M-H]-', 193.073100), ('[M+Cl]-', 229.049777),
                                       ('[M+CH2O2-H]-', 239.078579)])
def test_neutral_mass_roundtrip_caffeine(adduct, mz):
    assert neutral_mass(mz, adduct) == pytest.approx(194.080376, abs=2e-6)

def test_all_ten_test_adducts_present():
    assert len(ADDUCT_DELTA) == 10 and ADDUCT_DELTA['[M-2H2O+H]+'] == pytest.approx(-35.013853, abs=1e-6)

def test_unknown_adduct_is_none():
    assert neutral_mass(300.0, '[M+Li]+') is None

def test_ppm():
    assert ppm(100.001, 100.0) == pytest.approx(10.0)
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_chem.py -v` → FAIL.
- [ ] **Step 3:** Implementar `casmi/chem.py`. Masas monoisotópicas: H 1.00782503207, C 12.0, N 14.0030740048, O 15.99491461956, P 30.97376163, S 31.97207100, F 18.99840322, Cl 34.96885268, Br 78.9183371, I 126.904473, Si 27.9769265325, B 11.0093054, Se 79.9165213, Na 22.9897692809, K 38.96370668. Parser con regex `([A-Z][a-z]?)(\d*)`; rechaza fórmulas con `+`, `-` o `.`. `ADDUCT_DELTA` con los valores de la tabla global.
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_chem.py -v` → PASS.
- [ ] **Step 5: Commit** `git commit -am "feat: monoisotopic masses and adduct table"` (añadir los archivos nuevos con `git add`).

### Task 3: Espectros — limpieza y coseno

**Files:**
- Create: `casmi/spectra.py`, `tests/test_spectra.py`

**Interfaces:**
- Produces: `clean_peaks(mz: np.ndarray, it: np.ndarray, precursor_mz: float, top_n: int = 64, min_rel: float = 0.01) -> tuple[np.ndarray, np.ndarray]` (float32; quita picos > precursor+2 Da y < `min_rel`·máx; conserva los `top_n` más intensos; ordena por m/z; intensidad → sqrt y norma L2 = 1; arrays vacíos si no queda nada); `cosine(mz_a, it_a, mz_b, it_b, tol: float = 0.01) -> tuple[float, int]` (coseno con emparejamiento greedy uno-a-uno por producto de intensidades descendente; devuelve (score, n_matched); entradas ya limpias).

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pytest
from casmi.spectra import clean_peaks, cosine

def test_clean_drops_above_precursor_and_noise():
    mz = np.array([50., 100., 150., 210.]); it = np.array([0.005, 1.0, 0.5, 0.9])
    m, i = clean_peaks(mz, it, precursor_mz=200.0)
    assert m.tolist() == [100., 150.] and np.isclose(np.linalg.norm(i), 1.0)

def test_clean_empty_when_nothing_left():
    m, i = clean_peaks(np.array([300.]), np.array([1.]), precursor_mz=200.0)
    assert m.size == 0 and i.size == 0

def test_cosine_identical_is_one():
    m, i = clean_peaks(np.array([80., 120., 160.]), np.array([0.2, 1.0, 0.6]), 200.0)
    s, n = cosine(m, i, m, i)
    assert s == pytest.approx(1.0) and n == 3

def test_cosine_tolerance_and_one_to_one():
    a = (np.array([100.000], np.float32), np.array([1.0], np.float32))
    b = (np.array([99.995, 100.004], np.float32), np.array([0.6, 0.8], np.float32))
    s, n = cosine(*a, *b)
    assert n == 1 and s == pytest.approx(0.8, abs=1e-6)

def test_cosine_empty_is_zero():
    e = np.array([], np.float32)
    assert cosine(e, e, e, e) == (0.0, 0)
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_spectra.py -v` → FAIL.
- [ ] **Step 3:** Implementar. `cosine` con un núcleo `@numba.njit` que enumera pares dentro de `tol` mediante dos punteros sobre los m/z ordenados, los ordena por producto descendente y asigna greedy sin reutilizar picos.
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_spectra.py -v` → PASS.
- [ ] **Step 5: Commit** `git add casmi/spectra.py tests/test_spectra.py && git commit -m "feat: peak cleaning and greedy cosine"`

### Task 4: Datos y librería de referencia

**Files:**
- Create: `scripts/download_competition.sh`, `casmi/data.py`, `casmi/library.py`, `scripts/build_library.py`, `tests/conftest.py`, `tests/test_library.py`

**Interfaces:**
- Consumes: `clean_peaks`, `cosine` (Task 3); `formula_mass`, `neutral_mass` (Task 2); `identity` (Task 1).
- Produces:
  - `iter_spectra(path: str, columns: list[str], batch_rows: int = 50_000) -> Iterator[pd.DataFrame]` (pyarrow por lotes; aplica la corrección enveda-180 si están las columnas `ingest_lib` e `ionization_mode`).
  - `class SpectralLibrary` con atributos públicos `mz`, `it` (np.ndarray float32 [N, top_n]), `npk` (int16 [N]) y `meta` (pd.DataFrame); métodos `build(batches: Iterable[pd.DataFrame], top_n: int = 64) -> SpectralLibrary` (classmethod); `save(dir: str)` / `load(dir: str)` (classmethod) con `mz.npy`, `it.npy` (float32 [N, top_n], relleno 0), `npk.npy` (int16), `meta.parquet` (`row, ik, smiles, formula, struct_mass, adduct, mode, ingest_lib`, ordenado por `struct_mass`); `query(spectra: list[tuple[np.ndarray, np.ndarray]], mass: float, mode: str, ppm_tol: float = 10.0, exclude_rows: np.ndarray | None = None, min_matched: int = 3) -> pd.DataFrame` con columnas `ik, smiles, lib_cos, lib_matched` (una fila por estructura: máximo coseno sobre pares consulta×referencia; solo referencias del mismo `mode` con `|ppm(struct_mass, mass)| ≤ ppm_tol`).
  - `ik` = `identity(normalized_smiles)` calculada una vez por SMILES único (multiprocessing, 16 procesos).

- [ ] **Step 1:** `scripts/download_competition.sh`: `kaggle competitions download enveda-CASMI26-molecule-id-mass-spectra -p data/ && unzip -n data/*.zip -d data/`; añade una fila (URL, fecha UTC, tamaño, sha256 de cada archivo) a `data/external/SOURCES.md`. Ejecutar y confirmar que `data/train.parquet` (3.03 GB) y `data/test.parquet` existen.
- [ ] **Step 2: Write the failing tests** — `conftest.py` crea un `train.parquet` sintético de 6 espectros (3 estructuras: cafeína `CN1C=NC2=C1C(=O)N(C)C(=O)N2C`, teobromina, glucosa; columnas del esquema real incluyendo `ingest_lib`, `ionization_mode`, `molecular_formula`, `normalized_smiles`), uno de ellos `enveda-180` positivo.

```python
def test_enveda_offset_applied(tiny_train):
    df = pd.concat(iter_spectra(tiny_train, ['ingest_lib','ionization_mode','precursor_mz','ms2_mzs']))
    row = df[df.ingest_lib == 'enveda-180'].iloc[0]
    assert row.precursor_mz == pytest.approx(TINY_ENVEDA_RAW_PRECURSOR - 0.00054858)

def test_library_finds_itself(tiny_library, tiny_query_caffeine):
    hits = tiny_library.query(tiny_query_caffeine, mass=194.080376, mode='positive')
    assert hits.iloc[0].ik == identity('CN1C=NC2=C1C(=O)N(C)C(=O)N2C') and hits.iloc[0].lib_cos > 0.99

def test_library_mass_window_and_exclusion(tiny_library, tiny_query_caffeine):
    assert tiny_library.query(tiny_query_caffeine, mass=180.063388, mode='positive').empty
    rows = tiny_library.meta.row[tiny_library.meta.ik == identity('CN1C=NC2=C1C(=O)N(C)C(=O)N2C')].to_numpy()
    assert tiny_library.query(tiny_query_caffeine, 194.080376, 'positive', exclude_rows=rows).empty

def test_library_save_load_roundtrip(tiny_library, tmp_path):
    tiny_library.save(tmp_path); lib2 = SpectralLibrary.load(tmp_path)
    assert (lib2.mz == tiny_library.mz).all() and lib2.meta.equals(tiny_library.meta)
```

- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_library.py -v` → FAIL.
- [ ] **Step 4:** Implementar `data.py`, `library.py`. `struct_mass = formula_mass(molecular_formula)`; filas con fórmula o masa nula se descartan. `query` usa `np.searchsorted` sobre `struct_mass` ordenado.
- [ ] **Step 5:** Run `.venv/bin/pytest tests/test_library.py -v` → PASS.
- [ ] **Step 6:** `scripts/build_library.py --train data/train.parquet --out data/artifacts/library` sobre los datos reales; registrar tiempo y RAM con `/usr/bin/time -v`. Esperado: ~2.5 M filas, < 10 GB de RAM pico, `mz.npy` ≈ 0.64 GB.
- [ ] **Step 7: Commit** `git add casmi scripts tests && git commit -m "feat: streaming train loader and spectral library"`

### Task 5: Pool de candidatos PubChem ∪ COCONUT ∪ train

**Files:**
- Create: `scripts/download_external.sh`, `scripts/build_candidates.py`, `casmi/candidates.py`, `tests/test_candidates.py`

**Interfaces:**
- Consumes: `formula_mass` (Task 2), `iter_spectra` (Task 4).
- Produces: `data/artifacts/candidates.parquet` ordenado por `mono_mass`, row groups de 1 M filas, columnas `smiles: str, ik14: str` (bloque 1 del InChIKey de la fuente: aproximación barata; la clave exacta de la métrica se aplica al deduplicar la salida), `formula: str, mono_mass: float64, n_sid: int32, n_pmid: int32, in_coconut: bool, in_train: bool, pop: float32` con `pop = ln(1+n_sid) + ln(1+n_pmid)`. `class CandidateIndex(path)` con `query(mass: float, ppm_tol: float, exclude_ik14: set[str] | None = None) -> pd.DataFrame` y `nearest(mass: float, n: int) -> pd.DataFrame`; carga solo `mono_mass` en memoria (`np.float64`) y lee las filas pedidas por row group.

- [ ] **Step 1:** `scripts/download_external.sh` (registra cada fuente en `SOURCES.md`):
  - Guardar `CID-Mass.gz` (1.39 GB), `CID-SMILES.gz` (1.49 GB) y `CID-PMID.gz` (0.33 GB) de `https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/`.
  - En streaming, sin guardar el crudo: `curl -s .../CID-InChI-Key.gz | zcat | cut -f1,3 | gzip > data/external/cid_ik.tsv.gz` y `curl -s .../CID-SID.gz | zcat | cut -f1 | uniq -c | awk '{print $2"\t"$1}' | gzip > data/external/cid_nsid.tsv.gz`.
  - COCONUT: export CSV *lite* más reciente de `https://coconut.naturalproducts.net/download`, con la URL exacta y la fecha en `SOURCES.md`.
- [ ] **Step 2: Write the failing tests** con un pool sintético de 6 filas escrito por un fixture usando la misma función de escritura que el script (`write_candidates(df, path, row_group_size)`):

```python
def test_query_window(tiny_pool):
    idx = CandidateIndex(tiny_pool)
    got = idx.query(194.080376, ppm_tol=10)
    assert set(got.ik14) == {'RYYVLZVUVIJVGH', 'ISOMER_OF_CAFF'}

def test_query_exclusion(tiny_pool):
    got = CandidateIndex(tiny_pool).query(194.080376, 10, exclude_ik14={'RYYVLZVUVIJVGH'})
    assert set(got.ik14) == {'ISOMER_OF_CAFF'}

def test_nearest_when_window_empty(tiny_pool):
    idx = CandidateIndex(tiny_pool)
    assert idx.query(500.0, 10).empty and len(idx.nearest(500.0, n=3)) == 3

def test_pop_formula(tiny_pool):
    row = CandidateIndex(tiny_pool).query(194.080376, 10).set_index('ik14').loc['RYYVLZVUVIJVGH']
    assert row['pop'] == pytest.approx(np.log1p(row.n_sid) + np.log1p(row.n_pmid), rel=1e-6)
```

- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_candidates.py -v` → FAIL.
- [ ] **Step 4:** Implementar `casmi/candidates.py` y `scripts/build_candidates.py`. El script usa duckdb con `SET memory_limit='8GB'` y `temp_directory='data/tmp'`. Filtros PubChem: `150 ≤ mono_mass ≤ 1200`, fórmula sin `+`, `-` ni `.` y solo elementos de la tabla de Task 2. `n_pmid = count(DISTINCT pmid)`. Unión con COCONUT (masa por `formula_mass`, `in_coconut = true`) y con las estructuras de train (`in_train = true`), deduplicando por `ik14` y conservando los máximos de `n_sid`/`n_pmid` y el OR de los flags. Salida ordenada por `mono_mass`.
- [ ] **Step 5:** Run `.venv/bin/pytest tests/test_candidates.py -v` → PASS.
- [ ] **Step 6:** Correr el script con datos reales. Esperado: ~80–110 M filas, archivo de 4–7 GB, `in_coconut.sum()` ≈ 0.4–0.7 M. Verificar que cafeína (`RYYVLZVUVIJVGH`) aparece con `n_pmid > 1000`.
- [ ] **Step 7: Commit** `git add casmi scripts tests data/external/SOURCES.md && git commit -m "feat: reproducible PubChem+COCONUT candidate pool with popularity prior"`

### Task 6: Arnés de validación de tres escenarios

**Files:**
- Create: `casmi/validation.py`, `scripts/build_holdout.py`, `tests/test_validation.py`

**Interfaces:**
- Consumes: `SpectralLibrary.meta` (Task 4), `mrr_at_k` (Task 1).
- Produces: `build_holdout(meta: pd.DataFrame, train_path: str, np_iks: set[str], n_per_class: int = 200, seed: int = 0) -> Holdout`, donde `Holdout` es un dataclass con:
  - `queries: pd.DataFrame` en el esquema del test más `molecule_id`, `cls` (1, 2, 3) y `truth_smiles`;
  - `exclude_rows: dict[str, np.ndarray]` (molecule_id → filas de la librería ocultas);
  - `exclude_ik14: dict[str, set[str]]` (molecule_id → `std_ik14` de la verdad, para filtrar el pool; solo Clase 3);
  - `exclude_ident: dict[str, set[str]]` (molecule_id → `identity` de la verdad; solo Clase 3). El ranker la usa como filtro final, así un tautómero de la verdad con otro InChIKey estándar en PubChem tampoco se cuela.

  Además `evaluate(ranked: dict[str, list[str]], holdout: Holdout) -> dict` devuelve `{'mrr_c1', 'mrr_c2', 'mrr_c3', 'mrr_mean', 'n'}`.
- Escenarios:
  - **Clase 1:** las 250 estructuras de `enveda-np-examples`. Las consultas son sus espectros de esa librería, con hasta 3 por molécula, priorizando aductos distintos. Se ocultan solo esas filas; los espectros de otras librerías se quedan.
  - **Clase 2:** `n_per_class` estructuras de producto natural (`ik ∈ np_iks`, es decir `in_coconut`) que no están en enveda-np-examples. Cada una necesita al menos un espectro con uno de los 10 aductos y una masa de 157 a 1159 Da. Se usan hasta 3 espectros por molécula y se ocultan **todas** sus filas de la librería.
  - **Clase 3:** igual que la Clase 2, con un muestreo disjunto. Además se oculta la verdad del pool (por `std_ik14`) y de la salida del ranker (por `identity`).

- [ ] **Step 1: Write the failing tests** (fixture: `meta` sintético con 30 estructuras, 5 de ellas en "enveda-np-examples")

```python
def test_holdout_disjoint_and_sized(tiny_meta, tiny_train):
    h = build_holdout(tiny_meta, tiny_train, np_iks=TINY_NP, n_per_class=5, seed=0)
    g = h.queries.groupby('cls').molecule_id.nunique()
    assert g[1] == 5 and g[2] == 5 and g[3] == 5
    by_cls = h.queries.groupby('cls').truth_smiles.apply(set)
    assert not (by_cls[2] & by_cls[3]) and h.queries.groupby('molecule_id').size().max() <= 3

def test_class2_hides_all_rows_class1_keeps_others(tiny_meta, tiny_train):
    h = build_holdout(tiny_meta, tiny_train, TINY_NP, 5, 0)
    m2 = h.queries[h.queries.cls == 2].molecule_id.iloc[0]
    ik = identity(h.queries[h.queries.molecule_id == m2].truth_smiles.iloc[0])
    assert set(h.exclude_rows[m2]) == set(tiny_meta.row[tiny_meta.ik == ik])
    m1 = h.queries[h.queries.cls == 1].molecule_id.iloc[0]
    assert set(h.exclude_rows[m1]) <= set(tiny_meta.row[tiny_meta.ingest_lib == 'enveda-np-examples'])

def test_deterministic(tiny_meta, tiny_train):
    a = build_holdout(tiny_meta, tiny_train, TINY_NP, 5, 0); b = build_holdout(tiny_meta, tiny_train, TINY_NP, 5, 0)
    assert a.queries.equals(b.queries)

def test_evaluate_per_class(tiny_meta, tiny_train):
    h = build_holdout(tiny_meta, tiny_train, TINY_NP, 5, 0)
    perfect = {m: [s] for m, s in h.queries.groupby('molecule_id').truth_smiles.first().items()}
    r = evaluate(perfect, h)
    assert r['mrr_c1'] == r['mrr_c2'] == r['mrr_c3'] == r['mrr_mean'] == 1.0
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_validation.py -v` → FAIL.
- [ ] **Step 3:** Implementar. `molecule_id` = `f"h{cls}_{i:04d}"`. `np_iks` = conjunto de `identity` de las estructuras de train con `in_coconut` (lo calcula `build_holdout.py` cruzando con `candidates.parquet` por `ik14`).
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_validation.py -v` → PASS.
- [ ] **Step 5:** `scripts/build_holdout.py` → `data/artifacts/holdout/` (parquet + npz). Esperado: 650 moléculas (250 + 200 + 200) y ~1,800 espectros.
- [ ] **Step 6: Commit** `git add casmi scripts tests && git commit -m "feat: three-scenario local validation harness"`

### Task 7: Ranker base y primera medición local

**Files:**
- Create: `casmi/ranker.py`, `scripts/run_validation.py`, `tests/test_ranker.py`

**Interfaces:**
- Consumes: `SpectralLibrary.query` (Task 4), `CandidateIndex.query/nearest` (Task 5), `neutral_mass` (Task 2), `clean_peaks` (Task 3), `identity` (Task 1), `Holdout`/`evaluate` (Task 6).
- Produces: `rank_molecule(group: pd.DataFrame, lib: SpectralLibrary, idx: CandidateIndex, tau: float = 0.70, exclude_rows: np.ndarray | None = None, exclude_ik14: set[str] | None = None, exclude_ident: set[str] | None = None) -> list[str]`.
  - `group` son los espectros de una molécula (esquema del test).
  - Devuelve de 1 a 25 SMILES distintos por `identity` y siempre al menos 1.
- Regla (Fase 1, sin aprendizaje):
  1. Masa de la molécula: `M` = mediana de `neutral_mass` sobre sus espectros con aducto conocido. Si ninguno tiene aducto conocido, se usa `precursor_mz − 1.007276` en positivo o `+ 1.007276` en negativo.
  2. Candidatos de librería: `lib.query` con los espectros limpios no vacíos y el modo mayoritario.
  3. Candidatos del pool: ventanas de 10 → 20 → 50 ppm; si las tres están vacías, `idx.nearest(M, 25)`.
  4. Orden: primero las estructuras de librería con `lib_cos ≥ tau`, por `lib_cos` descendente. Después el resto, por `pop + 1.0·in_coconut + 2.0·lib_cos`, donde `lib_cos = 0` si no hay match.
  5. Salida: se toman los primeros 60, se eliminan los SMILES que `identity` no parsea y los que caen en `exclude_ident`, se deduplica por `identity` y se trunca a 25.

- [ ] **Step 1: Write the failing tests**

```python
def test_library_hit_ranks_first(tiny_library, tiny_index, caffeine_group):
    out = rank_molecule(caffeine_group, tiny_library, tiny_index)
    assert identity(out[0]) == identity('CN1C=NC2=C1C(=O)N(C)C(=O)N2C')

def test_never_empty_far_mass(tiny_library, tiny_index, weird_mass_group):   # Review Focus 1
    out = rank_molecule(weird_mass_group, tiny_library, tiny_index)
    assert 1 <= len(out) <= 25 and all(out)

def test_unparseable_and_duplicates_dropped(tiny_library, tiny_index_with_bad_smiles, caffeine_group):  # Review Focus 2
    out = rank_molecule(caffeine_group, tiny_library, tiny_index_with_bad_smiles)
    keys = [identity(s) for s in out]
    assert None not in keys and len(keys) == len(set(keys))

def test_all_spectra_empty_falls_back_to_prior(tiny_library, tiny_index, empty_peaks_group):  # Review Focus 3
    out = rank_molecule(empty_peaks_group, tiny_library, tiny_index)
    assert len(out) >= 1

def test_exclusions_respected(tiny_library, tiny_index, caffeine_group):
    caf = identity('CN1C=NC2=C1C(=O)N(C)C(=O)N2C')
    rows = tiny_library.meta.row[tiny_library.meta.ik == caf].to_numpy()
    out = rank_molecule(caffeine_group, tiny_library, tiny_index, exclude_rows=rows,
                        exclude_ik14={'RYYVLZVUVIJVGH'}, exclude_ident={caf})
    assert caf not in {identity(s) for s in out}
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_ranker.py -v` → FAIL.
- [ ] **Step 3:** Implementar `casmi/ranker.py`.
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_ranker.py -v` → PASS.
- [ ] **Step 5:** `scripts/run_validation.py --tau 0.6 0.7 0.8` sobre el holdout real, con `multiprocessing.Pool(12)` por molécula. Escribe `reports/validation_2026-11-XX.json` con MRR por clase para cada `tau` y el tiempo por molécula. Esperado orientativo: Clase 1 ≥ 0.85, Clase 2 > 0, Clase 3 = 0. Anotar el mejor `tau` como default.
- [ ] **Step 6: Commit** `git add casmi scripts tests reports && git commit -m "feat: phase-1 baseline ranker and first local validation"`

### Task 8: Submission local

**Files:**
- Create: `casmi/submit.py`, `tests/test_submit.py`

**Interfaces:**
- Consumes: `rank_molecule` (Task 7).
- Produces: `make_submission(test: pd.DataFrame, sample: pd.DataFrame, rank_fn: Callable[[pd.DataFrame], list[str]], workers: int = 4, fallback: Callable[[pd.DataFrame], list[str]] = lambda g: ['C']) -> pd.DataFrame` (columnas `molecule_id,smiles`, filas en el orden de `sample`; si `rank_fn` lanza una excepción o devuelve una lista vacía para una molécula, se registra y esa molécula recibe `fallback(group)`; en producción, `fallback` llama a `idx.nearest`; nunca queda una fila vacía; si una molécula de `sample` no tiene espectros en `test`, se usa `fallback` con un grupo vacío); `validate_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> None` (lanza `ValueError` si se viola alguna regla de la Global Constraint de submission).

- [ ] **Step 1: Write the failing tests**

```python
def test_order_and_coverage(tiny_test, tiny_sample):            # Review Focus 5
    sub = make_submission(tiny_test, tiny_sample, rank_fn=lambda g: ['CCO', 'CCN'])
    assert sub.molecule_id.tolist() == tiny_sample.molecule_id.tolist()
    validate_submission(sub, tiny_sample)

def test_validate_rejects_bad(tiny_sample):
    bad = pd.DataFrame({'molecule_id': tiny_sample.molecule_id, 'smiles': ['CCO;;CCN'] + ['CCO'] * (len(tiny_sample) - 1)})
    with pytest.raises(ValueError):
        validate_submission(bad, tiny_sample)
    with pytest.raises(ValueError):
        validate_submission(pd.concat([bad.iloc[:1], bad]), tiny_sample)

def test_rank_fn_crash_still_valid(tiny_test, tiny_sample):
    def boom(g): raise RuntimeError('x')
    sub = make_submission(tiny_test, tiny_sample, rank_fn=boom, fallback=lambda g: ['C'])
    validate_submission(sub, tiny_sample)
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_submit.py -v` → FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run `.venv/bin/pytest -v` (toda la suite) → PASS.
- [ ] **Step 5:** Generar la submission del `data/test.parquet` visible con los artefactos reales. Como ese test visible está hecho de espectros de train, se espera que casi todas las moléculas tengan un top-1 de librería con `lib_cos > 0.99` (sanity check). Medir el tiempo total.
- [ ] **Step 6: Commit** `git add casmi tests && git commit -m "feat: submission builder and validator"`

### Task 9: Empaquetado y ejecución en Kaggle

**Files:**
- Create: `kaggle/assets/dataset-metadata.json`, `kaggle/inference/kernel-metadata.json`, `kaggle/inference/infer.py`

**Interfaces:**
- Consumes: `make_submission`, `validate_submission` (Task 8), `rank_molecule` (Task 7), los artefactos `data/artifacts/library/` y `data/artifacts/candidates.parquet`.
- Produces: el dataset de Kaggle `<KAGGLE_USER>/casmi26-ruta3-assets` (código `casmi/`, `library/`, `candidates.parquet`, `SOURCES.md`, scripts de construcción) y el kernel script `<KAGGLE_USER>/casmi26-ruta3-infer`, que es CPU, `enable_internet: false` y tiene como fuentes la competición, el dataset propio y `metric/rdkit-2026-3-3-wheel`. `<KAGGLE_USER>` sale de `.venv/bin/kaggle config view`.

- [ ] **Step 1:** `infer.py` hace lo siguiente:
  1. Instala rdkit offline desde el wheel de `metric/rdkit-2026-3-3-wheel`: `pip install --no-deps --no-index --find-links=<dir> rdkit==2026.3.3`.
  2. Añade el código del dataset a `sys.path` y localiza las rutas por un archivo marcador con `glob` (`/kaggle/input/**/candidates.parquet`).
  3. Carga `SpectralLibrary` y `CandidateIndex`, ejecuta `make_submission` con `workers=4` y `validate_submission`, y escribe `/kaggle/working/submission.csv`.
  4. Imprime el tiempo y la RAM pico (`resource.getrusage`).
  5. Con `--local --queries <parquet> --assets <dir>` corre fuera de Kaggle con rutas locales, sin instalar rdkit.
- [ ] **Step 2:** Antes de subir, prueba local de presupuesto (Review Focus 4): simular 400 moléculas (`h*` del holdout, 1–16 espectros) con `infer.py --local`. Esperado: < 2 h en 4 workers y RAM pico < 20 GB, que es el margen dentro de los ~29 GB de Kaggle. Si no se cumple, ajustar antes de subir.
- [ ] **Step 3:** `kaggle datasets create -p kaggle/assets --dir-mode zip` (o `datasets version` si ya existe). Para que el directorio contenga los artefactos se usan symlinks o una copia desde `data/artifacts`. Esperar estado `ready` con `kaggle datasets status`.
- [ ] **Step 4:** `kaggle kernels push -p kaggle/inference`, luego `kaggle kernels status <KAGGLE_USER>/casmi26-ruta3-infer` hasta `complete` y `kaggle kernels output ... -p data/kaggle_out`. Verificar que `submission.csv` pasa `validate_submission` localmente.
- [ ] **Step 5:** **Pedir confirmación al usuario** antes de enviar. Consume 1 de las 5 submissions diarias. Con su OK: `kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k <KAGGLE_USER>/casmi26-ruta3-infer -v <versión> -f submission.csv -m "fase1 baseline tau=<mejor>"`. Registrar el score en `reports/lb_log.md` junto al MRR local por clase.
- [ ] **Step 6: Commit** `git add kaggle reports && git commit -m "feat: kaggle packaging and phase-1 inference kernel"`

---

## Al cerrar la Fase 1

Escribir `docs/superpowers/plans/2026-11-2X-fase2-encoder-ranker.md` con:
- los números de `reports/validation_*.json`;
- el desglose de pérdidas por clase: posición de la verdad dentro del pool y fallos de recall frente a fallos de ranking;
- el presupuesto de GPU restante de Kaggle.
