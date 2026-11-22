import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.data import ELECTRON, LIBRARY_COLUMNS, iter_spectra
from casmi.library import SpectralLibrary
from casmi.metric import identity
from casmi.validation import (CLASS_KEYS, CLASS_KEYS_V3, LB_WEIGHTS_V3, Holdout, build_holdout_v3, evaluate,
                              pop_bin, sample_n_spectra, stratified_sample, window_pop_percentile)
from conftest import _row

ALCOHOLS = ['C' * n + 'O' for n in range(10, 40)]
TINY_NP = {identity(s) for s in ALCOHOLS[5:]}


@pytest.fixture
def v3_train(tmp_path):
    rows = []
    for i, smi in enumerate(ALCOHOLS):
        formula = CalcMolFormula(Chem.MolFromSmiles(smi))
        mz = 14.01565 * (i + 10) + 18.010565 + 1.007276
        libs = (['enveda-np-examples'] * 3 if i < 5 else []) + ['gnps'] * 6 + ['massbank', 'mona']
        for j, lib in enumerate(libs):
            adduct = '[M+H]+' if j % 2 == 0 else '[M+Na]+'
            prec = mz if adduct == '[M+H]+' else mz - 1.007276 + 22.989221
            rows.append(_row(smi, formula, f'IK{i:012d}', adduct, 'positive', prec,
                             [41.04 + j, 55.05, 69.07, 83.08], [0.5, 1.0, 0.7, 0.3], lib))
    path = tmp_path / 'v3_train.parquet'
    pd.DataFrame(rows).to_parquet(path)
    return str(path)


@pytest.fixture
def v3_meta(v3_train):
    return SpectralLibrary.build(iter_spectra(v3_train, LIBRARY_COLUMNS), workers=1).meta


def test_class_keys_v3_extends_without_changing_v2():
    assert CLASS_KEYS == {1: 'c1', 2: 'c2', 3: 'c3', 4: 'c2b'}
    assert CLASS_KEYS_V3 == {**CLASS_KEYS, 5: 'c2p'}
    assert LB_WEIGHTS_V3 == {'c1': 0.14, 'c2p': 0.27, 'c3': 0.59}


def test_iter_spectra_offset_libs_default_unchanged(v3_train):
    raw = pd.read_parquet(v3_train)
    default = pd.concat(iter_spectra(v3_train, ['precursor_mz', 'ingest_lib', 'ionization_mode']))
    assert np.allclose(default['precursor_mz'], raw['precursor_mz'])   # no enveda-180 rows here
    fixed = pd.concat(iter_spectra(v3_train, ['precursor_mz', 'ingest_lib', 'ionization_mode', 'ms2_mzs'],
                                   offset_libs=('enveda-180', 'enveda-np-examples')))
    np_rows = (raw['ingest_lib'] == 'enveda-np-examples').to_numpy()
    assert np.allclose(fixed['precursor_mz'][np_rows], raw['precursor_mz'][np_rows] - ELECTRON)
    assert np.allclose(fixed['precursor_mz'][~np_rows], raw['precursor_mz'][~np_rows])
    assert np.allclose(fixed['ms2_mzs'][np_rows].iat[0], np.asarray(raw['ms2_mzs'][np_rows].iat[0]) - ELECTRON)


def test_sample_n_spectra_range_and_mean():
    rng = np.random.default_rng(0)
    k = np.array([sample_n_spectra(rng) for _ in range(5000)])
    assert k.min() >= 1 and k.max() <= 16
    assert k.mean() == pytest.approx(3.75, abs=0.15)


def test_window_pop_percentile():
    mass = np.array([100.0, 100.0005, 100.0008, 200.0])
    pop = np.array([1.0, 3.0, 2.0, 9.0])
    assert window_pop_percentile(mass, pop, 2, ppm=10) == pytest.approx(1 / 3)
    assert window_pop_percentile(mass, pop, 3, ppm=10) == 0.0


def test_pop_bin_grid():
    assert pop_bin(0.1, 0.2) == (0, 0)
    assert pop_bin(0.999, 0.9) == (7, 2)   # Tanimoto >= 0.7 share the top bin (>= 0.85 is hidden by honesty)
    assert pop_bin(0.85, 0.6) == (2, 1)


def test_stratified_sample_follows_target_and_fills_shortfall():
    cands = {f'a{i}': (0, 0) for i in range(50)} | {f'b{i}': (1, 0) for i in range(3)}
    rng = np.random.default_rng(0)
    out = stratified_sample(cands, {(0, 0): 0.5, (1, 0): 0.5}, 10, rng)
    assert len(out) == len(set(out)) == 10
    assert sum(k.startswith('b') for k in out) == 3            # bin b exhausted, shortfall filled from a
    out2 = stratified_sample(cands, {(0, 0): 0.5, (1, 0): 0.5}, 10, np.random.default_rng(0))
    assert out == out2


def test_build_holdout_v3_classes_exclusions_and_spectra(v3_meta, v3_train):
    np_cands = sorted(TINY_NP)
    avoid = {np_cands[0]}
    bins = {ik: (0, 0) for ik in np_cands}
    h = build_holdout_v3(v3_meta, v3_train, TINY_NP, bins, {(0, 0): 1.0}, n_c2p=6, n_c3=6, seed=0, avoid_iks=avoid)
    q = h.queries
    g = q.groupby('cls').molecule_id.nunique()
    assert set(g.index) == {1, 3, 5} and g[1] == 5 and g[3] == 6 and g[5] == 6
    truths = q.groupby('cls').truth_smiles.apply(lambda s: {identity(x) for x in s})
    assert not (truths[5] & truths[3]) and not (truths[5] & truths[1]) and not (truths[5] | truths[3]) & avoid
    m5 = q[q.cls == 5].molecule_id.iloc[0]
    ik = identity(q[q.molecule_id == m5].truth_smiles.iloc[0])
    assert set(h.exclude_rows[m5]) == set(v3_meta.row[v3_meta.ik == ik]) and m5 not in h.exclude_ik14
    assert h.exclude_lib_ik[m5] == {ik}
    assert q.groupby('molecule_id').size().max() <= 16 and q.groupby('molecule_id').size().max() > 3
    assert q.spectrum_id.is_unique and set(q.molecule_id.str[:2]) == {'h1', 'h3', 'h5'}


def test_build_holdout_v3_corrects_np_examples_offset(v3_meta, v3_train):
    h = build_holdout_v3(v3_meta, v3_train, TINY_NP, {ik: (0, 0) for ik in TINY_NP}, {(0, 0): 1.0},
                         n_c2p=2, n_c3=2, seed=0)
    q1 = h.queries[(h.queries.cls == 1) & (h.queries.adduct == '[M+H]+')]
    i = ALCOHOLS.index(q1.truth_smiles.iat[0])
    assert q1.precursor_mz.iat[0] == pytest.approx(14.01565 * (i + 10) + 18.010565 + 1.007276 - ELECTRON)


def test_evaluate_v3_adds_c2p_and_lb_v3_only_when_present():
    smiles = {1: 'CCO', 3: 'CCCCO', 5: 'CCCCCCO'}
    q = pd.DataFrame({'molecule_id': [f'm{c}' for c in smiles], 'cls': list(smiles), 'truth_smiles': list(smiles.values())})
    r = evaluate({'m1': ['CCO'], 'm5': ['CCCC', 'CCCCCCO']}, Holdout(queries=q))
    assert r['mrr_c2p'] == 0.5 and r['recall25_c2p'] == 1.0
    assert r['mrr_lb_est_v3'] == pytest.approx(0.14 * 1.0 + 0.27 * 0.5 + 0.59 * 0.0)
    q2 = q[q.cls != 5]
    r2 = evaluate({'m1': ['CCO']}, Holdout(queries=q2))
    assert 'mrr_lb_est_v3' not in r2 and 'mrr_c2p' not in r2
