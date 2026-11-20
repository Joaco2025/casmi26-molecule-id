import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.data import LIBRARY_COLUMNS, iter_spectra
from casmi.library import SpectralLibrary
from casmi.metric import identity
from casmi.validation import Holdout, build_holdout, evaluate
from conftest import _row

ALCOHOLS = ['C' * n + 'O' for n in range(10, 40)]
TINY_NP = {identity(s) for s in ALCOHOLS[5:]}


@pytest.fixture
def val_train(tmp_path):
    rows = []
    for i, smi in enumerate(ALCOHOLS):
        formula = CalcMolFormula(Chem.MolFromSmiles(smi))
        mz = 14.01565 * (i + 10) + 18.010565 + 1.007276
        libs = (['enveda-np-examples'] if i < 5 else []) + ['gnps', 'massbank', 'mona']
        for j, lib in enumerate(libs):
            adduct = '[M+H]+' if j % 2 == 0 else '[M+Na]+'
            prec = mz if adduct == '[M+H]+' else mz - 1.007276 + 22.989221
            rows.append(_row(smi, formula, f'IK{i:012d}', adduct, 'positive', prec,
                             [41.04 + j, 55.05, 69.07, 83.08], [0.5, 1.0, 0.7, 0.3], lib))
    path = tmp_path / 'val_train.parquet'
    pd.DataFrame(rows).to_parquet(path)
    return str(path)


@pytest.fixture
def val_meta(val_train):
    return SpectralLibrary.build(iter_spectra(val_train, LIBRARY_COLUMNS), workers=1).meta


def test_holdout_disjoint_and_sized(val_meta, val_train):
    h = build_holdout(val_meta, val_train, np_iks=TINY_NP, n_per_class=5, seed=0)
    g = h.queries.groupby('cls').molecule_id.nunique()
    assert g[1] == 5 and g[2] == 5 and g[3] == 5
    by_cls = h.queries.groupby('cls').truth_smiles.apply(set)
    assert not (by_cls[2] & by_cls[3]) and not (by_cls[1] & by_cls[2])
    assert h.queries.groupby('molecule_id').size().max() <= 3


def test_class1_queries_come_from_np_examples(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    assert set(h.queries[h.queries.cls == 1].instrument_type) == {'timsTOF'}
    assert h.queries.spectrum_id.is_unique


def test_class2_hides_all_rows_class1_keeps_others(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    m2 = h.queries[h.queries.cls == 2].molecule_id.iloc[0]
    ik = identity(h.queries[h.queries.molecule_id == m2].truth_smiles.iloc[0])
    assert set(h.exclude_rows[m2]) == set(val_meta.row[val_meta.ik == ik])
    m1 = h.queries[h.queries.cls == 1].molecule_id.iloc[0]
    assert set(h.exclude_rows[m1]) <= set(val_meta.row[val_meta.ingest_lib == 'enveda-np-examples'])
    assert m1 not in h.exclude_ik14 and m2 not in h.exclude_ik14


def test_class3_hides_truth_from_pool(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    m3 = h.queries[h.queries.cls == 3].molecule_id.iloc[0]
    truth = h.queries[h.queries.molecule_id == m3].truth_smiles.iloc[0]
    assert h.exclude_ident[m3] == {identity(truth)} and len(h.exclude_ik14[m3]) == 1


def test_deterministic(val_meta, val_train):
    a = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    b = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    assert a.queries.drop(columns=['ms2_mzs', 'ms2_normalized_intensities']).equals(
        b.queries.drop(columns=['ms2_mzs', 'ms2_normalized_intensities']))


def test_save_load_roundtrip(val_meta, val_train, tmp_path):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    h.save(tmp_path / 'h')
    h2 = Holdout.load(tmp_path / 'h')
    assert h2.queries.molecule_id.tolist() == h.queries.molecule_id.tolist()
    assert {k: set(v) for k, v in h2.exclude_rows.items()} == {k: set(v) for k, v in h.exclude_rows.items()}
    assert h2.exclude_ident == h.exclude_ident


def test_evaluate_per_class(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    perfect = {m: [s] for m, s in h.queries.groupby('molecule_id').truth_smiles.first().items()}
    r = evaluate(perfect, h)
    assert r['mrr_c1'] == r['mrr_c2'] == r['mrr_c3'] == r['mrr_mean'] == 1.0 and r['n'] == 15
    assert evaluate({}, h)['mrr_mean'] == 0.0
