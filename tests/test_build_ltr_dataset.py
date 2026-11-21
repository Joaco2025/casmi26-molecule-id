import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casmi.candidates import CandidateIndex, write_candidates
from casmi.ranker import BASE_FEATURES, RankWeights
from casmi.validation import Holdout
from conftest import CAFF_FRAGS, CAFF_INTS, tiny_pool_frame

_SPEC = importlib.util.spec_from_file_location('casmi_build_ltr',
                                               Path(__file__).resolve().parents[1] / 'scripts/build_ltr_dataset.py')
bl = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bl)

NONCANON = 'O=c1c2c(ncn2C)n(C)c(=O)n1C'


def _group(truth, cls=2):
    return pd.DataFrame([dict(molecule_id='m_x', spectrum_id=f's{i}', ms2_mzs=np.array(CAFF_FRAGS, float),
                              ms2_normalized_intensities=np.array(CAFF_INTS, float), adduct='[M+H]+',
                              ionization_mode='positive', precursor_mz=195.087652, truth_smiles=truth, cls=cls)
                         for i in range(2)])


@pytest.fixture
def tiny_index(tmp_path):
    path = tmp_path / 'pool.parquet'
    write_candidates(tiny_pool_frame(), path, row_group_size=2)
    return CandidateIndex(path)


def _rows(group, holdout_group_cls, lib, idx, k_max=1000, exclude_ik14=None, exclude_rows=None):
    h = Holdout(queries=group, exclude_ik14={'m_x': exclude_ik14} if exclude_ik14 else {},
                exclude_rows={'m_x': exclude_rows} if exclude_rows is not None else {})
    return bl.molecule_rows(group, h, 'm_x', lib, idx, RankWeights(), None, 0.8, k_max)


@pytest.mark.parametrize('truth', ['CN1C=NC2=C1C(=O)N(C)C(=O)N2C', NONCANON])
def test_molecule_rows_labels_truth_by_identity(tiny_library, tiny_index, truth):
    rows, summ = _rows(_group(truth), 2, tiny_library, tiny_index)
    assert rows['label'].sum() == 1
    assert rows.loc[rows['label'] == 1, 'smiles'].iloc[0] in ('CN1C=NC2=C1C(=O)N(C)C(=O)N2C',)
    assert summ['truth_rank'] == int(np.flatnonzero(rows['label'].to_numpy())[0])
    assert {'label', 'in_first', 'smiles', 'fp_row'} <= set(rows.columns) and set(BASE_FEATURES) <= set(rows.columns)
    assert rows.attrs['fps'].shape == (len(rows), 32)


def test_in_first_marks_library_hits(tiny_library, tiny_index):
    rows, summ = _rows(_group('CN1C=NC2=C1C(=O)N(C)C(=O)N2C'), 2, tiny_library, tiny_index)
    assert rows['in_first'].sum() == len(summ['first']) >= 1
    assert summ['truth_in_first'] is True


def test_truth_rank_minus_one_when_absent(tiny_library, tiny_index):
    # class 3: the truth is removed from the pool (and from library hits via exclude_ik14 / absent here)
    from casmi.metric import identity
    from conftest import CAFFEINE
    lib_rows = tiny_library.meta.row[tiny_library.meta.ik == identity(CAFFEINE)].to_numpy()
    rows, summ = _rows(_group(CAFFEINE, cls=3), 3, tiny_library, tiny_index,
                       exclude_ik14={'RYYVLZVUVIJVGH'}, exclude_rows=lib_rows)
    assert summ['truth_rank'] == -1 and rows['label'].sum() == 0


def test_k_max_truncates_rows_but_not_rank(tiny_library, tiny_index):
    rows, summ = _rows(_group('CN1C=NC2=C1C(=O)N(C)C(=O)N2C'), 2, tiny_library, tiny_index, k_max=1)
    assert len(rows) == 1 and summ['n_frame'] >= 2


def test_rows_never_contain_in_train(tiny_library, tiny_index):
    rows, _ = _rows(_group('CN1C=NC2=C1C(=O)N(C)C(=O)N2C'), 2, tiny_library, tiny_index)
    assert not [c for c in rows.columns if 'in_train' in c or 'train' in c]


def test_recall_at_k_from_truth_ranks():
    ranks = [0, 150, 600, -1]
    assert bl.recall_at_k(ranks, 100) == 0.25
    assert bl.recall_at_k(ranks, 200) == 0.5
    assert bl.recall_at_k(ranks, 1000) == 0.75
    assert bl.recall_at_k(ranks, None) == 0.75
    assert bl.recall_at_k([], 100) == 0.0


def test_choose_k_rule():
    base = {'c2': {'100': 0.70, '200': 0.78, '300': 0.81, '500': 0.82, '1000': 0.82},
            'c2b': {'100': 0.60, '200': 0.70, '300': 0.72, '500': 0.73, '1000': 0.73}}
    assert bl.choose_k(base) == 300
    base['c2']['300'] = 0.70
    assert bl.choose_k(base) == 500
    flat = {'c2': {str(k): 0.1 for k in (100, 200, 300, 500, 1000)}, 'c2b': {str(k): 0.1 for k in (100, 200, 300, 500, 1000)}}
    assert bl.choose_k(flat) == 100
    flat['c2']['1000'] = 0.9
    assert bl.choose_k(flat) == 500


def test_seed_of_holdout_path():
    assert bl.seed_of('data/artifacts/holdout_v2h_s3') == 3


def test_collect_fails_loudly_when_a_molecule_fails(tiny_library, tiny_index, tmp_path, monkeypatch):
    q = pd.concat([_group('CN1C=NC2=C1C(=O)N(C)C(=O)N2C').assign(molecule_id=m) for m in ('m_a', 'm_b')],
                  ignore_index=True)
    Holdout(queries=q).save(tmp_path / 'holdout_s0')
    real = bl.molecule_rows

    def flaky(group, holdout, mid, *a, **k):
        if mid == 'm_b':
            raise ValueError('boom')
        return real(group, holdout, mid, *a, **k)

    args = ([str(tmp_path / 'holdout_s0')], 'std', tiny_library, tiny_index, RankWeights(), None, 0.8, 1000, 1)
    rows, fps, mols = bl.collect(*args)
    assert len(mols) == 2
    monkeypatch.setattr(bl, 'molecule_rows', flaky)
    with pytest.raises(bl.BuildError, match=r"m_b.*boom"):
        bl.collect(*args)


def test_collect_aborts_early_when_every_molecule_fails(tiny_library, tiny_index, tmp_path, monkeypatch):
    q = pd.concat([_group('CCO').assign(molecule_id=f'm{i}') for i in range(bl.EARLY_ABORT + 5)], ignore_index=True)
    Holdout(queries=q).save(tmp_path / 'holdout_s0')
    calls = []

    def always(group, holdout, mid, *a, **k):
        calls.append(mid)
        raise ValueError('systematic')

    monkeypatch.setattr(bl, 'molecule_rows', always)
    with pytest.raises(bl.BuildError, match='systematic'):
        bl.collect([str(tmp_path / 'holdout_s0')], 'std', tiny_library, tiny_index, RankWeights(), None, 0.8, 1000, 1)
    assert len(calls) == bl.EARLY_ABORT
