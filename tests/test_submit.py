import numpy as np
import pandas as pd
import pytest

from casmi.submit import make_submission, validate_submission


@pytest.fixture
def tiny_sample():
    return pd.DataFrame({'molecule_id': ['m_b', 'm_a', 'm_c'], 'smiles': ['CCO'] * 3})


@pytest.fixture
def tiny_test():
    rows = [dict(molecule_id=m, spectrum_id=f'{m}_{i}', ms2_mzs=np.array([50.0]),
                 ms2_normalized_intensities=np.array([1.0]), adduct='[M+H]+', ionization_mode='positive',
                 precursor_mz=100.0) for m in ('m_a', 'm_b') for i in range(2)]
    return pd.DataFrame(rows)


def test_order_and_coverage(tiny_test, tiny_sample):
    sub = make_submission(tiny_test, tiny_sample, rank_fn=lambda g: ['CCO', 'CCN'], workers=1)
    assert sub.molecule_id.tolist() == tiny_sample.molecule_id.tolist()
    assert sub.set_index('molecule_id').smiles['m_a'] == 'CCO;CCN'
    validate_submission(sub, tiny_sample)


def test_missing_molecule_gets_fallback(tiny_test, tiny_sample):
    sub = make_submission(tiny_test, tiny_sample, rank_fn=lambda g: ['CCO'], workers=1,
                          fallback=lambda g: ['C'])
    assert sub.set_index('molecule_id').smiles['m_c'] == 'C'


def test_validate_rejects_bad(tiny_sample):
    bad = pd.DataFrame({'molecule_id': tiny_sample.molecule_id, 'smiles': ['CCO;;CCN', 'CCO', 'CCO']})
    with pytest.raises(ValueError):
        validate_submission(bad, tiny_sample)
    good = bad.assign(smiles='CCO')
    with pytest.raises(ValueError):
        validate_submission(pd.concat([good.iloc[:1], good]), tiny_sample)
    with pytest.raises(ValueError):
        validate_submission(good.assign(smiles=';'.join(['C'] * 26)), tiny_sample)
    with pytest.raises(ValueError):
        validate_submission(good.assign(smiles='CCO;OCC'), tiny_sample)


def test_rank_fn_crash_or_empty_still_valid(tiny_test, tiny_sample):
    def boom(g):
        raise RuntimeError('x')
    validate_submission(make_submission(tiny_test, tiny_sample, rank_fn=boom, fallback=lambda g: ['C'],
                                        workers=1), tiny_sample)
    validate_submission(make_submission(tiny_test, tiny_sample, rank_fn=lambda g: [], workers=1), tiny_sample)


def test_fallback_tautomer_duplicates_are_deduped(tiny_test, tiny_sample):
    sub = make_submission(tiny_test, tiny_sample, rank_fn=lambda g: [], workers=1,
                          fallback=lambda g: ['CC(C)=O', 'C=C(C)O', 'CCO'])
    assert sub.set_index('molecule_id').smiles['m_a'] == 'CC(C)=O;CCO'
    validate_submission(sub, tiny_sample)


def test_rank_fn_duplicates_are_deduped(tiny_test, tiny_sample):
    sub = make_submission(tiny_test, tiny_sample, rank_fn=lambda g: ['CCO', 'OCC', 'C1CC('], workers=1)
    assert sub.set_index('molecule_id').smiles['m_a'] == 'CCO'
    validate_submission(sub, tiny_sample)


def test_fallback_crash_still_valid(tiny_test, tiny_sample):
    def boom(g):
        raise RuntimeError('x')
    sub = make_submission(tiny_test, tiny_sample, rank_fn=boom, fallback=boom, workers=1)
    assert (sub.smiles == 'C').all()


def test_parallel_workers_match_serial(tiny_test, tiny_sample):
    a = make_submission(tiny_test, tiny_sample, rank_fn=_rank_len, workers=1)
    b = make_submission(tiny_test, tiny_sample, rank_fn=_rank_len, workers=2)
    assert a.equals(b)


def _rank_len(g):
    return ['C' * (len(g) + 1)]
