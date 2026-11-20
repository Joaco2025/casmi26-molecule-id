import numpy as np
import pandas as pd
import pytest

from casmi.candidates import CandidateIndex, write_candidates
from conftest import tiny_pool_frame

@pytest.fixture
def tiny_pool(tmp_path):
    path = tmp_path / 'candidates.parquet'
    write_candidates(tiny_pool_frame(), path, row_group_size=2)
    return str(path)


def test_query_window(tiny_pool):
    got = CandidateIndex(tiny_pool).query(194.080376, ppm_tol=10)
    assert set(got.ik14) == {'RYYVLZVUVIJVGH', 'ISOMER_OF_CAFF'}


def test_query_window_spanning_row_groups(tiny_pool):
    got = CandidateIndex(tiny_pool).query(180.064, ppm_tol=10)
    assert set(got.ik14) == {'YAPQBXQYLJRXSA', 'WQZGKKKJIJFFOK'}


def test_query_exclusion(tiny_pool):
    got = CandidateIndex(tiny_pool).query(194.080376, 10, exclude_ik14={'RYYVLZVUVIJVGH'})
    assert set(got.ik14) == {'ISOMER_OF_CAFF'}


def test_nearest_when_window_empty(tiny_pool):
    idx = CandidateIndex(tiny_pool)
    assert idx.query(500.0, 10).empty and len(idx.nearest(500.0, n=3)) == 3


def test_pop_formula(tiny_pool):
    row = CandidateIndex(tiny_pool).query(194.080376, 10).set_index('ik14').loc['RYYVLZVUVIJVGH']
    assert row['pop'] == pytest.approx(np.log1p(row.n_sid) + np.log1p(row.n_pmid), rel=1e-6)
