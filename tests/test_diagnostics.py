import pytest

from casmi.diagnostics import pool_stats
from conftest import CAFFEINE
from test_ranker import caffeine_group, tiny_index  # noqa: F401  (fixtures)


def test_pool_stats_counts_isomers_and_random_mrr(tiny_index, caffeine_group):  # noqa: F811
    s = pool_stats(caffeine_group, tiny_index, CAFFEINE)
    assert s['truth_in_pool'] and s['n_same_formula'] == 2
    assert s['random_mrr'] == pytest.approx((1 + 1 / 2) / 2)


def test_pool_stats_truth_hidden(tiny_index, caffeine_group):  # noqa: F811
    s = pool_stats(caffeine_group, tiny_index, CAFFEINE, exclude_ik14={'RYYVLZVUVIJVGH'})
    assert not s['truth_in_pool'] and s['random_mrr'] == 0.0


@pytest.mark.parametrize('script', ['build_analogs', 'diagnose_pool', 'run_validation'])
def test_scripts_compile(script, tmp_path):
    import py_compile
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / 'scripts' / f'{script}.py'
    py_compile.compile(str(src), cfile=str(tmp_path / f'{script}.pyc'), doraise=True)
