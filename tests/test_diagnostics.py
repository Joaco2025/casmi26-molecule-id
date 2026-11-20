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


def test_permute_in_blocks_stays_within_blocks_and_is_deterministic():
    from casmi.diagnostics import permute_in_blocks
    keys = [f'm{i}' for i in range(25)]
    p = permute_in_blocks(keys, block=10, seed=0)
    assert sorted(p) == sorted(keys) and sorted(p.values()) == sorted(keys)
    for s in range(0, 25, 10):
        blk = keys[s:s + 10]
        assert {p[k] for k in blk} == set(blk)
    assert p == permute_in_blocks(keys, block=10, seed=0)
    assert any(p[k] != k for k in keys)


def test_truth_rank_is_one_based_and_none_when_absent():
    from casmi.diagnostics import truth_rank
    assert truth_rank(['CCO', CAFFEINE], CAFFEINE) == 2
    assert truth_rank(['CCO'], CAFFEINE) is None


def test_permute_in_blocks_is_a_derangement():
    from casmi.diagnostics import permute_in_blocks
    for n in (2, 3, 10, 21, 25, 31):          # 21 and 31 leave a remainder block of size 1 -> merged
        for seed in range(8):
            keys = [f'm{i}' for i in range(n)]
            p = permute_in_blocks(keys, block=10, seed=seed)
            assert sorted(p.values()) == sorted(keys)
            assert all(p[k] != k for k in keys), (n, seed)


def test_permute_in_blocks_remainder_of_one_joins_previous_block():
    from casmi.diagnostics import permute_in_blocks
    keys = [f'm{i}' for i in range(21)]
    p = permute_in_blocks(keys, block=10, seed=0)
    assert {p[k] for k in keys[10:]} == set(keys[10:])
