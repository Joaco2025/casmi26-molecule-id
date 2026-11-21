import importlib.util
from pathlib import Path

from casmi.ranker import RankWeights

_SPEC = importlib.util.spec_from_file_location('casmi_infer', Path(__file__).resolve().parents[1] / 'kaggle/inference/infer.py')
infer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(infer)


def test_default_weights_are_full_pool_analog100():
    # chosen on the full pool (PubChem + COCONUT + train), 5 v2 holdouts, job 2247012
    w = RankWeights.parse(infer.DEFAULT_WEIGHTS)
    assert w == RankWeights(pop=1.0, coconut=0.0, lib=2.0, analog=100.0)



def test_warns_when_analog_weight_but_no_analogs():
    msg = infer.analog_warning(RankWeights.parse('pop=1,coconut=0,lib=2,analog=3'), None)
    assert msg and msg.startswith('WARNING') and 'analogs/' in msg


def test_no_warning_without_analog_weight_or_with_assets():
    assert infer.analog_warning(RankWeights.parse('pop=1,coconut=0,lib=2,analog=0'), None) is None
    assert infer.analog_warning(RankWeights.parse('pop=1,coconut=0,lib=2,analog=3'), Path('x')) is None


def test_n_rows_guard_disables_mismatched_analogs():
    class A:
        n_rows = 5

    class L:
        meta = [0] * 7

    kept, msg = infer.check_analogs_rows(A(), L())
    assert kept is None and msg.startswith('WARNING') and '5' in msg and '7' in msg
    A.n_rows = 7
    kept, msg = infer.check_analogs_rows(A(), L())
    assert kept is not None and msg is None
    A.n_rows = None   # legacy index without n_rows: nothing to compare
    assert infer.check_analogs_rows(A(), L())[1] is None
    assert infer.check_analogs_rows(None, L()) == (None, None)
