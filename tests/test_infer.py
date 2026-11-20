import importlib.util
from pathlib import Path

from casmi.ranker import RankWeights

_SPEC = importlib.util.spec_from_file_location('casmi_infer', Path(__file__).resolve().parents[1] / 'kaggle/inference/infer.py')
infer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(infer)


def test_default_weights_are_phase15_choice_analog10_no_coconut():
    w = RankWeights.parse(infer.DEFAULT_WEIGHTS)
    assert w.analog == 10.0 and w.coconut == 0.0 and w.pop == 1.0 and w.lib == 2.0


def test_warns_when_analog_weight_but_no_analogs():
    msg = infer.analog_warning(RankWeights.parse('pop=1,coconut=0,lib=2,analog=3'), None)
    assert msg and msg.startswith('WARNING') and 'analogs/' in msg


def test_no_warning_without_analog_weight_or_with_assets():
    assert infer.analog_warning(RankWeights.parse('pop=1,coconut=0,lib=2,analog=0'), None) is None
    assert infer.analog_warning(RankWeights.parse('pop=1,coconut=0,lib=2,analog=3'), Path('x')) is None
