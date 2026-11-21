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


def test_default_ranker_is_rule():
    assert infer.DEFAULT_RANKER == 'rule'


def test_ltr_requested_without_asset_warns_and_uses_rule():
    msg = infer.ltr_warning('ltr', None, '4.7.0')
    assert msg and msg.startswith('WARNING') and 'ltr/' in msg
    msg = infer.ltr_warning('ltr', Path('x'), None)
    assert msg and msg.startswith('WARNING') and 'lightgbm' in msg
    assert infer.ltr_warning('ltr', Path('x'), '4.7.0') is None
    assert infer.ltr_warning('rule', None, None) is None
    assert infer.resolve_ranker('ltr', None, '4.7.0') == 'rule'
    assert infer.resolve_ranker('ltr', Path('x'), None) == 'rule'
    assert infer.resolve_ranker('ltr', Path('x'), '4.7.0') == 'ltr'
    assert infer.resolve_ranker('rule', Path('x'), '4.7.0') == 'rule'


def test_lightgbm_version_falls_back_to_pylib(tmp_path, monkeypatch):
    import sys
    monkeypatch.setattr(sys, 'path', list(sys.path))
    pylib = tmp_path / 'pylib'
    pylib.mkdir()

    class Mod:
        __version__ = '9.9.9'

    def importer(name):   # lightgbm is importable only once pylib/ is on sys.path
        if str(pylib) not in sys.path:
            raise ImportError(name)
        return Mod

    assert infer.lightgbm_version(None, importer) is None
    assert infer.lightgbm_version(tmp_path / 'absent', importer) is None
    assert str(tmp_path / 'absent') not in sys.path
    assert infer.lightgbm_version(pylib, importer) == '9.9.9' and sys.path[0] == str(pylib)


def test_setup_ltr_cascades_on_corrupt_model(tmp_path):
    (tmp_path / 'features.json').write_text('{"features": ["pop"], "k": 3}')
    (tmp_path / 'model.txt').write_text('garbage')
    ranker, model, _, warns = infer.setup_ltr('ltr', tmp_path, None)
    if infer.lightgbm_version(None) is None:   # lightgbm absent in this env: still a fallback with a warning
        assert ranker == 'rule' and warns
    else:
        assert ranker == 'rule' and model is None and warns and warns[0].startswith('WARNING fallback')
    assert infer.setup_ltr('rule', tmp_path, None)[0] == 'rule'


def test_lightgbm_import_oserror_means_off(tmp_path):
    def importer(name):
        raise OSError('libgomp.so.1: cannot open shared object file')

    assert infer.lightgbm_version(tmp_path, importer) is None
