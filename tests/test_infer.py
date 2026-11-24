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


def test_default_ranker_is_ltr():
    assert infer.DEFAULT_RANKER == 'ltr'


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


def test_select_ranker_cascade():
    import itertools
    for enc_ok, lgb_ok, has_enc, has_ltr in itertools.product([True, False], repeat=4):
        paths = {'ltr_enc': Path('e') if has_enc else None, 'ltr': Path('l') if has_ltr else None}
        got = infer.select_ranker(paths, lgb_ok, enc_ok)
        if not lgb_ok:
            want = 'rule'
        elif enc_ok and has_enc:
            want = 'ltr_enc'
        elif has_ltr:
            want = 'ltr'
        else:
            want = 'rule'
        assert got == want, (enc_ok, lgb_ok, has_enc, has_ltr)


def test_encoder_subprocess_failure_falls_back(tmp_path, monkeypatch):
    stub = tmp_path / 'predict_encoder.py'
    stub.write_text('import sys\nsys.stderr.write("No module named torch\\n")\nsys.exit(1)\n')
    out, reason = infer.run_encoder(stub, tmp_path, tmp_path / 'q.parquet', tmp_path / 'o.parquet', timeout=60)
    assert out is None and 'code 1' in reason and 'torch' in reason
    # full cascade: encoder fails -> ltr (without encoder) with a WARNING fallback
    import casmi
    monkeypatch.setattr(casmi, '__file__', str(tmp_path / 'casmi' / '__init__.py'))
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts' / 'predict_encoder.py').write_text(stub.read_text())
    monkeypatch.setattr(infer, 'lightgbm_version', lambda pylib, importer=None: '4.7.0')
    loaded = []

    def fake_setup_ltr(ranker, path, pylib, weights=None, tau=None):
        loaded.append(path)
        return 'ltr', object(), '4.7.0', []

    monkeypatch.setattr(infer, 'setup_ltr', fake_setup_ltr)
    paths = {'ltr': Path('ltr'), 'ltr_enc': Path('ltr_enc'), 'encoder': tmp_path, 'pylib': None}
    ranker, model, probs, ver, warns = infer.setup_ranker('ltr', paths, tmp_path / 'q.parquet', tmp_path)
    assert ranker == 'ltr' and model is not None and probs is None and loaded == [Path('ltr')]
    assert any(w.startswith('WARNING fallback:') for w in warns)


def test_encoder_subprocess_timeout(tmp_path):
    stub = tmp_path / 's.py'
    stub.write_text('import time\ntime.sleep(30)\n')
    out, reason = infer.run_encoder(stub, tmp_path, 'q', tmp_path / 'o.parquet', timeout=1)
    assert out is None and 'timed out' in reason


def test_load_enc_probs_float16_roundtrip_matches_training_parity(tmp_path):
    import numpy as np
    import pandas as pd
    p16 = np.random.default_rng(0).random((3, 8)).astype(np.float16)
    pd.DataFrame({'source': 'q', 'molecule_id': ['a', 'b', 'c'], 'probs': list(p16)}).to_parquet(tmp_path / 'p.parquet')
    d = infer.load_enc_probs(tmp_path / 'p.parquet')
    assert set(d) == {'a', 'b', 'c'} and d['b'].dtype == np.float32
    assert np.array_equal(d['b'], p16[1].astype(np.float32))   # float16 values, exactly as the training rows saw them


def test_parent_never_imports_torch(tmp_path):
    import subprocess
    import sys
    stub = tmp_path / 'p.py'
    stub.write_text('import sys\nsys.exit(1)\n')
    code = (
        'import importlib.util, sys\n'
        f'spec = importlib.util.spec_from_file_location("casmi_infer", r"{_SPEC.origin}")\n'
        'm = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n'
        f'm.run_encoder(r"{stub}", r"{tmp_path}", "q", r"{tmp_path}/o.parquet", timeout=60)\n'
        'import numpy, pandas\n'
        'assert "torch" not in sys.modules\n'
        'print("ok")\n')
    res = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert res.returncode == 0 and 'ok' in res.stdout, res.stderr
    assert 'import torch' not in Path(_SPEC.origin).read_text()


_FORK_SCRIPT = '''
import importlib.util, multiprocessing as mp, sys
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[3])
spec = importlib.util.spec_from_file_location("casmi_infer", sys.argv[1])
infer = importlib.util.module_from_spec(spec); spec.loader.exec_module(infer)
ranker, model, version, warns = infer.setup_ltr("ltr", sys.argv[2], None)
assert ranker == "ltr" and model is not None, (ranker, warns)
assert "lightgbm" not in sys.modules, "parent loaded lightgbm before forking"
frame = pd.DEFAULT
STATE = {}
def work(i):
    return float(model.predict(STATE["frame"]).sum())
if __name__ == "__main__":
    STATE["frame"] = pd.DataFrame(np.random.default_rng(1).random((20, 3)), columns=["a", "b", "c"])
    with mp.get_context("fork").Pool(2) as pool:
        res = [pool.apply_async(work, (i,)).get(timeout=60) for i in range(4)]
    assert len(set(res)) == 1
    print("ok")
'''.replace('frame = pd.DEFAULT\n', '')


def test_parent_never_loads_lightgbm_and_forked_workers_predict(tmp_path):
    """Regression (job 2247151 hang): loading lightgbm in the parent before fork deadlocked libgomp in the workers."""
    import subprocess
    import sys
    import numpy as np
    import lightgbm as lgb
    from casmi.ltr import LTRModel
    rng = np.random.default_rng(0)
    X = rng.random((200, 3))
    ds = lgb.Dataset(X, label=(X[:, 0] > 0.5).astype(int), group=[20] * 10, feature_name=['a', 'b', 'c'])
    booster = lgb.train(dict(objective='lambdarank', num_leaves=4, verbose=-1, min_data_in_leaf=5), ds, 5)
    LTRModel(booster, ['a', 'b', 'c'], 20).save(tmp_path / 'ltr')
    script = tmp_path / 'fork_check.py'
    script.write_text(_FORK_SCRIPT)
    res = subprocess.run([sys.executable, str(script), str(_SPEC.origin), str(tmp_path / 'ltr'),
                          str(Path(__file__).resolve().parents[1] / 'src')],
                         capture_output=True, text=True, timeout=180, cwd=Path(__file__).resolve().parents[1])
    assert res.returncode == 0 and 'ok' in res.stdout, res.stderr[-2000:]


def test_model_feature_names_reads_text_header(tmp_path):
    (tmp_path / 'm.txt').write_text('tree\nmax_feature_idx=2\nfeature_names=a b c\nfeature_infos=x\n')
    assert infer.model_feature_names(tmp_path / 'm.txt') == ['a', 'b', 'c']


def _fake_model_dir(path, meta_extra):
    import json
    path.mkdir(parents=True, exist_ok=True)
    (path / 'features.json').write_text(json.dumps({'features': ['pop'], 'k': 3, **meta_extra}))
    (path / 'model.txt').write_text('tree\nfeature_names=pop\n')
    return path


def test_setup_ltr_rejects_model_trained_with_other_weights_or_tau(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, 'lightgbm_version', lambda pylib, importer=None: '4.7.0')
    d = _fake_model_dir(tmp_path / 'm', {'weights': 'pop=1,coconut=0,lib=2,analog=100', 'tau': 0.8})
    ranker, model, _, warns = infer.setup_ltr('ltr', d, None, weights='pop=1.0,coconut=0,lib=2,analog=100', tau=0.8)
    assert ranker == 'ltr' and model is not None and warns == []
    ranker, model, _, warns = infer.setup_ltr('ltr', d, None, weights='pop=1,coconut=1,lib=2,analog=0', tau=0.8)
    assert ranker == 'rule' and model is None
    assert warns[0].startswith('WARNING fallback: ltr model trained with weights') and 'but running with' in warns[0]
    ranker, _, _, warns = infer.setup_ltr('ltr', d, None, weights='pop=1,coconut=0,lib=2,analog=100', tau=0.7)
    assert ranker == 'rule' and 'tau' in warns[0]


def test_setup_ltr_accepts_old_model_without_context_with_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, 'lightgbm_version', lambda pylib, importer=None: '4.7.0')
    d = _fake_model_dir(tmp_path / 'm', {})
    ranker, model, _, warns = infer.setup_ltr('ltr', d, None, weights='pop=1,coconut=0,lib=2,analog=100', tau=0.8)
    assert ranker == 'ltr' and model is not None
    assert len(warns) == 1 and warns[0].startswith('WARNING') and 'no recorded' in warns[0]


def test_setup_ranker_creates_workdir_before_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, 'lightgbm_version', lambda pylib, importer=None: '4.7.0')
    seen = []

    def fake_run_encoder(script, enc, queries, out, timeout=1800):
        seen.append(Path(out).parent.is_dir())
        return None, 'stub'

    monkeypatch.setattr(infer, 'run_encoder', fake_run_encoder)
    passed = []

    def fake_setup_ltr(ranker, path, pylib, weights=None, tau=None):
        passed.append((weights, tau))
        return 'ltr', object(), '4.7.0', []

    monkeypatch.setattr(infer, 'setup_ltr', fake_setup_ltr)
    paths = {'ltr': Path('ltr'), 'ltr_enc': Path('ltr_enc'), 'encoder': tmp_path, 'pylib': None}
    work = tmp_path / 'not' / 'yet'
    infer.setup_ranker('ltr', paths, tmp_path / 'q.parquet', work, weights='pop=1', tau=0.5)
    assert seen == [True] and passed == [('pop=1', 0.5)]


def test_select_ranker_cascade_with_ltr_gen():
    import itertools
    for enc_ok, lgb_ok, has_gen, has_enc, has_ltr in itertools.product([True, False], repeat=5):
        paths = {'ltr_gen': Path('g') if has_gen else None, 'ltr_enc': Path('e') if has_enc else None,
                 'ltr': Path('l') if has_ltr else None}
        got = infer.select_ranker(paths, lgb_ok, enc_ok)
        if not lgb_ok:
            want = 'rule'
        elif enc_ok and has_gen:
            want = 'ltr_gen'
        elif enc_ok and has_enc:
            want = 'ltr_enc'
        elif has_ltr:
            want = 'ltr'
        else:
            want = 'rule'
        assert got == want, (enc_ok, lgb_ok, has_gen, has_enc, has_ltr)


def _fake_encoder(monkeypatch):
    import numpy as np
    import pandas as pd

    def fake_run_encoder(script, enc, queries, out, timeout=1800):
        pd.DataFrame({'source': 'q', 'molecule_id': ['a'], 'probs': [np.zeros(4, np.float16)]}).to_parquet(out)
        return Path(out), None
    monkeypatch.setattr(infer, 'run_encoder', fake_run_encoder)
    monkeypatch.setattr(infer, 'lightgbm_version', lambda pylib, importer=None: '4.7.0')


def test_setup_ranker_prefers_ltr_gen_with_ltr_enc_backup_and_gen_config(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    _fake_encoder(monkeypatch)
    (tmp_path / 'g').mkdir()
    (tmp_path / 'g' / 'gen.json').write_text(json.dumps({'time_budget': 3.0, 'top_n': 150}))
    loaded = []

    def fake_setup_ltr(ranker, path, pylib, weights=None, tau=None):
        loaded.append(path)
        return 'ltr', SimpleNamespace(path=path), '4.7.0', []
    monkeypatch.setattr(infer, 'setup_ltr', fake_setup_ltr)
    paths = {'ltr': Path('l'), 'ltr_enc': Path('e'), 'ltr_gen': tmp_path / 'g', 'encoder': tmp_path, 'pylib': None}
    ranker, model, probs, ver, warns = infer.setup_ranker('ltr', paths, tmp_path / 'q.parquet', tmp_path / 'w')
    assert ranker == 'ltr_gen' and probs is not None and 'a' in probs
    assert model.path == tmp_path / 'g' and model.backup.path == Path('e')
    assert model.gen == {'time_budget': 3.0, 'top_n': 150}


def test_setup_ranker_ltr_gen_failure_falls_back_to_ltr_enc(tmp_path, monkeypatch):
    from types import SimpleNamespace
    _fake_encoder(monkeypatch)

    def fake_setup_ltr(ranker, path, pylib, weights=None, tau=None):
        if path == Path('g'):
            return 'rule', None, '4.7.0', ['WARNING fallback: ltr model unusable (bad): using the RULE ranker']
        return 'ltr', SimpleNamespace(path=path), '4.7.0', []
    monkeypatch.setattr(infer, 'setup_ltr', fake_setup_ltr)
    paths = {'ltr': Path('l'), 'ltr_enc': Path('e'), 'ltr_gen': Path('g'), 'encoder': tmp_path, 'pylib': None}
    ranker, model, probs, ver, warns = infer.setup_ranker('ltr', paths, tmp_path / 'q.parquet', tmp_path / 'w')
    assert ranker == 'ltr_enc' and model.path == Path('e') and probs is not None
    assert any('ltr_gen' in w and w.startswith('WARNING fallback') for w in warns)


def test_gen_rank_import_does_not_load_lightgbm_or_torch():
    import subprocess
    import sys
    code = ('import sys\nimport casmi.gen_rank\n'
            'assert "lightgbm" not in sys.modules and "torch" not in sys.modules\nprint("ok")\n')
    res = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1] / 'src')
    assert res.returncode == 0 and 'ok' in res.stdout, res.stderr[-1000:]


def test_setup_ranker_attaches_gd_model_and_denovo_config(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    _fake_encoder(monkeypatch)
    (tmp_path / 'dn').mkdir()
    (tmp_path / 'dn' / 'denovo.json').write_text(json.dumps({'budget_s': 100, 'gate_lib_cos': 0.4}))
    (tmp_path / 'gen').mkdir()

    def fake_setup_ltr(ranker, path, pylib, weights=None, tau=None):
        return 'ltr', SimpleNamespace(path=path), '4.7.0', []
    monkeypatch.setattr(infer, 'setup_ltr', fake_setup_ltr)
    paths = {'ltr': Path('l'), 'ltr_enc': Path('e'), 'ltr_gen': Path('g'), 'ltr_gen_dn': tmp_path / 'dn',
             'generator': tmp_path / 'gen', 'encoder': tmp_path, 'pylib': None}
    ranker, model, probs, ver, warns = infer.setup_ranker('ltr', paths, tmp_path / 'q.parquet', tmp_path / 'w')
    assert ranker == 'ltr_gen' and model.gd.path == tmp_path / 'dn'
    cfg = model.denovo_cfg
    assert cfg['budget_s'] == 100 and cfg['gate_lib_cos'] == 0.4 and cfg['n_return'] == 25 and cfg['beam'] == 32
    paths.pop('generator')
    _, model, _, _, warns = infer.setup_ranker('ltr', paths, tmp_path / 'q.parquet', tmp_path / 'w')
    assert getattr(model, 'gd', None) is None and any('de novo' in w for w in warns)


def test_run_denovo_failure_and_final_orders(tmp_path):
    stub = tmp_path / 'dn.py'
    stub.write_text('import sys\nsys.stderr.write("No module named torch\\n")\nsys.exit(1)\n')
    out, reason = infer.run_denovo(stub, tmp_path, tmp_path / 'r.parquet', tmp_path / 'e.parquet',
                                   tmp_path / 'o.parquet', {'beam': 32, 'n_return': 25, 'budget_s': 5}, workers=1)
    assert out is None and 'code 1' in reason
    orders = {'a': ['A1'], 'b': ['B1'], 'c': ['C1']}
    stage_c = {'a': ['X'], 'b': None}           # b failed in stage C -> keeps its stage-A order
    assert infer.final_orders(orders, stage_c) == {'a': ['X'], 'b': ['B1'], 'c': ['C1']}


def test_attach_frag_reads_frag_json_and_topn_ranker(tmp_path):
    import json
    from types import SimpleNamespace
    d = tmp_path / 'm'
    (d / 'topn_ranker').mkdir(parents=True)
    (d / 'frag.json').write_text(json.dumps({'topn': 100, 'scorer': {'ppm': 15.0}}))
    (d / 'topn_ranker' / 'features.json').write_text(json.dumps({'features': ['a'], 'k': 500}))
    m = SimpleNamespace()
    infer.attach_frag(m, d)
    assert m.frag['topn'] == 100 and m.topn.features == ['a'] and m.topn.k == 500
    plain = SimpleNamespace()
    infer.attach_frag(plain, tmp_path)
    assert plain.frag is None and plain.topn is None


def test_numba_cache_dir_is_set_and_writable():
    import os
    d = os.environ.get('NUMBA_CACHE_DIR')
    assert d and os.access(d, os.W_OK)


def test_read_select_config_parses_the_training_selection(tmp_path):
    assert infer.read_select_config(tmp_path) is None                       # no file: plain rule-order window
    (tmp_path / 'select.json').write_text('{"select": "500,800,1", "k": 800}')
    assert infer.read_select_config(tmp_path) == (500, 800, True)
    (tmp_path / 'select.json').write_text('{"select": "300,600,0"}')
    assert infer.read_select_config(tmp_path) == (300, 600, False)
    (tmp_path / 'select.json').write_text('not json')
    assert infer.read_select_config(tmp_path) is None
