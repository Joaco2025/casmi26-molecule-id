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


def test_attach_frag_reads_twins_json_only_when_present(tmp_path):
    import json
    from types import SimpleNamespace
    m = SimpleNamespace()
    infer.attach_frag(m, tmp_path)
    assert m.twins is None
    (tmp_path / 'twins.json').write_text(json.dumps({'merge': 'M2'}))
    infer.attach_frag(m, tmp_path)
    assert m.twins == {'merge': 'M2'}


def test_gpu_kernel_infer_is_the_cpu_kernel_infer():
    root = Path(__file__).resolve().parents[1] / 'kaggle'
    assert (root / 'inference_gpu/infer.py').read_bytes() == (root / 'inference/infer.py').read_bytes()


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


def test_prior_with_override_merges_the_kernel_knob_and_the_environment(monkeypatch):
    monkeypatch.delenv('CASMI_PRIOR_OVERRIDE', raising=False)
    monkeypatch.setattr(infer, 'PRIOR_OVERRIDE', {})
    assert infer.prior_with_override(None) is None                       # nothing set: the model's prior, untouched
    base = {'prefix': 'none'}
    assert infer.prior_with_override(base) is base
    monkeypatch.setattr(infer, 'PRIOR_OVERRIDE', {'answer_if': 'lib_hit'})
    assert infer.prior_with_override(base) == {'prefix': 'none', 'answer_if': 'lib_hit'} and base == {'prefix': 'none'}
    assert infer.prior_with_override(None) == {'answer_if': 'lib_hit'}
    monkeypatch.setenv('CASMI_PRIOR_OVERRIDE', '{"answer_if": "no_lib_hit"}')   # the environment wins (local runs)
    assert infer.prior_with_override(base) == {'prefix': 'none', 'answer_if': 'no_lib_hit'}
    monkeypatch.setenv('CASMI_PRIOR_OVERRIDE', 'not json')
    assert infer.prior_with_override(base) == {'prefix': 'none', 'answer_if': 'lib_hit'}


def test_iceberg_budget_respects_deadline_and_cap():
    assert infer.iceberg_budget({'deadline_s': 25200}, 6000, margin=600) == 18600
    assert infer.iceberg_budget({'deadline_s': 25200, 'budget_s': 1000}, 6000, margin=600) == 1000
    assert infer.iceberg_budget({'deadline_s': 25200}, 25000, margin=600) == 0


def _ice_dir(tmp_path, cfg='{"top": 3, "lam": 10.0}'):
    root = tmp_path / 'ice'
    for p in ('gen', 'inten_contr'):
        (root / 'ICEBERG_2.1_msg_all' / p).mkdir(parents=True)
        (root / 'ICEBERG_2.1_msg_all' / p / 'best.ckpt').write_bytes(b'x')
    (root / 'src' / 'ms_pred').mkdir(parents=True)
    if cfg is not None:
        (root / 'iceberg.json').write_text(cfg)
    return root


def test_iceberg_assets_needs_config_and_checkpoints(tmp_path):
    ice, why = infer.iceberg_assets(_ice_dir(tmp_path, cfg=None))
    assert ice is None and 'iceberg.json' in why
    ice, why = infer.iceberg_assets(_ice_dir(tmp_path / 'b'))
    assert why is None and ice['cfg']['top'] == 3 and ice['cfg']['lock_first'] is True and ice['gen'].is_file()


FAKE_SCORER = '''
import argparse, pandas as pd
ap = argparse.ArgumentParser()
for a in ("--topn", "--gen-ckpt", "--inten-ckpt", "--out", "--top", "--batch", "--workers", "--device", "--budget-s", "--order"):
    ap.add_argument(a)
a = ap.parse_args()
c = pd.read_parquet(a.topn + "/cands.parquet")
c["ice_ent"] = (c["base_rank"] == c.groupby("molecule_id")["base_rank"].transform("max")).astype(float)
c["ice_cos"], c["ice_n"] = c["ice_ent"], 1
import pathlib; pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
c[["seed", "molecule_id", "smiles", "ice_ent", "ice_cos", "ice_n"]].to_parquet(a.out, index=False)
print("worker 1: ICEBERG on " + a.device)
'''


def test_run_iceberg_stage_end_to_end_with_fake_scorer(tmp_path):
    import json
    import sys

    import pandas as pd
    ice, _ = infer.iceberg_assets(_ice_dir(tmp_path))
    dump = tmp_path / 'dump'
    dump.mkdir()
    rec = {'molecule_id': 'm1', 'first': [], 'smiles': ['CCO', 'CCN', 'CCC', 'CCCl'], 'score': [4.0, 3.0, 2.0, 1.0]}
    (dump / 'dump_1.jsonl').write_text(json.dumps(rec) + '\n')
    script = tmp_path / 'fake_score.py'
    script.write_text(FAKE_SCORER)
    test = pd.DataFrame({'molecule_id': ['m1'], 'adduct': ['[M+H]+'], 'precursor_mz': [47.0],
                         'collision_energy_ev': [[20.0]], 'ms2_mzs': [[30.0]], 'ms2_normalized_intensities': [[1.0]]})
    sub = pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO;CCN;CCC;CCCl']})
    new, line = infer.run_iceberg_stage(sub, test, dump, ice, sys.executable, None, script, tmp_path / 'work', 'cpu', 0.0)
    assert line.startswith('iceberg stage: device=cpu') and 'changed=1' in line and 'changed_top1=0' in line, line
    assert new.loc[0, 'smiles'].split(';')[:2] == ['CCO', 'CCC']   # top 3 only: CCCl is outside the head


def test_run_iceberg_stage_failure_keeps_submission(tmp_path):
    import json
    import sys

    import pandas as pd
    ice, _ = infer.iceberg_assets(_ice_dir(tmp_path))
    dump = tmp_path / 'dump'
    dump.mkdir()
    (dump / 'dump_1.jsonl').write_text(json.dumps({'molecule_id': 'm1', 'first': [], 'smiles': ['CCO', 'CCN'],
                                                   'score': [2.0, 1.0]}) + '\n')
    script = tmp_path / 'broken.py'
    script.write_text('raise SystemExit(3)\n')
    test = pd.DataFrame({'molecule_id': ['m1'], 'adduct': ['[M+H]+'], 'precursor_mz': [47.0],
                         'collision_energy_ev': [[20.0]], 'ms2_mzs': [[30.0]], 'ms2_normalized_intensities': [[1.0]]})
    sub = pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO;CCN']})
    new, line = infer.run_iceberg_stage(sub, test, dump, ice, sys.executable, None, script, tmp_path / 'w', 'cpu', 0.0)
    assert new is sub and line.startswith('WARNING iceberg stage') and 'code 3' in line


def _toy_stack(tmp_path):
    import io
    import tarfile
    import zipfile
    w = tmp_path / 'wheels'
    w.mkdir()
    with zipfile.ZipFile(w / 'toy-1.0-py3-none-any.whl', 'w') as z:
        z.writestr('toy/__init__.py', 'X = 1\n')
    with tarfile.open(w / 'dgl-2.4.0.th24.cu124-py312_0.tar.bz2', 'w:bz2') as t:
        for name, data in (('lib/python3.12/site-packages/dgl/__init__.py', b'Y = 2\n'), ('info/index.json', b'{}')):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    (w / 'py312_cu124.txt').write_text('toy-1.0-py3-none-any.whl\n')
    return w


def test_py312_build_cmd_with_uv_installs_wheels_and_unpacks_conda_dgl(tmp_path):
    argv, python, extra = infer.py312_build_cmd(_toy_stack(tmp_path), tmp_path / 'v', have_uv=True)
    cmd = argv[-1]
    assert argv[:2] == ['bash', '-c'] and 'uv pip install' in cmd and 'toy-1.0-py3-none-any.whl' in cmd
    assert '--strip-components=3 lib/python3.12/site-packages' in cmd and python.endswith('v/bin/python') and extra is None


def test_py312_build_cmd_without_uv_unpacks_everything(tmp_path):
    import subprocess
    import sys
    argv, python, extra = infer.py312_build_cmd(_toy_stack(tmp_path), tmp_path / 'v', have_uv=False)
    subprocess.run([sys.executable] + argv[1:], check=True)   # the image's python3.12 is replaced by the test's python
    site = tmp_path / 'v_site'
    assert extra == str(site) and (site / 'toy' / '__init__.py').is_file() and (site / 'dgl' / '__init__.py').is_file()
    assert not (site / 'info').exists()


def test_wheel_name_restores_local_version_that_kaggle_strips():
    assert infer.wheel_name('torch-2.4.0cu124-cp312-cp312-linux_x86_64.whl') == 'torch-2.4.0+cu124-cp312-cp312-linux_x86_64.whl'
    assert (infer.wheel_name('torch_scatter-2.1.2pt24cu124-cp312-cp312-linux_x86_64.whl')
            == 'torch_scatter-2.1.2+pt24cu124-cp312-cp312-linux_x86_64.whl')
    assert infer.wheel_name('torch-2.4.0+cu124-cp312-cp312-linux_x86_64.whl') == 'torch-2.4.0+cu124-cp312-cp312-linux_x86_64.whl'
    assert infer.wheel_name('numpy-1.26.4-cp312-cp312-manylinux_2_17_x86_64.whl') == 'numpy-1.26.4-cp312-cp312-manylinux_2_17_x86_64.whl'
    assert infer.wheel_name('nvidia_cuda_runtime_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl').startswith('nvidia_cuda_runtime_cu12-12.4.127-')


def test_link_wheels_gives_installable_names(tmp_path):
    src = tmp_path / 'ro'
    src.mkdir()
    (src / 'torch-2.4.0cu124-cp312-cp312-linux_x86_64.whl').write_bytes(b'x')
    (src / 'dgl-2.4.0.th24.cu124-py312_0.tar.bz2').write_bytes(b'y')
    dst = infer.link_wheels(src, tmp_path / 'w')
    assert sorted(p.name for p in dst.iterdir()) == ['dgl-2.4.0.th24.cu124-py312_0.tar.bz2',
                                                     'torch-2.4.0+cu124-cp312-cp312-linux_x86_64.whl']


def test_dgl_site_trees_finds_a_kaggle_extracted_conda_package(tmp_path):
    t = tmp_path / 'ds' / 'dgl-2.4.0.th24.cu124-py312_0' / 'lib' / 'python3.12' / 'site-packages'
    (t / 'dgl').mkdir(parents=True)
    (t / 'dgl' / '__init__.py').write_text('')
    assert infer.dgl_site_trees(tmp_path / 'ds') == [str(t)]


def test_py312_build_cmd_points_the_venv_at_extracted_trees(tmp_path):
    argv, python, extra = infer.py312_build_cmd(_toy_stack(tmp_path), tmp_path / 'v', have_uv=True, site_trees=['/ro/sp'])
    assert "/ro/sp" in argv[-1] and 'casmi_dgl.pth' in argv[-1]
    (tmp_path / 'b').mkdir()
    argv, python, extra = infer.py312_build_cmd(_toy_stack(tmp_path / 'b'), tmp_path / 'b' / 'v', have_uv=False,
                                                site_trees=['/ro/sp'])
    assert extra.split(':')[-1] == '/ro/sp'


def test_iceberg_assets_prefers_the_scorer_shipped_with_them(tmp_path):
    root = _ice_dir(tmp_path)
    ice, _ = infer.iceberg_assets(root)
    assert ice['script'] is None
    (root / 'scripts').mkdir()
    (root / 'scripts' / 'iceberg_score.py').write_text('')
    ice, _ = infer.iceberg_assets(root)
    assert ice['script'] == root / 'scripts' / 'iceberg_score.py'


def test_keep_top_cuts_every_list_to_its_first_guesses():
    # diagnostic knob KEEP_TOP: the public score of a top-1-only copy of a submission is what its rank 1s contribute
    import pandas as pd
    sub = pd.DataFrame({'molecule_id': ['a', 'b', 'c'], 'smiles': ['CCO;CCN;CCC', 'C', 'CC;CO']})
    one = infer.keep_top(sub, 1)
    assert one['smiles'].tolist() == ['CCO', 'C', 'CC'] and one['molecule_id'].tolist() == ['a', 'b', 'c']
    assert infer.keep_top(sub, 2)['smiles'].tolist() == ['CCO;CCN', 'C', 'CC;CO']
    assert sub['smiles'].tolist() == ['CCO;CCN;CCC', 'C', 'CC;CO']          # the input is not modified
    assert infer.keep_top(sub, None) is sub and infer.keep_top(sub, 0) is sub   # off: the same object
    assert infer.KEEP_TOP is None                                            # the shared kernel file ships it off


def test_keep_top_setting_reads_the_kernel_knob_and_the_environment(monkeypatch):
    monkeypatch.delenv('CASMI_KEEP_TOP', raising=False)
    assert infer.keep_top_setting() is None
    monkeypatch.setenv('CASMI_KEEP_TOP', '1')
    assert infer.keep_top_setting() == 1
    monkeypatch.setenv('CASMI_KEEP_TOP', 'x')
    assert infer.keep_top_setting() is None                                  # unreadable value: off, never raises
    monkeypatch.delenv('CASMI_KEEP_TOP')
    monkeypatch.setattr(infer, 'KEEP_TOP', 3)
    assert infer.keep_top_setting() == 3


def test_answer_mode_keeps_only_the_molecules_of_one_ionisation_stratum():
    # diagnostic knob ANSWER_MODE: the lists of the other stratum become the placeholder guess, so the public score
    # of the kernel is exactly what one stratum of the unmodified kernel contributes
    import pandas as pd
    sub = pd.DataFrame({'molecule_id': ['a', 'b', 'c'], 'smiles': ['CCO;CCN', 'CC;CO', 'CCC']})
    test = pd.DataFrame({'molecule_id': ['a', 'a', 'b', 'c', 'c'],
                         'ionization_mode': ['positive', 'positive', 'negative', 'positive', 'negative']})
    pos = infer.answer_mode(sub, test, 'pos_only')
    assert pos['smiles'].tolist() == ['CCO;CCN', 'C', 'C']           # b is negative only, c has a negative spectrum
    neg = infer.answer_mode(sub, test, 'has_neg')
    assert neg['smiles'].tolist() == ['C', 'CC;CO', 'CCC']
    assert sub['smiles'].tolist() == ['CCO;CCN', 'CC;CO', 'CCC']     # the input is not modified
    assert infer.answer_mode(sub, test, None) is sub and infer.answer_mode(sub, test, 'other') is sub
    assert infer.ANSWER_MODE is None                                 # the shared kernel file ships it off
    # the two strata are complementary: every molecule keeps its list in exactly one of them
    assert all((p == 'C') != (n == 'C') for p, n in zip(pos['smiles'], neg['smiles']))


def _head_dir(tmp_path, threshold=1.0):
    import json
    d = tmp_path / 'head'
    d.mkdir()
    (d / 'model.txt').write_text('fake')
    (d / 'features.json').write_text(json.dumps({'features': ['cv', 'ice', 'pop']}))
    (d / 'head.json').write_text(json.dumps({'K': 10, 'threshold': threshold, 'rule': 'lead'}))
    return d


class _IceModel:
    def predict(self, x):
        import numpy as np
        return np.nan_to_num(np.asarray(x, float)[:, 1], nan=-1.0) * 10   # column 'ice'


def test_head_assets_switch(tmp_path):
    cfg, why = infer.head_assets(None)
    assert cfg is None and 'no head' in why
    cfg, why = infer.head_assets(tmp_path)
    assert cfg is None and 'head.json' in why
    cfg, why = infer.head_assets(_head_dir(tmp_path))
    assert why is None and cfg['K'] == 10 and 'pop' in cfg['dump_columns']


def test_iceberg_scores_path_is_the_one_the_iceberg_stage_writes(tmp_path):
    import os
    assert infer.iceberg_scores_path(tmp_path) == tmp_path / f'iceberg_out_{os.getpid()}' / 'scores.parquet'


def test_run_head_stage_promotes_and_fails_safe(tmp_path, monkeypatch):
    import json

    import pandas as pd
    from casmi import head_stage
    cfg, _ = infer.head_assets(_head_dir(tmp_path))
    dump = tmp_path / 'dump'
    dump.mkdir()
    rec = {'molecule_id': 'm1', 'first': [], 'smiles': ['CCO', 'CCN', 'CCC'], 'score': [3.0, 2.0, 1.0],
           'feat': {'pop': [1.0, 1.0, 1.0]}, 'formula': ['A', 'B', 'C']}
    (dump / 'dump_1.jsonl').write_text(json.dumps(rec) + '\n')
    scores = tmp_path / 'scores.parquet'
    pd.DataFrame({'seed': 0, 'molecule_id': ['m1'] * 3, 'smiles': ['CCO', 'CCN', 'CCC'],
                  'ice_ent': [0.1, 0.2, 0.9]}).to_parquet(scores)
    sub = pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO;CCC;CCN']})
    monkeypatch.setattr(head_stage, 'load_model', lambda c: _IceModel())
    new, line = infer.run_head_stage(sub, dump, scores, cfg)
    assert new.loc[0, 'smiles'] == 'CCC;CCO;CCN' and line.startswith('head stage: K=10')
    assert 'leader_changes=1' in line and 'molecules=1' in line
    new, line = infer.run_head_stage(sub, dump, tmp_path / 'missing.parquet', cfg)
    assert new is sub and line.startswith('WARNING head stage skipped')

    def boom(c):
        raise OSError('no lightgbm')
    monkeypatch.setattr(head_stage, 'load_model', boom)
    new, line = infer.run_head_stage(sub, dump, scores, cfg)
    assert new is sub and line.startswith('WARNING head stage failed') and 'no lightgbm' in line


# ------------------------------------------------------------------ head stage v2 (ICEBERG + GLACIER)
def _head_v2_dir(tmp_path, with_v1=True):
    import json
    d = tmp_path / 'head2'
    d.mkdir(parents=True)
    (d / 'model.txt').write_text('fake')
    (d / 'features.json').write_text(json.dumps({'features': ['cv', 'ice', 'gla', 'gla_z', 'd_gla', 'pop', 'enc_tani']}))
    (d / 'head.json').write_text(json.dumps({'K': 10, 'threshold': 5.0, 'rule': 'lead', 'signals': ['ice', 'gla'],
                                             'fallback': 'v1'}))
    if with_v1:
        v1 = d / 'v1'
        v1.mkdir()
        (v1 / 'model.txt').write_text('fake')
        (v1 / 'features.json').write_text(json.dumps({'features': ['cv', 'ice', 'pop', 'gen_score']}))
        (v1 / 'head.json').write_text(json.dumps({'K': 10, 'threshold': 1.0, 'rule': 'lead', 'signals': ['ice']}))
    return d


def test_head_assets_v2_reads_the_fallback_and_merges_dump_columns(tmp_path):
    cfg, why = infer.head_assets(_head_v2_dir(tmp_path))
    assert why is None and cfg['fallback_cfg']['threshold'] == 1.0
    assert {'pop', 'enc_tani', 'gen_score'} <= set(cfg['dump_columns'])       # both models' columns are dumped
    assert not any(c.startswith('gla') for c in cfg['dump_columns'])
    v1, _ = infer.head_assets(_head_dir(tmp_path))
    assert v1['fallback_cfg'] is None


def test_head_for_glacier_picks_v2_or_the_v1_fallback(tmp_path):
    cfg, _ = infer.head_assets(_head_v2_dir(tmp_path))
    run, warn = infer.head_for_glacier(cfg, tmp_path / 'gla.parquet')
    assert run is cfg and warn is None
    run, warn = infer.head_for_glacier(cfg, None, 'predict timed out')
    assert run is cfg['fallback_cfg'] and warn.startswith('WARNING head stage: GLACIER unavailable (predict timed out)')
    cfg2, _ = infer.head_assets(_head_v2_dir(tmp_path / 'x', with_v1=False))
    run, warn = infer.head_for_glacier(cfg2, None, 'no glacier.json asset')
    assert run is None and warn.startswith('WARNING head stage skipped')
    v1, _ = infer.head_assets(_head_dir(tmp_path))
    assert infer.head_for_glacier(v1, None) == (v1, None)                      # v1 never needs GLACIER


def _gla_dir(tmp_path, cfg=None):
    import json
    g = tmp_path / 'gla_ds'
    (g / 'GLACIER').mkdir(parents=True)
    (g / 'GLACIER' / 'best.ckpt').write_text('fake')
    (g / 'scripts').mkdir()
    (g / 'scripts' / 'glacier_score.py').write_text(FAKE_GLACIER)
    (g / 'scripts' / 'iceberg_score.py').write_text('')
    (g / 'glacier.json').write_text(json.dumps(cfg or {'batch': 8, 'workers': 1}))
    return g


FAKE_GLACIER = '''import sys, json
from pathlib import Path
import pandas as pd
a = sys.argv[1:]
if a[0] == 'prepare':
    out = Path(a[a.index('--out') + 1]); out.mkdir(parents=True)
    c = pd.read_parquet(Path(a[a.index('--topn') + 1]) / 'cands.parquet')
    assert int(a[a.index('--top') + 1]) == 10
    pd.DataFrame({'spec': range(len(c)), 'smiles': c['smiles']}).to_csv(out / 'labels.tsv', sep='\\t', index=False)
    print('molecules 1 label rows', len(c))
else:
    d = Path(a[a.index('--dir') + 1])
    assert (d / 'pred' / 'done').is_file()
    c = pd.read_parquet(Path(a[a.index('--topn') + 1]) / 'cands.parquet')
    c['gla_ent'] = [0.9 if s == 'CCN' else 0.1 for s in c['smiles']]
    c.to_parquet(d / 'scores.parquet', index=False)
    print(json.dumps({'rows': len(c)}))
'''

FAKE_PREDICT = '''import sys
from pathlib import Path
a = sys.argv[1:]
assert '--sparse-out' in a and a[a.index('--batch-size') + 1] == '8'
d = Path(a[a.index('--save-dir') + 1]); d.mkdir(parents=True); (d / 'done').write_text('ok')
'''


def _ms_src(tmp_path, body=FAKE_PREDICT):
    src = tmp_path / 'src'
    (src / 'ms_pred' / 'glacier').mkdir(parents=True)
    (src / 'ms_pred' / 'glacier' / 'predict_smis_joint.py').write_text(body)
    return src


def test_glacier_assets(tmp_path):
    gla, why = infer.glacier_assets(None)
    assert gla is None and 'glacier.json' in why
    gla, why = infer.glacier_assets(tmp_path)
    assert gla is None and 'unreadable' in why
    gla, why = infer.glacier_assets(_gla_dir(tmp_path))
    assert why is None and gla['cfg']['batch'] == 8 and gla['cfg']['sparse_k'] == 100 and gla['ckpt'].is_file()


def test_run_glacier_stage_head_rows_end_to_end_and_failures(tmp_path):
    import sys

    import pandas as pd
    gla, _ = infer.glacier_assets(_gla_dir(tmp_path))
    recs = [{'molecule_id': 'm1', 'first': [], 'smiles': ['CCO', 'CCN', 'CCC'], 'score': [3.0, 2.0, 1.0]},
            {'molecule_id': 'm2', 'first': ['CCS'], 'smiles': ['CCBr'], 'score': [1.0]}]
    test = pd.DataFrame({'molecule_id': ['m1'], 'adduct': ['[M+H]+'], 'precursor_mz': [47.0],
                         'collision_energy_ev': [[20.0]], 'ms2_mzs': [[30.0]], 'ms2_normalized_intensities': [[1.0]]})
    out, line = infer.run_glacier_stage(recs, test, gla, sys.executable, None, _ms_src(tmp_path), tmp_path / 'w',
                                        'cpu', 0.0, 10)
    assert out is not None and line.startswith('glacier stage: device=cpu K=10 head_rows=3'), line
    sc = pd.read_parquet(out)
    assert sc['smiles'].tolist() == ['CCO', 'CCN', 'CCC'] and sc['gla_ent'].tolist() == [0.1, 0.9, 0.1]
    # the predictor fails: no scores, a WARNING (the head stage then runs the v1 fallback)
    out, line = infer.run_glacier_stage(recs, test, gla, sys.executable, None,
                                        _ms_src(tmp_path / 'b', 'raise SystemExit(4)\n'), tmp_path / 'w2', 'cpu', 0.0, 10)
    assert out is None and line.startswith('WARNING glacier stage: predict exited with code 4')
    # past the deadline: skipped
    out, line = infer.run_glacier_stage(recs, test, gla, sys.executable, None, _ms_src(tmp_path / 'c'), tmp_path / 'w3',
                                        'cpu', 25200.0, 10)
    assert out is None and 'skipped' in line


def test_run_head_stage_v2_uses_glacier_scores(tmp_path, monkeypatch):
    import json

    import numpy as np
    import pandas as pd
    from casmi import head_stage
    cfg, _ = infer.head_assets(_head_v2_dir(tmp_path))
    dump = tmp_path / 'dump'
    dump.mkdir()
    rec = {'molecule_id': 'm1', 'first': [], 'smiles': ['CCO', 'CCN', 'CCC'], 'score': [3.0, 2.0, 1.0],
           'feat': {'pop': [1.0, 1.0, 1.0], 'enc_tani': [0.0, 0.0, 0.0]}, 'formula': ['A', 'B', 'C']}
    (dump / 'dump_1.jsonl').write_text(json.dumps(rec) + '\n')
    scores = tmp_path / 'ice.parquet'
    pd.DataFrame({'seed': 0, 'molecule_id': ['m1'] * 3, 'smiles': ['CCO', 'CCN', 'CCC'],
                  'ice_ent': [0.1, 0.2, 0.3]}).to_parquet(scores)
    gsc = tmp_path / 'gla.parquet'
    pd.DataFrame({'seed': 0, 'molecule_id': ['m1'] * 3, 'smiles': ['CCO', 'CCN', 'CCC'],
                  'gla_ent': [0.1, 0.9, 0.2]}).to_parquet(gsc)

    class GlaModel:
        def predict(self, x):
            return np.nan_to_num(np.asarray(x, float)[:, 2], nan=-1.0) * 10   # column 'gla'
    monkeypatch.setattr(head_stage, 'load_model', lambda c: GlaModel())
    sub = pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO;CCC;CCN']})
    new, line = infer.run_head_stage(sub, dump, scores, cfg, gla_scores=gsc)
    assert new.loc[0, 'smiles'] == 'CCN;CCO;CCC' and 'signals=ice+gla' in line and 'with_gla=1' in line, line
    new, line = infer.run_head_stage(sub, dump, scores, cfg)                   # v2 without scores: fails safe
    assert new is sub and line.startswith('WARNING head stage failed')


def test_encoder_dirs_single_model_or_ensemble_members(tmp_path):
    single = tmp_path / 'single'
    single.mkdir()
    (single / 'encoder.pt').write_bytes(b'x')
    assert infer.encoder_dirs(single) == [single]
    ens = tmp_path / 'ens'
    for name in ('s2', 's1', 'notes'):
        (ens / name).mkdir(parents=True)
    (ens / 's1' / 'encoder.pt').write_bytes(b'x')
    (ens / 's2' / 'encoder.pt').write_bytes(b'x')
    assert infer.encoder_dirs(ens) == [ens / 's1', ens / 's2']      # sorted members, dirs without a model skipped
    empty = tmp_path / 'empty'
    empty.mkdir()
    assert infer.encoder_dirs(empty) == [empty]                     # nothing found: the subprocess reports it


def test_run_encoder_passes_every_ensemble_member(tmp_path):
    stub = tmp_path / 'stub.py'
    stub.write_text('import sys\na = sys.argv[1:]\ni, j = a.index("--model"), a.index("--queries")\n'
                    'open(a[a.index("--out") + 1], "w").write("|".join(a[i + 1:j]))\n')
    ens = tmp_path / 'ens'
    for name in ('s1', 's2'):
        (ens / name).mkdir(parents=True)
        (ens / name / 'encoder.pt').write_bytes(b'x')
    out, reason = infer.run_encoder(stub, ens, 'q', tmp_path / 'o.txt', timeout=60)
    assert reason is None and out.read_text() == f'{ens / "s1"}|{ens / "s2"}'
