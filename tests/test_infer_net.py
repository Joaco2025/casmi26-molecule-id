"""Network stage wiring of the kernel kaggle/inference_gpu_net/infer.py (= the head-stage kernel + casmi.net_stage)."""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location('casmi_infer_net', ROOT / 'kaggle/inference_gpu_net/infer.py')
infer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(infer)

FRAGS = np.array([60.05, 72.08, 85.03, 97.11, 110.06, 123.04, 140.09])
INTS = np.array([20., 35., 50., 100., 60., 40., 25.])


def _test():
    return pd.DataFrame({'molecule_id': ['a', 'b', 'c'], 'adduct': '[M+H]+', 'precursor_mz': [200.0, 214.01565, 200.0],
                         'ms2_mzs': [FRAGS, FRAGS, FRAGS + 0.5], 'ms2_normalized_intensities': [INTS, INTS, INTS]})


def _sub():
    return pd.DataFrame({'molecule_id': ['a', 'b', 'c'],
                         'smiles': ['CCO;CCCCCC;c1ccccc1O;CCN', 'c1ccccc1O;CCO;CC', 'CC;CCC']})


def _net(tmp_path, cfg):
    (tmp_path / 'net.json').write_text(json.dumps(cfg))
    net, note = infer.net_assets(tmp_path)
    assert note is None
    return net


def test_net_assets_off_without_json_or_switch(tmp_path, monkeypatch):
    assert infer.net_assets(None)[0] is None
    assert infer.net_assets(tmp_path)[0] is None                       # no net.json
    (tmp_path / 'net.json').write_text('[1]')
    assert infer.net_assets(tmp_path)[0] is None                       # not an object
    (tmp_path / 'net.json').write_text('{}')
    monkeypatch.setattr(infer, 'NET_STAGE', False)
    net, note = infer.net_assets(tmp_path)
    assert net is None and 'NET_STAGE' in note


def test_net_assets_merges_defaults_and_loads_the_module_from_the_dataset(tmp_path, monkeypatch):
    from casmi import net_stage
    net = _net(tmp_path, {'lam': 0.2})
    assert net['cfg']['lam'] == 0.2 and net['cfg']['steps'] == net_stage.STEPS and net['module'] is net_stage
    # without casmi.net_stage in the code assets the file next to net.json is used
    shutil.copy(ROOT / 'src/casmi/net_stage.py', tmp_path / 'net_stage.py')
    import builtins
    real = builtins.__import__

    def no_net(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'casmi' and fromlist and 'net_stage' in fromlist:
            raise ImportError('no net_stage in the code assets')
        return real(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, '__import__', no_net)
    net2, note = infer.net_assets(tmp_path)
    assert note is None and Path(net2['src']) == tmp_path / 'net_stage.py'


def test_run_net_stage_reorders_below_the_leader_and_logs(tmp_path):
    net = _net(tmp_path, {'lam': 1.0, 'steps': 1, 'anchors': False})
    sub = _sub()
    new, line = infer.run_net_stage(sub, _test(), None, net, elapsed=0.0)
    assert line.startswith('net stage: ') and 'leader_changes=0' in line and 'lists_changed=1' in line
    assert 'molecules=3' in line and 'edges=1' in line and 'seconds=' in line
    assert new['smiles'].iat[0].split(';')[:2] == ['CCO', 'c1ccccc1O']
    assert [s.split(';')[0] for s in new['smiles']] == [s.split(';')[0] for s in sub['smiles']]


def test_run_net_stage_fails_safe(tmp_path, monkeypatch):
    net = _net(tmp_path, {'anchors': False})
    sub = _sub()
    new, line = infer.run_net_stage(sub, _test().drop(columns=['ms2_mzs']), None, net, elapsed=0.0)
    assert new is sub and line.startswith('WARNING net stage failed')
    new, line = infer.run_net_stage(sub, _test(), None, net, elapsed=25200.0)
    assert new is sub and line.startswith('WARNING net stage skipped')

    def bad(sub, test, lib=None, cfg=None):   # a module that moves a leader must be rejected
        out = sub.copy()
        out['smiles'] = [';'.join(reversed(s.split(';'))) for s in sub['smiles']]
        return out, {'status': 'applied'}
    monkeypatch.setattr(net['module'], 'apply_stage', bad)
    new, line = infer.run_net_stage(sub, _test(), None, net, elapsed=0.0)
    assert new is sub and 'changed a leader' in line


def test_net_kernel_differs_from_the_head_kernel_only_by_the_net_stage():
    head = (ROOT / 'kaggle/inference_gpu_head/infer.py').read_text().splitlines()
    net = (ROOT / 'kaggle/inference_gpu_net/infer.py').read_text().splitlines()
    import difflib
    removed = [x for x in difflib.unified_diff(head, net, lineterm='', n=0)
               if x.startswith('-') and not x.startswith('---')]
    assert removed == ['-                overlay=_find_parent(\'overlay.json\'),']
