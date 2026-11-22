import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_SPEC = importlib.util.spec_from_file_location('denovo_infer', Path(__file__).resolve().parents[1] / 'scripts/denovo_infer.py')
dn = importlib.util.module_from_spec(_SPEC)
sys.modules['denovo_infer'] = dn   # worker functions are pickled by module name
_SPEC.loader.exec_module(dn)


def fake_decode(probs, formulas, n_return):
    if formulas == ['BOOM']:
        raise RuntimeError('decoder failure')
    if formulas == ['SLOW']:
        time.sleep(3)
    return [(f'C{"C" * i}', -float(i), formulas[0]) for i in range(n_return)]


def test_decode_requests_collects_rows_skips_failures_and_respects_budget():
    req = pd.DataFrame({'seed': -1, 'molecule_id': ['a', 'b', 'c'], 'targets': ['C2H6', 'BOOM', 'C3H8']})
    probs = {(-1, m): np.zeros(4, np.float32) for m in 'abc'}
    out, status = dn.decode_requests(req, probs, fake_decode, n_return=2, workers=1, budget=60)
    assert set(out['molecule_id']) == {'a', 'c'} and len(out) == 4
    assert list(out.columns) == ['seed', 'molecule_id', 'smiles', 'lp', 'formula']
    assert status['failed'] == ['b'] and status['n_done'] == 2
    slow = pd.DataFrame({'seed': -1, 'molecule_id': ['s1', 's2', 's3'], 'targets': ['SLOW'] * 3})
    probs = {(-1, m): np.zeros(4, np.float32) for m in ('s1', 's2', 's3')}
    t0 = time.time()
    out, status = dn.decode_requests(slow, probs, fake_decode, n_return=1, workers=1, budget=1.0)
    assert time.time() - t0 < 6 and status['timed_out'] and status['n_done'] < 3


def test_requests_without_probs_or_targets_are_skipped():
    req = pd.DataFrame({'seed': -1, 'molecule_id': ['a', 'b'], 'targets': ['C2H6', '']})
    out, status = dn.decode_requests(req, {}, fake_decode, n_return=1, workers=1, budget=10)
    assert len(out) == 0 and status['n_skipped'] == 2


def test_script_never_imports_torch_at_module_level():
    src = (Path(__file__).resolve().parents[1] / 'scripts/denovo_infer.py').read_text()
    assert '\nimport torch' not in src and '\nfrom casmi.generator' not in src
