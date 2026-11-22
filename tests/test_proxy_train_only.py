import importlib.util
from pathlib import Path

import pandas as pd

_SPEC = importlib.util.spec_from_file_location('casmi_proxy_train_only',
                                               Path(__file__).resolve().parents[1] / 'scripts/proxy_train_only.py')
px = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(px)


def test_summarize_splits_truths_by_proxy():
    rows = pd.DataFrame({'seed': 0, 'molecule_id': ['a', 'a', 'b', 'b', 'c'],
                         'label': [0, 1, 1, 0, 0],
                         'in_pool': [1, 1, 1, 0, 1], 'log_nsid': [0, 0, 1.2, 0, 0], 'log_npmid': [0, 0, 0, 0, 0],
                         'in_coconut': [0, 0, 0, 0, 1]})
    mols = pd.DataFrame({'seed': 0, 'molecule_id': ['a', 'b', 'c'], 'cls': [2, 2, 2]})
    rr = {'ltr': {'0:a': 1.0, '0:b': 0.5, '0:c': 0.0}, 'rule': {'0:a': 0.5, '0:b': 0.5, '0:c': 0.0}}
    out = px.summarize(rows, mols, rr, k=1)
    assert out['rows_proxy'] == 2 and out['rows_k'] == 3
    t = out['truths']['c2']
    assert t['proxy'] == {'n': 1, 'mrr_ltr': 1.0, 'mrr_rule': 0.5}
    assert t['other']['n'] == 1 and t['absent']['n'] == 1
