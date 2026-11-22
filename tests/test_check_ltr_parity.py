import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location('casmi_check_ltr_parity',
                                               Path(__file__).resolve().parents[1] / 'scripts/check_ltr_parity.py')
cp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cp)


def test_validation_keys_map_holdout_index_to_seed():
    vrr = {'0': {'m1': 1.0}, '1': {'m1': 0.5}}
    got = cp.validation_keys(vrr, ['data/artifacts/holdout_v2h_s2', 'data/artifacts/holdout_v2h_s4'], 'honest')
    assert got == {'honest:2:m1': 1.0, 'honest:4:m1': 0.5}


def test_diff_report_counts_differences_per_class():
    d = {'k1': 1.0, 'k2': 0.5, 'k3': 0.0}
    v = {'k1': 1.0, 'k2': 0.25, 'k4': 1.0}
    rep = cp.diff_report(d, v, {'k1': 'c1', 'k2': 'c2', 'k3': 'c2'})
    assert rep['n_common'] == 2 and rep['n_diff'] == 1
    assert rep['only_dataset'] == ['k3'] and rep['only_validation'] == ['k4']
    assert rep['by_class']['c2'] == {'n': 1, 'n_diff': 1, 'mrr_dataset': 0.5, 'mrr_validation': 0.25}
    assert rep['examples'][0]['key'] == 'k2'
