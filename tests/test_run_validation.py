import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location('casmi_run_validation',
                                               Path(__file__).resolve().parents[1] / 'scripts/run_validation.py')
rv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rv)


def test_write_rr_persists_per_config_per_holdout(tmp_path):
    rr_all = {'pop=1': {'0:m1': 1.0, '0:m2': 0.5, '1:m3': 0.0}, 'pop=2': {'0:m1': 0.25}}
    out = tmp_path / 'rr.json'
    rv.write_rr(rr_all, out)
    data = json.loads(out.read_text())
    assert data['pop=1']['0']['m2'] == 0.5 and data['pop=1']['1']['m3'] == 0.0
    assert data['pop=2']['0']['m1'] == 0.25


def test_cluster_of_uses_identity_of_truth_across_holdouts():
    import pandas as pd
    from casmi.validation import Holdout
    q1 = pd.DataFrame({'molecule_id': ['a', 'b'], 'cls': [2, 3], 'truth_smiles': ['CCO', 'CCCO']})
    q2 = pd.DataFrame({'molecule_id': ['a'], 'cls': [2], 'truth_smiles': ['OCC']})
    cl = rv.cluster_of([Holdout(queries=q1), Holdout(queries=q2)])
    assert cl['0:a'] == cl['1:a'] != cl['0:b']


def test_enc_args_refuse_enc_model_without_predictions():
    feats = ['pop', 'enc_cos', 'enc_tani']
    assert 'enc-pred' in rv.enc_args_error(feats, None)
    assert rv.enc_args_error(feats, ['p.parquet']) is None
    assert rv.enc_args_error(['pop'], None) is None
    assert 'enc-pred' in rv.enc_args_error(['pop'], ['p.parquet'])   # predictions for a model that ignores them


def test_enc_probs_for_holdout_uses_seed_of_path():
    import numpy as np
    enc = {(3, 'm1'): np.ones(4, np.float32)}
    assert rv.enc_probs_for(enc, 'data/artifacts/holdout_v2h_s3', 'm1') is enc[(3, 'm1')]
    assert rv.enc_probs_for(enc, 'data/artifacts/holdout_v2h_s3', 'm2') is None
    assert rv.enc_probs_for(enc, 'data/artifacts/holdout_v2h_s0', 'm1') is None
    assert rv.enc_probs_for(None, 'data/artifacts/holdout_v2h_s3', 'm1') is None


def test_enc_feature_names_match_ltr():
    from casmi.ltr import ENC_FEATURES
    assert tuple(ENC_FEATURES) == rv.ENC_FEATURE_NAMES
