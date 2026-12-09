import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_SPEC = importlib.util.spec_from_file_location('rrf_two_engines', Path(__file__).resolve().parents[1] / 'scripts/rrf_two_engines.py')
rt = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rt)


def test_ident_list_dedups_drops_nan_and_cuts():
    idents = ['A', 'B', 'A', 'C', 'D']
    score = np.array([1.0, 5.0, 9.0, np.nan, 2.0])
    assert rt.ident_list(idents, score, 10) == ['A', 'B', 'D']      # A by its best row, C has no score
    assert rt.ident_list(idents, score, 2) == ['A', 'B']


def test_rrf_with_zero_weight_keeps_engine_one_order():
    assert rt.rrf_order(['A', 'B', 'C'], ['C', 'B'], w2=0.0) == ['A', 'B', 'C']


def test_rrf_lifts_what_both_engines_like_and_adds_engine_two_only_identities():
    out = rt.rrf_order(['A', 'B', 'C'], ['C', 'Z'], w2=1.0)
    assert out[0] == 'C'                       # 1/6 + 1/4 beats A's 1/4
    assert set(out) == {'A', 'B', 'C', 'Z'}


def test_lock_keeps_the_leader_of_engine_one():
    out = rt.rrf_order(['A', 'B', 'C'], ['C', 'Z'], w2=1.0, lock=True)
    assert out[0] == 'A' and out[1] == 'C'


def test_lead2_puts_the_leader_of_engine_two_second_unless_it_already_leads():
    assert rt.rrf_order(['A', 'B', 'C'], ['Z', 'B'], w2=0.0, lead2=True) == ['A', 'Z', 'B', 'C']
    assert rt.rrf_order(['A', 'B', 'C'], ['A', 'C'], w2=0.0, lead2=True) == ['A', 'B', 'C']


def test_rr_of_cuts_at_25():
    order = [f'i{i}' for i in range(30)]
    assert rt.rr_of(order, 'i1') == 0.5 and rt.rr_of(order, 'i25') == 0.0 and rt.rr_of(order, 'nope') == 0.0


def test_zsum_is_nan_where_any_signal_is_missing():
    g = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [3.0, np.nan, 1.0]})
    z = rt.zsum(g, ['a', 'b'])
    assert np.isnan(z[1]) and np.isfinite(z[0]) and np.isfinite(z[2])


def test_molecule_rr_base_equals_engine_one_and_fusion_can_rescue():
    g = pd.DataFrame({'ident': ['A', 'B', 'T'], 'truth': 'T', 'cv': [3.0, 2.0, 1.0], 'sig': [0.1, 0.2, 0.9]})
    out = rt.molecule_rr(g, {'sig': ['sig']}, {'f': ('sig', 1.0, False, False)}, m2=40)
    assert out['base'] == 1 / 3 and out['e2:sig'] == 1.0 and out['f'] > out['base']


def test_add_oof_engine_joins_the_other_ranker_by_row_and_leaves_missing_rows_nan():
    df = pd.DataFrame({'variant': ['v', 'v', 'v'], 'seed': [0, 0, 0], 'molecule_id': [1, 1, 2],
                       'smiles': ['C', 'CC', 'C'], 'cv': [0.1, 0.2, 0.3]})
    other = pd.DataFrame({'variant': ['v', 'v', 'w'], 'seed': [0, 0, 0], 'molecule_id': [1, 2, 1],
                          'smiles': ['CC', 'C', 'C'], 'cv': [9.0, 8.0, 7.0]})
    out = rt.add_oof_engine(df, 'nopop', other)
    assert out['cv'].tolist() == [0.1, 0.2, 0.3]                    # engine 1 untouched, same rows, same order
    assert np.isnan(out['oof:nopop'].iat[0]) and out['oof:nopop'].tolist()[1:] == [9.0, 8.0]
