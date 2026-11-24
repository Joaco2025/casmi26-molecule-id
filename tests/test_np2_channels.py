import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from np2_channels import channel_rr, summarise  # noqa: E402


def _cands():
    return pd.DataFrame({
        'seed': 0, 'molecule_id': 'm', 'base_rank': [0, 1, 2, 3], 'is_truth': [False, False, True, False],
        'in_coconut': [0.0, 1.0, 1.0, 0.0], 'base_score': [4.0, 3.0, 2.0, 1.0], 'enc_cos': [0.1, 0.2, 0.9, 0.3],
        'pop': [9.0, 1.0, 1.0, 0.0], 'mass_err_ppm': [0.0, 5.0, -1.0, 2.0], 'formula': ['A', 'B', 'B', 'B']})


def test_channel_rr_orders_by_the_column_and_breaks_ties_by_base_rank():
    g = _cands()
    assert channel_rr(g, 'enc_cos', 1) == (1.0, 1)
    assert channel_rr(g, 'base_score', 1) == (1.0 / 3, 3)
    assert channel_rr(g, 'pop', 1) == (1.0 / 3, 3)   # tie with row 1 at pop 1.0: base rank decides


def test_summarise_reports_sets_and_formula_of_the_wrong_winner():
    mols = pd.DataFrame({'seed': [0], 'molecule_id': ['m'], 'cls': [2], 'rr_base': [1.0 / 3]})
    r = summarise(_cands(), mols)
    assert r['truth_in_rows'] == 1.0 and r['winner_same_formula_when_wrong'] == 0.0
    assert r['sets']['coconut']['channels']['base_score']['mrr'] == 0.5      # rows 1 and 2 only
    assert r['sets']['truth_formula']['channels']['enc_cos']['mrr'] == 1.0
    assert r['sets']['all']['channels']['abs_mass_err']['mrr'] == 0.5        # |err|: 0, 1, 2, 5 -> truth second
