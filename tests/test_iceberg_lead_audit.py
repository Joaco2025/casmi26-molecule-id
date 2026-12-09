import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location('iceberg_lead_audit', Path(__file__).resolve().parents[1] / 'scripts/iceberg_lead_audit.py')
la = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(la)


def test_lead_transitions_counts_lost_and_gained_leaders_per_class():
    cls_of = {'a': 'c1', 'b': 'c1', 'c': 'c2', 'd': 'c2', 'e': 'c2'}
    locked = {'a': 1.0, 'b': 0.5, 'c': 1.0, 'd': 0.0, 'e': 0.25}
    free = {'a': 0.5, 'b': 1.0, 'c': 1.0, 'd': 0.0, 'e': 0.5}
    t = la.lead_transitions(locked, free, cls_of)
    assert t['c1'] == {'n': 2, 'lost': 1, 'gained': 1, 'lost_pts': 0.5, 'gained_pts': 0.5, 'other_pts': 0.0}
    assert t['c2'] == {'n': 3, 'lost': 0, 'gained': 0, 'lost_pts': 0.0, 'gained_pts': 0.0, 'other_pts': 0.25}


def test_leader_changed_compares_first_rows_of_locked_and_free_orders():
    import pandas as pd
    g = pd.DataFrame({'smiles': ['a', 'b', 'c'], 'ident': ['A', 'B', 'C'], 'truth': 'C', 'cv': [3.0, 2.0, 1.0]})
    assert la.leader_changed(g, {'c': 1.0, 'a': 0.0, 'b': 0.0}, 3, 10.0) is True
    assert la.leader_changed(g, {'a': 1.0, 'b': 0.0, 'c': 0.0}, 3, 10.0) is False
