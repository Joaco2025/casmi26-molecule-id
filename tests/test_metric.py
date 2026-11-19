from casmi.metric import identity, std_ik14, mrr_at_k


def test_identity_ignores_stereo():
    a = identity('OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O')
    b = identity('OCC1OC(O)C(O)C(O)C1O')
    assert a == b == 'WQZGKKKJIJFFOK'


def test_identity_bad_smiles_is_none():
    assert identity('not_a_smiles(') is None
    assert identity(None) is None


def test_std_ik14_caffeine():
    assert std_ik14('CN1C=NC2=C1C(=O)N(C)C(=O)N2C') == 'RYYVLZVUVIJVGH'


def test_mrr_first_hit_only():
    truth = {'m1': 'CCO', 'm2': 'c1ccccc1', 'm3': 'CC(=O)O'}
    ranked = {'m1': ['CCO', 'OCC'], 'm2': ['CCO', 'c1ccccc1'], 'm3': ['CCN']}
    assert abs(mrr_at_k(ranked, truth) - (1 + 0.5 + 0) / 3) < 1e-9


def test_mrr_respects_k():
    truth = {'m1': 'CCO'}
    assert mrr_at_k({'m1': ['C'] * 25 + ['CCO']}, truth) == 0.0
