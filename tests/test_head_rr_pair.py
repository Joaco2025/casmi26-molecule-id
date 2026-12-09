import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('head_rr_pair', Path(__file__).resolve().parents[1] / 'scripts' / 'head_rr_pair.py')
hp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hp)


def table(rows, col):
    return pd.DataFrame(rows, columns=['variant', 'seed', 'molecule_id', 'cname', 'truth', col])


def test_pair_joins_by_molecule_keeps_seeds_and_reports_b_minus_a_per_class():
    a = table([('v2h', 3, 1, 'v2h:c2', 'K1', 0.5), ('v2h', 3, 2, 'v2h:c2', 'K2', 0.0),
               ('v31', 4, 1, 'v31:c1', 'K3', 1.0), ('v31', 0, 9, 'v31:c1', 'K4', 0.0),
               ('v31', 3, 7, 'v31:c1', 'K5', 0.0)], 'rr:x')
    b = table([('v31', 4, 1, 'v31:c1', 'K3', 0.5), ('v2h', 3, 2, 'v2h:c2', 'K2', 1.0),
               ('v2h', 3, 1, 'v2h:c2', 'K1', 0.5), ('v31', 0, 9, 'v31:c1', 'K4', 1.0)], 'rr:y')
    rep = hp.pair(a, b, 'rr:x', 'rr:y', seeds=[3, 4], key='k', n_boot=50)
    assert rep['n'] == 3                                   # seed 0 filtered out, molecule 7 absent from b
    assert rep['by_class']['v2h:c2']['k']['diff'] == pytest.approx(0.5)
    assert rep['by_class']['v31:c1']['k']['diff'] == pytest.approx(-0.5)
    assert rep['by_class']['v2h:c2']['a'] == pytest.approx(0.25)
    assert rep['v32']['diff'] == pytest.approx(0.17 * 0.5 - 0.14 * 0.5)


def test_pair_without_seeds_uses_every_common_molecule():
    a = table([('v2h', 0, 1, 'v2h:c2', 'K1', 0.0), ('v2h', 3, 1, 'v2h:c2', 'K1', 0.0)], 'rr:x')
    rep = hp.pair(a, a.assign(**{'rr:x': 1.0}), 'rr:x', 'rr:x', n_boot=20)
    assert rep['n'] == 2 and rep['by_class']['v2h:c2']['b_vs_a']['diff'] == pytest.approx(1.0)
