import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location('partition_check',
                                              Path(__file__).resolve().parents[1] / 'scripts' / 'partition_check.py')
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)
check = pc.check


def sub(rows):
    return pd.DataFrame(rows, columns=['molecule_id', 'smiles'])


PROD = sub([('m1', 'CCO;CCN'), ('m2', 'c1ccccc1;CC'), ('m3', 'CCCl;CCBr'), ('m4', 'CC(=O)O')])
TRUTH = {'m1': 'OCC', 'm2': 'CC', 'm3': 'CCI', 'm4': 'CC(=O)O'}


def test_check_counts_parity_and_additivity():
    diag = sub([('m1', 'CCO;CCN'), ('m2', 'C'), ('m3', 'CCCl;CCBr'), ('m4', 'C')])
    comp = sub([('m1', 'C'), ('m2', 'c1ccccc1;CC'), ('m3', 'C'), ('m4', 'CC(=O)O')])
    r = check(diag, PROD, complement=comp, truth=TRUTH)
    assert (r['answered'], r['placeholder']) == (2, 2)
    assert r['answered_identical'] == 2 and r['answered_differs'] == 0
    assert r['placeholder_only_C'] and r['placeholder_hits_truth'] == 0
    assert r['complement_overlap'] == 0 and r['complement_union'] == 4
    assert abs(r['mrr_prod'] - (1 + 0.5 + 0 + 1) / 4) < 1e-12
    assert abs(r['mrr_diag'] - 1 / 4) < 1e-12
    assert abs(r['mrr_diag'] + r['mrr_prod_rest'] - r['mrr_prod']) < 1e-12


def test_check_flags_a_changed_answered_list_and_overlap():
    diag = sub([('m1', 'CCN;CCO'), ('m2', 'C'), ('m3', 'C'), ('m4', 'C')])
    comp = sub([('m1', 'CCO;CCN'), ('m2', 'C'), ('m3', 'CCCl;CCBr'), ('m4', 'C')])
    r = check(diag, PROD, complement=comp)
    assert r['answered_differs'] == 1 and r['differs_ids'] == ['m1']
    assert r['complement_overlap'] == 1 and r['complement_union'] == 2
    assert 'mrr_prod' not in r
