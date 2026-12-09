import importlib.util
from pathlib import Path

import pandas as pd

_SPEC = importlib.util.spec_from_file_location('iceberg_fuse_oof', Path(__file__).resolve().parents[1] / 'scripts/iceberg_fuse_oof.py')
fo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fo)


def test_list_rr_dedups_identities_and_cuts_at_25():
    ident = {'a': 'X', 'b': 'X', 'c': 'Y'}
    assert fo.list_rr(['a', 'b', 'c'], ident, 'Y') == 0.5     # b duplicates a
    many = [f's{i}' for i in range(30)]
    assert fo.list_rr(many, {s: s for s in many}, 's26') == 0.0
    assert fo.list_rr(['a'], ident, 'Z') == 0.0


def test_molecule_rr_iceberg_lifts_truth_without_moving_leader():
    g = pd.DataFrame({'smiles': ['a', 'b', 'c'], 'ident': ['A', 'B', 'C'], 'truth': 'C', 'cv': [3.0, 2.0, 1.0]})
    out = fo.molecule_rr(g, {'c': 1.0, 'a': 0.0, 'b': 0.0}, {'lock': (3, 10.0, True), 'free': (3, 10.0, False)})
    assert out['base'] == 1 / 3 and out['lock'] == 0.5 and out['free'] == 1.0


def test_head_rows_keeps_shortlist_or_the_largest_top():
    assert fo.head_rows([25, 50]) == 60 and fo.head_rows([50, 200]) == 200


def test_molecule_rr_with_top_beyond_shortlist_can_lift_a_deep_truth():
    n = 80
    smi = [f's{i}' for i in range(n)]
    g = pd.DataFrame({'smiles': smi, 'ident': smi, 'truth': 's70', 'cv': [float(n - i) for i in range(n)]})
    ice = {s: 0.0 for s in smi} | {'s70': 1.0}
    out = fo.molecule_rr(g, ice, {'k50': (50, 100.0, True), 'k80': (80, 100.0, True)})
    assert out['base'] == 0.0 and out['k50'] == 0.0 and out['k80'] == 0.5


def test_load_ice_merges_comma_separated_tables(tmp_path):
    a = pd.DataFrame({'seed': [0, 0], 'molecule_id': ['m', 'm'], 'smiles': ['a', 'b'], 'ice_ent': [0.3, float('nan')]})
    b = pd.DataFrame({'seed': [0], 'molecule_id': ['m'], 'smiles': ['b'], 'ice_ent': [0.7]})
    a.to_parquet(tmp_path / 'a.parquet'); b.to_parquet(tmp_path / 'b.parquet')
    ice = fo.load_ice({'v31': f'{tmp_path}/a.parquet,{tmp_path}/b.parquet'})
    assert ice[('v31', 0, 'm')] == {'a': 0.3, 'b': 0.7}


def test_load_signal_reads_another_column(tmp_path):
    a = pd.DataFrame({'seed': [0, 0], 'molecule_id': ['m', 'm'], 'smiles': ['a', 'b'], 'gla_ent': [0.3, 0.5]})
    p = tmp_path / 'g.parquet'
    a.to_parquet(p)
    out = fo.load_ice({'v31': str(p)}, col='gla_ent')
    assert out[('v31', 0, 'm')] == {'a': 0.3, 'b': 0.5}


def test_parse_mode():
    assert fo.parse_mode('blend:0.5') == ('blend', 0.5) and fo.parse_mode('gla_first') == ('gla_first', 1.0)
