import gzip
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_SPEC = importlib.util.spec_from_file_location('curated_channel',
                                               Path(__file__).resolve().parents[1] / 'scripts/curated_channel.py')
cc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cc)


def test_ik14_of_takes_first_block_and_rejects_junk():
    assert cc.ik14_of('BQOFWKZOCNGFEC-BDAKNGLRSA-N') == 'BQOFWKZOCNGFEC'
    assert cc.ik14_of(' bqofwkzocngfec ') == 'BQOFWKZOCNGFEC'
    assert cc.ik14_of('') is None and cc.ik14_of(None) is None and cc.ik14_of(float('nan')) is None
    assert cc.ik14_of('SHORT-X') is None


def test_chebi_inchikeys_reads_the_line_after_the_tag(tmp_path):
    p = tmp_path / 'c.sdf.gz'
    with gzip.open(p, 'wt') as f:
        f.write('mol\n> <ChEBI ID>\nCHEBI:1\n\n> <INCHIKEY>\nBQOFWKZOCNGFEC-BDAKNGLRSA-N\n\n$$$$\n'
                'mol\n> <ChEBI ID>\nCHEBI:2\n\n$$$$\nmol\n> <INCHIKEY>\nINCSWYKICIYAHB-UHFFFAOYSA-N\n\n$$$$\n')
    assert cc.chebi_ik14(p) == {'BQOFWKZOCNGFEC', 'INCSWYKICIYAHB'}


def test_lotus_counts_are_distinct_refs_and_orgs_per_first_block():
    df = pd.DataFrame({'structure_inchikey': ['AAAAAAAAAAAAAA-X-N', 'AAAAAAAAAAAAAA-Y-N', 'AAAAAAAAAAAAAA-X-N',
                                              'BBBBBBBBBBBBBB-X-N'],
                       'organism_name': ['o1', 'o2', 'o1', 'o3'], 'reference_doi': ['d1', 'd1', 'd2', None]})
    out = cc.lotus_counts(df).set_index('ik14')
    assert out.loc['AAAAAAAAAAAAAA', 'lotus_refs'] == 2 and out.loc['AAAAAAAAAAAAAA', 'lotus_orgs'] == 2
    assert out.loc['BBBBBBBBBBBBBB', 'lotus_refs'] == 0 and out.loc['BBBBBBBBBBBBBB', 'lotus_orgs'] == 1


def test_membership_table_unions_sets():
    lc = pd.DataFrame({'ik14': ['A'], 'lotus_refs': [3], 'lotus_orgs': [2]})
    t = cc.membership_table({'pcl': {'A', 'B'}, 'chebi': {'C'}, 'lmsd': set()}, lc).set_index('ik14')
    assert sorted(t.index) == ['A', 'B', 'C']
    assert t.loc['A'].tolist() == [True, True, False, False, 3, 2]
    assert t.loc['C', 'in_chebi'] and not t.loc['C', 'in_lotus'] and t.loc['C', 'lotus_refs'] == 0


def test_identity_rows_collapse_by_best_cv_and_or_the_flags():
    g = pd.DataFrame({'ident': ['A', 'B', 'A', 'C'], 'cv': [1.0, 3.0, 2.0, 0.5],
                      'f': [True, False, False, False]})
    out = cc.identity_rows(g, ['f'])
    assert out['ident'].tolist() == ['B', 'A', 'C'] and out['cv'].tolist() == [3.0, 2.0, 0.5]
    assert out['f'].tolist() == [False, True, False]


def test_hard_order_free_and_locked():
    f = np.array([False, True, False, True])
    assert cc.hard_order(f, lock=False).tolist() == [1, 3, 0, 2]
    assert cc.hard_order(f, lock=True).tolist() == [0, 1, 3, 2]


def test_soft_order_adds_bonus_and_keeps_rank_one_when_locked():
    z = np.array([2.0, 1.0, 0.5])
    b = np.array([0.0, 0.0, 2.0])
    assert cc.soft_order(z, b, lock=False).tolist() == [2, 0, 1]
    assert cc.soft_order(z, b, lock=True).tolist() == [0, 2, 1]
    assert cc.soft_order(z, np.zeros(3), lock=False).tolist() == [0, 1, 2]


def test_gate_order_lets_only_clear_winners_above_the_best_curated():
    z = np.array([3.0, 1.2, 1.0, 0.0])
    f = np.array([False, False, True, False])
    # best curated is idx 2 (z=1.0); with m=1 only idx 0 (3.0 > 2.0) stays above it
    assert cc.gate_order(z, f, 1.0, lock=False).tolist() == [0, 2, 1, 3]
    assert cc.gate_order(z, f, 2.5, lock=False).tolist() == [2, 0, 1, 3]
    assert cc.gate_order(z, f, 2.5, lock=True).tolist() == [0, 2, 1, 3]
    assert cc.gate_order(z, np.zeros(4, bool), 1.0, lock=False).tolist() == [0, 1, 2, 3]


def test_zscore_and_rr():
    z = cc.zscore(np.array([1.0, 2.0, 3.0]))
    assert np.isclose(z.mean(), 0) and np.isclose(z.std(), 1)
    assert cc.zscore(np.array([5.0, 5.0])).tolist() == [0.0, 0.0]
    assert cc.rr(['a', 'b'], 'b') == 0.5 and cc.rr(['a'] * 30 + ['b'], 'b') == 0.0
