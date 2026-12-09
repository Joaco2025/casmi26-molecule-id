"""Tests of scripts/fiora_head.py that need no FIORA install: head items, modes, the per-variant tables merge_judge
reads, strata, the paired per-stratum delta and the kernel CPU estimate."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import fiora_head as fh  # noqa: E402


def _spec(mid, adduct, ces, seed=0):
    return {'seed': seed, 'molecule_id': mid, 'adduct': adduct, 'collision_energy_ev': list(ces),
            'ms2_mzs': [50.0], 'ms2_normalized_intensities': [1.0], 'precursor_mz': 200.0}


def test_query_mode():
    assert fh.query_mode(['[M+H]+', '[M+Na]+']) == 'pos'
    assert fh.query_mode(['[M-H]-']) == 'neg'
    assert fh.query_mode(['[M+H]+', '[M-H]-']) == 'both'
    assert fh.query_mode([None]) is None and fh.query_mode([]) is None


def test_molecule_items_keeps_head_order_and_counts_missing_spectra():
    head = pd.DataFrame({'variant': ['v31'] * 3 + ['v2h'], 'seed': [0, 0, 0, 1], 'molecule_id': ['a', 'a', 'a', 'b'],
                         'smiles': ['CC', 'C', 'CCC', 'N'], 'pos': [1, 0, 2, 0]})
    sp = {('v31', 0, 'a'): pd.DataFrame([_spec('a', '[M+H]+', [20])])}
    items, missing = fh.molecule_items(head, sp)
    assert missing == 1 and len(items) == 1
    key, smiles, spectra = items[0]
    assert key == ('v31', 0, 'a') and smiles == ['C', 'CC', 'CCC'] and len(spectra) == 1


def test_variant_tables_have_the_merge_judge_columns():
    s = pd.DataFrame({'variant': ['v31', 'v2h'], 'seed': [0, 1], 'molecule_id': ['a', 'b'], 'smiles': ['C', 'N'],
                      'fio_ent': [0.4, np.nan]})
    t = fh.variant_tables(s)
    assert sorted(t) == ['v2h', 'v31'] and list(t['v31'].columns[:4]) == ['seed', 'molecule_id', 'smiles', 'fio_ent']
    assert t['v31']['fio_ent'].tolist() == [0.4]


def test_fiora_covered_molecules():
    sp = pd.DataFrame([_spec('a', '[M+H]+', [20]), _spec('a', '[M+Na]+', [20]), _spec('b', '[M+Na]+', [20]),
                       _spec('c', '[M-H]-', []), _spec('d', '[M-H]-', [30])])
    assert fh.fiora_covered(sp) == {'a', 'd'}


def test_truth_in_lib():
    libs = {'IKA': {'pluskal_ms2', 'gnps'}, 'IKB': {'gnps'}}
    assert fh.truth_in_lib(['IKA', 'IKB', 'IKC', None], libs, 'pluskal_ms2').tolist() == [True, False, False, False]


def test_strata_masks():
    ice = np.array([True, False, True, False])
    fio = np.array([True, True, False, False])
    mode = np.array(['pos', 'neg', 'both', None], dtype=object)
    plus = np.array([False, True, False, False])
    m = fh.strata_masks(ice, fio, mode, plus)
    assert m['ice:yes'].tolist() == ice.tolist() and m['ice:no'].tolist() == (~ice).tolist()
    assert m['fiora:yes'].tolist() == fio.tolist()
    assert m['mode:pos'].tolist() == [True, False, False, False] and m['mode:none'].tolist() == [False] * 3 + [True]
    assert m['pluskal_truth:yes'].tolist() == plus.tolist()
    assert m['fiora:yes&pluskal_truth:no'].tolist() == [True, False, False, False]


def test_paired_strata_delta_lives_where_rr_changed():
    n = 40
    rr = pd.DataFrame({'variant': ['v31'] * n, 'seed': [0] * 20 + [3] * 20, 'molecule_id': [str(i) for i in range(n)],
                       'cname': ['v31:c1'] * n, 'truth': [f'T{i}' for i in range(n)],
                       'rr:a': [0.5] * n, 'rr:b': [0.5] * n})
    rr.loc[:9, 'rr:b'] = 1.0                    # gain only in the first 10 molecules (seed 0)
    rr.loc[25:29, 'rr:b'] = 0.0                 # loss in seed 3: must not be seen with seeds 0-2
    masks = {'x': np.arange(n) < 10, 'y': np.arange(n) >= 10}
    out = fh.paired_strata(rr, 'rr:a', 'rr:b', masks, seeds=[0, 1, 2], n_boot=200)
    assert out['x']['n'] == 10 and out['y']['n'] == 10 and out['all']['n'] == 20
    assert abs(out['x']['class']['v31:c1']['diff'] - 0.5) < 1e-9
    assert out['y']['class']['v31:c1']['diff'] == 0.0
    assert abs(out['all']['v32']['diff'] - 0.14 * 0.25) < 1e-9


def test_cpu_estimate():
    e = fh.cpu_estimate([1.0, 2.0, 3.0], n_test_molecules=1000, covered_share=0.4, cpus=4, budget_s=700)
    assert e['cpu_s_per_covered_molecule_mean'] == 2.0
    assert e['covered_test_molecules'] == 400 and e['cpu_s_total'] == 800.0
    assert e['wall_s_on_cpus'] == 200.0 and e['fits_budget'] is True
