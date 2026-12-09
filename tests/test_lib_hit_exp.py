"""Experiment 1 (gate: no PubChem-only candidates when a strong library hit exists) and the paired out-of-fold
comparison of scripts/lib_hit_exp.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_pubchem_only_mask():
    from lib_hit_exp import pubchem_only
    m = pubchem_only(in_coconut=np.array([0, 1, 0, 0, 0]), is_generated=np.array([0, 0, 1, 0, 0]),
                     lib_cos=np.array([0.0, 0.0, 0.0, 0.4, np.nan]))
    assert m.tolist() == [True, False, False, False, True]


def test_gate_scores_demotes_only_in_gated_molecules_and_keeps_order():
    from lib_hit_exp import gate_scores
    key = np.array(['m1'] * 4 + ['m2'] * 3)
    score = np.array([4.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0])
    only_pc = np.array([True, False, True, False, True, False, False])
    best = {'m1': 0.95, 'm2': 0.50}
    out = gate_scores(score, key, only_pc, best, tau=0.90)
    o1 = np.argsort(-out[:4], kind='stable')
    assert o1.tolist() == [1, 3, 0, 2]              # non-PubChem-only first, demoted rows keep their order
    assert out[4:].tolist() == [3.0, 2.0, 1.0]       # best hit 0.50 < tau: untouched


def test_pair_report_filters_seeds_and_strata():
    from lib_hit_exp import pair_report
    keys = [f'v31:{s}:m{i}' for s in (0, 3) for i in range(4)]
    ra = {k: 0.5 for k in keys}
    rb = {k: (1.0 if k.startswith('v31:0') and k.endswith(('m0', 'm1')) else 0.5) for k in keys}
    cname = {k: 'v31:c1' for k in keys}
    truth = {k: k for k in keys}
    strata = {'hit': {k for k in keys if k.endswith(('m0', 'm1'))}}
    rep = pair_report(ra, rb, cname, truth, seeds=[0], strata=strata, n_boot=200)
    assert rep['n'] == 4
    assert rep['by_class']['v31:c1']['d']['diff'] == pytest.approx(0.25)
    assert rep['v32']['diff'] == pytest.approx(0.14 * 0.25)
    # strata: contribution to v3.2 (B replaced by A outside the stratum), so the strata add up to the total
    assert rep['strata']['hit']['v32']['diff'] == pytest.approx(0.14 * 0.25)
    assert rep['strata']['not_hit']['v32']['diff'] == pytest.approx(0.0)
    assert rep['strata']['hit']['by_class']['v31:c1']['n'] == 2
    assert rep['strata']['hit']['by_class']['v31:c1']['diff_in'] == pytest.approx(0.5)   # mean inside the stratum


def test_gate_rr_takes_reference_inside_and_candidate_outside():
    from lib_hit_exp import gate_rr
    ra = {'v:0:a': 0.5, 'v:0:b': 0.5, 'v:0:c': 1.0}
    rb = {'v:0:a': 1.0, 'v:0:b': 0.25, 'v:0:d': 1.0}
    out = gate_rr(ra, rb, hit={'v:0:a'})
    assert out == {'v:0:a': 0.5, 'v:0:b': 0.25}          # a: hit -> reference; b: no hit -> candidate; c, d: unpaired


def test_rr_by_molecule_matches_list_rr():
    from lib_hit_exp import rr_by_molecule
    df = pd.DataFrame({'variant': ['v'] * 3 + ['v'] * 2, 'seed': [0] * 5, 'molecule_id': ['a'] * 3 + ['b'] * 2,
                       'ident': ['X', 'T', 'Y', 'Z', 'Z'], 'truth': ['T'] * 3 + ['Q'] * 2})
    rr = rr_by_molecule(df, np.array([3.0, 2.0, 1.0, 1.0, 0.5]))
    assert rr == {'v:0:a': 0.5, 'v:0:b': 0.0}


def test_parse_perm_groups_keeps_present_features_only():
    from ltr_union_cv import parse_perm_groups
    g = parse_perm_groups('ent=lib_ent_max+lib_ent_mean,nspec=lib_nspec,ghost=zz', ['lib_ent_max', 'lib_ent_mean',
                                                                                    'lib_nspec', 'pop'])
    assert g == {'ent': ['lib_ent_max', 'lib_ent_mean'], 'nspec': ['lib_nspec']}


def test_perm_reports_are_permuted_minus_intact():
    from lib_hit_exp import perm_reports
    keys = [f'v31:0:m{i}' for i in range(4)]
    rr = {k: 1.0 for k in keys}
    rr_perm = {'ent': {k: (0.5 if k.endswith('m0') else 1.0) for k in keys}}
    rep = perm_reports(rr, rr_perm, {k: 'v31:c1' for k in keys}, {k: k for k in keys}, seeds=[0], n_boot=100)
    assert rep['ent']['by_class']['v31:c1']['d']['diff'] == -0.125
