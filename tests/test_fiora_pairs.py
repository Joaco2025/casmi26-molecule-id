"""Tests of scripts/fiora_pairs.py that need no FIORA install (pure helpers: adduct mapping, query conditions, scoring
of predicted against observed spectra, the swap control, the z-sum combination and the pre-registered cut)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import fiora_pairs as fp  # noqa: E402


def test_fiora_mode_maps_only_supported_precursors():
    assert fp.fiora_mode('[M+H]+') == '[M+H]+'
    assert fp.fiora_mode('[M-H]-') == '[M-H]-'
    assert fp.fiora_mode('[M]+') == '[M]+'
    assert fp.fiora_mode('[M+Na]+') is None
    assert fp.fiora_mode('[M+CH2O2-H]-') is None
    assert fp.fiora_mode(None) is None


def _spec(adduct, ces, mzs=(50.0, 80.0), ints=(1.0, 0.5), prec=200.0):
    return {'adduct': adduct, 'collision_energy_ev': list(ces), 'ms2_mzs': list(mzs),
            'ms2_normalized_intensities': list(ints), 'precursor_mz': prec}


def test_query_conditions_skips_unsupported_adducts_and_missing_energy():
    sp = pd.DataFrame([_spec('[M+H]+', [20.4, 35.0]), _spec('[M+Na]+', [20.0]), _spec('[M-H]-', []),
                       _spec('[M-H]-', [float('nan'), 10.0])])
    cond = fp.query_conditions(sp)
    assert cond == [(0, '[M+H]+', [20, 35]), (3, '[M-H]-', [10])]
    assert fp.distinct_conditions(cond) == [('[M+H]+', 20), ('[M+H]+', 35), ('[M-H]-', 10)]


def test_pair_mode():
    assert fp.pair_mode([(0, '[M+H]+', [20])]) == 'pos'
    assert fp.pair_mode([(0, '[M-H]-', [20])]) == 'neg'
    assert fp.pair_mode([(0, '[M+H]+', [20]), (1, '[M-H]-', [20])]) == 'both'
    assert fp.pair_mode([]) is None


def test_score_prefers_the_matching_prediction():
    sp = pd.DataFrame([_spec('[M+H]+', [20], mzs=(50.0, 80.0, 120.0), ints=(1.0, 0.5, 0.2))])
    cond = fp.query_conditions(sp)
    preds = {('A', '[M+H]+', 20): (np.array([50.0, 80.0, 120.0, 201.0]), np.array([1.0, 0.5, 0.2, 0.9])),
             ('B', '[M+H]+', 20): (np.array([60.0, 90.0]), np.array([1.0, 0.4]))}
    res, vecs = fp.score_molecule(['A', 'B', 'C'], sp, cond, preds)
    assert res['A']['fio_ent'] == pytest.approx(1.0)   # precursor peak (>= prec - 1) is dropped, as in ICEBERG
    assert res['A']['fio_cos'] == pytest.approx(1.0)
    assert res['B']['fio_ent'] < 0.05 and res['B']['fio_cos'] == pytest.approx(0.0)
    assert np.isnan(res['C']['fio_ent']) and res['C']['fio_n'] == 0
    assert len(vecs['obs']) == 1 and set(vecs['pred']) == {'A', 'B'}


def test_score_sums_energies_of_one_spectrum_and_averages_spectra():
    sp = pd.DataFrame([_spec('[M+H]+', [10, 30], mzs=(50.0, 80.0), ints=(1.0, 1.0)),
                       _spec('[M+H]+', [10], mzs=(50.0,), ints=(1.0,))])
    cond = fp.query_conditions(sp)
    preds = {('A', '[M+H]+', 10): (np.array([50.0]), np.array([1.0])),
             ('A', '[M+H]+', 30): (np.array([80.0]), np.array([1.0]))}
    res, _ = fp.score_molecule(['A'], sp, cond, preds)
    assert res['A']['fio_n'] == 2
    assert res['A']['fio_cos'] == pytest.approx(1.0)   # 10 + 30 eV summed matches spectrum 0; 10 eV matches spectrum 1


def test_derangement_has_no_fixed_points():
    for n in (2, 3, 10, 101):
        p = fp.derangement(n, seed=0)
        assert sorted(p) == list(range(n))
        assert all(p[i] != i for i in range(n))


def test_swap_share_is_symmetric_noise():
    rng = np.random.default_rng(0)
    vecs = []
    for _ in range(400):
        obs = [fp.sparse(rng.random(5) * (rng.random(5) > 0.3), np.arange(5) * 10 + 500)]
        t = [fp.sparse(rng.random(5), np.arange(5) * 10 + 500)]
        ld = [fp.sparse(rng.random(5), np.arange(5) * 10 + 500)]
        vecs.append({'obs': obs, 'pred': {'T': t, 'L': ld}, 'truth': 'T', 'leader': 'L'})
    out = fp.swap_control(vecs, seed=0)
    assert out['n'] == 400
    assert 0.4 < out['share_ent'] < 0.6


def test_zsum_prefers_truth_when_both_signals_agree():
    df = pd.DataFrame({'ice_t': [0.6, 0.2, 0.5], 'ice_l': [0.4, 0.3, 0.5], 'fio_t': [0.7, 0.1, 0.9],
                       'fio_l': [0.5, 0.4, 0.1]})
    z = fp.zsum_share(df, 'ice', 'fio')
    assert z['n'] == 3
    assert z['share'] == pytest.approx(2 / 3)


def test_measure_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    n = 40
    pairs = pd.DataFrame({'variant': ['v31'] * n, 'seed': [0] * n, 'molecule_id': [str(i) for i in range(n)],
                          'cname': ['v31:c2p'] * n, 'rank': [2] * n, 'truth_smiles': [f'T{i}' for i in range(n)],
                          'leader_smiles': [f'L{i}' for i in range(n)], 'ice_t': rng.random(n), 'ice_l': rng.random(n)})
    pairs['ice_cov'] = np.arange(n) % 2 == 0
    pairs.loc[~pairs['ice_cov'], ['ice_t', 'ice_l']] = np.nan
    rows = []
    for i in range(n):
        for s, v in ((f'T{i}', 0.8), (f'L{i}', 0.5 if i % 4 else 0.9)):
            rows.append({'variant': 'v31', 'seed': 0, 'molecule_id': str(i), 'smiles': s, 'fio_ent': v, 'fio_cos': v,
                         'fio_n': 1, 'fio_mode': 'pos' if i % 3 else 'neg'})
    pairs.to_parquet(tmp_path / 'pairs.parquet')
    pd.DataFrame(rows).to_parquet(tmp_path / 'scores.parquet')
    out = tmp_path / 'm.json'
    fp.cmd_measure(type('A', (), {'pairs': str(tmp_path / 'pairs.parquet'), 'scores': str(tmp_path / 'scores.parquet'),
                                  'out': str(out)})())
    import json
    rep = json.loads(out.read_text())
    assert rep['table']['pooled']['all']['FIO_ENT']['share'] == pytest.approx(0.75)
    assert set(rep['by_mode']) == {'pos', 'neg'}
    # the leader beats the truth exactly when i % 4 == 0, all of them ICEBERG-covered pairs: 0.50 there, 1.0 elsewhere
    assert rep['cut'] == {'ent_ice_covered': 0.5, 'ent_not_ice_covered': 1.0, 'verdict': 'NO PASA'}
    assert rep['agreement_with_iceberg']['n'] == 20


def test_lib_strata():
    assert fp.lib_strata([True, False, True, False], [False, True, True, False]) == \
        ['truth_only', 'leader_only', 'both', 'none']


def test_cut_verdict():
    assert fp.cut_verdict(0.61, 0.56) == 'PASA'
    assert fp.cut_verdict(0.60, 0.55) == 'PASA'
    assert fp.cut_verdict(0.59, 0.70) == 'NO PASA'
    assert fp.cut_verdict(0.70, 0.54) == 'NO PASA'
    assert fp.cut_verdict(None, 0.70) == 'NO PASA'
