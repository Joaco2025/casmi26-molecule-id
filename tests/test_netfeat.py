import numpy as np
import pandas as pd
import pytest


def _queries():
    # m1 and m2: same fragments, precursors 300 / 314 (m2 = m1 + CH2, every peak above 100 shifted too)
    # m3: unrelated peaks; m4: same as m1 but negative mode (must not link to positive spectra)
    base = np.array([91.05, 105.07, 150.0, 210.1, 250.2])
    it = np.array([10., 30., 100., 50., 20.])
    rows = [
        ('m1', base, it, 300.0, 'positive'),
        ('m2', np.where(base > 140, base + 14.016, base), it, 314.016, 'positive'),
        ('m3', np.array([55.0, 67.1, 120.3, 180.9, 199.4]), it, 290.0, 'positive'),
        ('m4', base, it, 300.0, 'negative'),
        ('m1', np.array([]), np.array([]), 300.0, 'positive'),            # empty spectrum is ignored
    ]
    return pd.DataFrame({'molecule_id': [r[0] for r in rows], 'ms2_mzs': [r[1] for r in rows],
                         'ms2_normalized_intensities': [r[2] for r in rows], 'precursor_mz': [r[3] for r in rows],
                         'ionization_mode': [r[4] for r in rows]})


def test_spectral_network_links_analogs_only_within_mode():
    from casmi.netfeat import spectral_network
    net = spectral_network(_queries(), threshold=0.6, min_matched=3)
    assert set(net) == {'m1', 'm2', 'm3', 'm4'}
    assert [j for j, _ in net['m1']] == ['m2'] and [j for j, _ in net['m2']] == ['m1']
    assert net['m1'][0][1] == pytest.approx(1.0, abs=1e-6)
    assert net['m3'] == [] and net['m4'] == []


def test_spectral_network_min_matched_and_threshold():
    from casmi.netfeat import spectral_network
    assert spectral_network(_queries(), threshold=0.6, min_matched=6)['m1'] == []
    assert spectral_network(_queries(), threshold=1.01, min_matched=1)['m1'] == []


def _fps(smiles):
    from casmi.fingerprints import morgan_packed
    return morgan_packed(smiles)


def test_net_features_values():
    from casmi.fingerprints import tanimoto_matrix
    from casmi.netfeat import net_features
    cands = {'a': _fps(['CCCCCCO', 'c1ccccc1O', 'CCN']), 'b': _fps(['CCCCCCO']), 'c': _fps(['CC'])}
    tops = {'a': _fps(['CCN', 'CCC', 'CCCC']), 'b': _fps(['c1ccccc1O', 'CCCCCCO', 'CCC']), 'c': _fps(['CCO'])}
    conf = {'a': 0.0, 'b': 0.9, 'c': 0.5}
    network = {'a': [('b', 0.8)], 'b': [('a', 0.8)], 'c': []}
    out = net_features(cands, tops, conf, network, n_top=3)
    fa = out['a']
    assert fa['net_n'].tolist() == [1, 1, 1] and fa['net_mcos_max'].tolist() == pytest.approx([0.8] * 3)
    t1 = tanimoto_matrix(tops['b'][:1], cands['a'])[0]
    t3 = tanimoto_matrix(tops['b'], cands['a']).max(0)
    assert fa['net_t1_max'] == pytest.approx(t1) and fa['net_t1_max'][1] == pytest.approx(1.0)
    assert fa['net_t3_max'] == pytest.approx(t3) and fa['net_t3_max'][0] == pytest.approx(1.0)
    assert fa['net_vote'] == pytest.approx(0.8 * t1)
    assert fa['net_conf_t1'] == pytest.approx(0.9 * t1)
    fc = out['c']   # no neighbour: zeros
    for col in ('net_n', 'net_mcos_max', 'net_t1_max', 'net_t3_max', 'net_vote', 'net_conf_t1'):
        assert fc[col].tolist() == [0.0]


def test_query_set_features_from_rule_frames():
    from casmi.netfeat import NET_BASE, query_set_features
    q = _queries()
    smi = {'m1': ['CCCCCCO', 'CCN'], 'm2': ['c1ccccc1O', 'CCCCCCO', 'CCC'], 'm3': ['CC'], 'm4': ['CCO']}
    frames = {}
    for mid, s in smi.items():
        fr = pd.DataFrame({'smiles': s[::-1], 'lib_cos': 0.0, 'rule_rank': np.arange(len(s), dtype=float)[::-1]})
        fr = fr.sort_values('rule_rank').reset_index(drop=True)
        fr['fp_row'] = np.arange(len(fr))[::-1]                 # fps stored in a different order
        fr.attrs['fps'] = _fps(fr['smiles'].tolist()[::-1])
        frames[mid] = ([], fr)
    frames['m2'] = (['CCCCCCCO'], frames['m2'][1])             # library hit first: neighbour's top-1
    out = query_set_features(q, frames, threshold=0.6, min_matched=3)
    assert set(out) == set(smi)
    for mid, (_, fr) in frames.items():
        assert list(out[mid].columns) == NET_BASE and len(out[mid]) == len(fr)
    from casmi.fingerprints import tanimoto_matrix
    want = tanimoto_matrix(_fps(['CCCCCCCO']), _fps(frames['m1'][1]['smiles'].tolist()))[0]
    assert out['m1']['net_t1_max'].to_numpy() == pytest.approx(want)
    assert (out['m3']['net_n'] == 0).all()


def test_net_feature_names_exclude_in_train():
    from casmi.netfeat import NET_BASE, NET_FEATURES
    assert set(NET_BASE) <= set(NET_FEATURES)
    assert not any('train' in f for f in NET_FEATURES)


# ---- scripts/ltr_sweep_net.py ----
import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location('casmi_ltr_sweep_net',
                                               Path(__file__).resolve().parents[1] / 'scripts/ltr_sweep_net.py')


def _net_script():
    m = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(m)
    return m


def test_dataset_frames_slices_rows_and_fps_per_seed():
    sn = _net_script()
    rows = pd.DataFrame({'seed': [0, 0, 1, 0, 1], 'molecule_id': ['a', 'a', 'a', 'b', 'a'],
                         'smiles': ['CCO', 'CCN', 'CCC', 'CCCl', 'CCCC'], 'lib_cos': [0.9, 0.0, 0.0, 0.1, 0.2]})
    fps = _fps(rows['smiles'].tolist())
    mols = pd.DataFrame({'seed': [0, 0, 0, 1], 'molecule_id': ['a', 'b', 'c', 'a'], 'first': ['CCO', '', None, '']})
    frames, pos = sn.dataset_frames(rows, fps, mols, 0)
    assert set(frames) == {'a', 'b', 'c'}
    first, fr = frames['a']
    assert first == ['CCO'] and fr['smiles'].tolist() == ['CCO', 'CCN'] and pos['a'].tolist() == [0, 1]
    assert np.array_equal(fr.attrs['fps'], fps[[0, 1]])
    assert len(frames['c'][1]) == 0 and pos['c'].size == 0 and frames['c'][1].attrs['fps'].shape == (0, 32)
    f1, _ = sn.dataset_frames(rows, fps, mols, 1)
    assert f1['a'][1]['smiles'].tolist() == ['CCC', 'CCCC']


def test_drop_same_ident_removes_only_shared_truth_pairs():
    sn = _net_script()
    net = {'a': [('b', 0.9), ('c', 0.7)], 'b': [('a', 0.9)], 'c': [('a', 0.7)]}
    out = sn.drop_same_ident(net, {'a': 'X', 'b': 'X', 'c': 'Y'})
    assert out == {'a': [('c', 0.7)], 'b': [], 'c': [('a', 0.7)]}


def test_top_prefix_matches_assemble_and_stops_early(monkeypatch):
    from casmi import netfeat
    from casmi.ranker import assemble
    first = ['OCC', 'CCO']                    # same identity twice
    ordered = ['CCN', 'CCO', 'CCC', 'CCCC', 'CCCl'] + ['C' * i for i in range(5, 60)]
    assert netfeat.top_prefix(first, ordered, 3) == assemble(first, ordered)[:3]
    calls = []
    real = netfeat.identity
    monkeypatch.setattr(netfeat, 'identity', lambda s: calls.append(s) or real(s))
    netfeat.top_prefix(first, ordered, 3)
    assert len(calls) <= 5                    # never canonicalises the whole shortlist
