import json

import numpy as np
import pandas as pd

from casmi import iceberg_stage as st

SMI = ['CCO', 'CCN', 'CCC', 'CCCl', 'CCBr', 'CCS', 'CCCO', 'CCCN']


def _rec(mid='m1', first=(), n=6, scores=None):
    return {'molecule_id': mid, 'first': list(first), 'smiles': SMI[:n],
            'score': list(scores if scores is not None else np.linspace(5, 0, n))}


def test_fused_order_lock_first_keeps_leader_and_reorders_the_rest():
    rec = _rec(n=4, scores=[4.0, 3.0, 2.0, 1.0])
    ice = {'CCO': 0.0, 'CCN': 0.0, 'CCC': 0.0, 'CCCl': 1.0}   # only the last row looks like the spectrum
    order = st.fused_order(rec, ice, top=4, lam=10.0, lock_first=True)
    assert order[0] == 'CCO'            # the leader never moves
    assert order[1] == 'CCCl'           # the ICEBERG favourite jumps to rank 2


def test_fused_order_without_lock_can_change_leader():
    rec = _rec(n=4, scores=[4.0, 3.0, 2.0, 1.0])
    ice = {'CCO': 0.0, 'CCN': 0.0, 'CCC': 0.0, 'CCCl': 1.0}
    assert st.fused_order(rec, ice, top=4, lam=10.0, lock_first=False)[0] == 'CCCl'


def test_fused_order_rows_beyond_top_keep_base_order_below_head():
    rec = _rec(n=6, scores=[6, 5, 4, 3, 2, 1])
    ice = {s: 1.0 for s in SMI}
    ice['CCS'] = 100.0   # outside the head (top 4): must not move
    order = st.fused_order(rec, ice, top=4, lam=1.0, lock_first=True)
    assert order[4:] == ['CCBr', 'CCS']


def test_fused_order_missing_scores_keep_base_order():
    rec = _rec(n=5)
    assert st.fused_order(rec, {}, top=5, lam=1.0, lock_first=True) == SMI[:5]
    nan = {s: float('nan') for s in SMI}
    assert st.fused_order(rec, nan, top=5, lam=1.0, lock_first=True) == SMI[:5]


def test_final_list_puts_prefix_first_and_dedups():
    rec = _rec(first=['OCC'], n=4, scores=[4, 3, 2, 1])   # OCC is CCO: deduplicated by identity
    out = st.final_list(rec, {}, top=4, lam=1.0, lock_first=True)
    assert out[0] == 'OCC' and 'CCO' not in out and len(out) == 4


def test_head_frame_has_export_schema():
    recs = [_rec('m1', n=3), _rec('m2', n=5)]
    df = st.head_frame(recs, top=4)
    assert list(df.columns[:4]) == ['seed', 'molecule_id', 'smiles', 'base_rank']
    assert len(df) == 3 + 4 and df.groupby('molecule_id')['base_rank'].max().to_dict() == {'m1': 2, 'm2': 3}


def test_spectra_frame_adds_seed_and_keeps_needed_columns():
    test = pd.DataFrame({'molecule_id': ['m1'], 'adduct': ['[M+H]+'], 'precursor_mz': [100.0],
                         'collision_energy_ev': [[20.0]], 'ms2_mzs': [[50.0]], 'ms2_normalized_intensities': [[1.0]],
                         'extra': [1]})
    sp = st.spectra_frame(test)
    assert (sp['seed'] == 0).all() and 'extra' not in sp


def test_apply_stage_rewrites_only_scored_molecules():
    sub = pd.DataFrame({'molecule_id': ['m1', 'm2'], 'smiles': ['CCO;CCN;CCC;CCCl', 'X']})
    recs = [_rec('m1', n=4, scores=[4, 3, 2, 1])]
    ice = pd.DataFrame({'seed': 0, 'molecule_id': 'm1', 'smiles': SMI[:4], 'ice_ent': [0, 0, 0, 1.0]})
    new, stats = st.apply_stage(sub, recs, ice, {'top': 4, 'lam': 10.0, 'lock_first': True})
    assert new.loc[0, 'smiles'].split(';')[:2] == ['CCO', 'CCCl']
    assert new.loc[1, 'smiles'] == 'X'
    assert stats['changed'] == 1 and stats['molecules'] == 1


def test_apply_stage_skips_record_whose_list_differs_from_submission():
    # the dump must describe the list that was submitted; otherwise the molecule is left alone
    sub = pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['C']})
    recs = [_rec('m1', n=4, scores=[4, 3, 2, 1])]
    ice = pd.DataFrame({'seed': 0, 'molecule_id': 'm1', 'smiles': SMI[:4], 'ice_ent': [0, 0, 0, 1.0]})
    new, stats = st.apply_stage(sub, recs, ice, {'top': 4, 'lam': 10.0, 'lock_first': True})
    assert new.loc[0, 'smiles'] == 'C' and stats['mismatch'] == 1


def test_read_dumps_roundtrip(tmp_path):
    (tmp_path / 'dump_1.jsonl').write_text(json.dumps(_rec('m1')) + '\n' + json.dumps(_rec('m2')) + '\n')
    (tmp_path / 'dump_2.jsonl').write_text(json.dumps(_rec('m1', n=3)) + '\n')   # last one written wins
    recs = st.read_dumps(tmp_path)
    assert sorted(r['molecule_id'] for r in recs) == ['m1', 'm2']


def test_read_config(tmp_path):
    assert st.read_config(tmp_path) is None
    (tmp_path / 'iceberg.json').write_text('{"top": 50, "lam": 1.0}')
    cfg = st.read_config(tmp_path)
    assert cfg['top'] == 50 and cfg['lock_first'] is True   # leader-safe unless told otherwise


def test_combine_signals_blend_adds_weighted_zscores():
    ice = {'a': 0.1, 'b': 0.2, 'c': 0.3}
    gla = {'a': 0.9, 'b': 0.5, 'c': 0.1}
    out = st.combine_signals(ice, gla, 'blend', 1.0)
    assert abs(out['b']) < 1e-9                       # both z are 0 at the middle
    assert abs(out['a'] + out['c']) < 1e-9 and abs(out['a']) < 1e-9   # opposite signals cancel
    out2 = st.combine_signals(ice, gla, 'blend', 0.0)
    assert out2['c'] > out2['b'] > out2['a']          # weight 0 = ICEBERG alone


def test_combine_signals_falls_back_to_the_available_signal():
    ice = {'a': 0.1, 'b': 0.2, 'c': 0.3, 'd': float('nan')}
    gla = {'a': 0.3, 'b': 0.2, 'd': 0.9, 'e': 0.0}
    out = st.combine_signals(ice, gla, 'blend', 1.0)
    assert np.isfinite(out['c']) and np.isfinite(out['d']) and np.isfinite(out['e'])
    assert set(out) == {'a', 'b', 'c', 'd', 'e'}
    assert np.isnan(st.combine_signals({'x': float('nan')}, {}, 'blend', 1.0)['x'])


def test_combine_signals_gla_first_uses_glacier_where_it_has_a_score():
    ice = {'a': 0.9, 'b': 0.5, 'c': 0.1}
    gla = {'a': 0.1, 'b': 0.5, 'c': 0.9}
    out = st.combine_signals(ice, gla, 'gla_first')
    assert out['c'] > out['b'] > out['a']
    out = st.combine_signals(ice, {'a': 0.2}, 'gla_first')    # a single GLACIER score has no z: ICEBERG everywhere
    assert out['a'] > out['b'] > out['c']
