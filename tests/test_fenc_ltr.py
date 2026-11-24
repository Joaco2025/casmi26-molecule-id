"""Measurement (b) plumbing: dataset rewrite (scripts/fenc_ltr_dataset.py) and the paired evaluation helpers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import fenc_ltr_dataset as D  # noqa: E402
from casmi.fencoder_score import FencPred, save_pairs  # noqa: E402


def _rows():
    rows = pd.DataFrame({'variant': 'std', 'seed': 0, 'molecule_id': ['a'] * 3 + ['b'] * 2,
                         'smiles': ['CCO', 'COC', 'CCN', 'CCO', 'CCC'], 'enc_cos': 0.3, 'enc_tani': 0.2, 'label': 0})
    fps = np.zeros((5, 32), np.uint64)
    fps[:, 0] = np.array([1, 2, 4, 1, 8], np.uint64)       # one bit per structure (bit 0 = CCO)
    return rows, fps


def _fenc(tmp_path):
    index = pd.DataFrame({'molecule_id': ['a', 'a', 'b'], 'formula': ['C2H6O', '', 'C2H6O'], 'expl_frac': [0.9, 0.0, 0.7],
                          'n_spectra': 1})
    probs = np.zeros((3, 2048), np.float16)
    probs[0, 0] = probs[2, 0] = 1.0                         # under C2H6O the model predicts bit 0 (CCO)
    probs[1, 2] = 1.0                                       # formula-free: bit 2 (CCN)
    save_pairs(tmp_path / 'f' / 's0', index, probs)
    return {0: FencPred(tmp_path / 'f' / 's0')}


def test_formula_keys_and_head_mask():
    keys = D.formula_keys(['CCO', 'COC', 'CCN', 'not a smiles'], workers=1)
    assert keys == {'CCO': 'C2H6O', 'COC': 'C2H6O', 'CCN': 'C2H7N', 'not a smiles': ''}
    rows, _ = _rows()
    assert D.head_mask(rows, 2).tolist() == [True, True, False, True, True]


def test_rewrite_replace_puts_formula_conditioned_similarity_in_the_encoder_columns(tmp_path):
    rows, fps = _rows()
    key_of = D.formula_keys(rows['smiles'], workers=1)
    out = D.rewrite(rows, fps, key_of, D.head_mask(rows, 2), None, _fenc(tmp_path), 'replace')
    # a: CCO matches its formula's prediction, COC (same formula, other bit) does not; third row is beyond k: untouched
    assert out['enc_cos'].tolist() == pytest.approx([1.0, 0.0, 0.3, 1.0, 0.0])
    assert rows['enc_cos'].tolist() == [0.3] * 5 and list(out.columns) == list(rows.columns)


def test_rewrite_add_keeps_enc_and_adds_fenc_columns_with_formula_free_fallback(tmp_path):
    rows, fps = _rows()
    key_of = D.formula_keys(rows['smiles'], workers=1)
    out = D.rewrite(rows, fps, key_of, np.ones(5, bool), None, _fenc(tmp_path), 'add')
    assert out['enc_cos'].tolist() == [0.3] * 5
    assert out['fenc_cos'].tolist() == pytest.approx([1.0, 0.0, 1.0, 1.0, 0.0])   # CCN: formula-free row predicts it
    assert out['fenc_expl'].tolist() == pytest.approx([0.9, 0.9, 0.0, 0.7, 0.0])


def test_rewrite_plain_replaces_enc_and_zeroes_molecules_without_prediction():
    rows, fps = _rows()
    p = np.zeros(2048, np.float32)
    p[0] = 1.0
    out = D.rewrite(rows, fps, D.formula_keys(rows['smiles'], 1), np.ones(5, bool), {(0, 'a'): p}, None, 'replace')
    assert out['enc_cos'].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.0])


def test_parse_spec():
    from eval_fenc_v31 import parse_spec
    assert parse_spec('keep') == {'plain': None, 'fenc': None, 'mode': 'replace'}
    assert parse_spec('plain:/x/y') == {'plain': '/x/y', 'fenc': None, 'mode': 'replace'}
    assert parse_spec('fenc:/f') == {'plain': None, 'fenc': '/f', 'mode': 'replace'}
    assert parse_spec('plain:/p+fenc:/f') == {'plain': '/p', 'fenc': '/f', 'mode': 'add'}
    assert parse_spec('keep+fenc:/f') == {'plain': None, 'fenc': '/f', 'mode': 'add'}
    for bad in ('other:/x', 'plain:', 'plain:/a+plain:/b', 'keep+keep'):
        with pytest.raises(ValueError):
            parse_spec(bad)


def test_variant_frame_changes_only_the_encoder_columns_and_their_relatives(tmp_path):
    from eval_fenc_v31 import parse_spec, variant_frame
    rows, fps = _rows()
    both = rows.iloc[:3].assign(enc_cos_rel=0.0, enc_tani_rel=0.0, pop=[1.0, 2.0, 3.0])
    fkeys = np.array(['C2H6O', 'C2H6O', 'C2H7N'], dtype=object)
    fenc = _fenc(tmp_path)[0].of('a')
    assert variant_frame(both, fps[:3], fkeys, parse_spec('keep'), None, None) is both
    r = variant_frame(both, fps[:3], fkeys, parse_spec('fenc:x'), None, fenc)
    assert r['enc_cos'].tolist() == pytest.approx([1.0, 0.0, 1.0]) and r['enc_cos_rel'].tolist() == pytest.approx([0.0, -1.0, 0.0])
    assert r['pop'].tolist() == [1.0, 2.0, 3.0] and both['enc_cos'].tolist() == [0.3] * 3
    a = variant_frame(both, fps[:3], fkeys, parse_spec('keep+fenc:x'), None, fenc)
    assert a['enc_cos'].tolist() == [0.3] * 3 and a['fenc_cos'].tolist() == pytest.approx([1.0, 0.0, 1.0])


def test_report_pairs_every_variant_with_the_references():
    from eval_fenc_v31 import report
    mols = pd.DataFrame({'seed': 0, 'molecule_id': list('abcdef'), 'cls': [1, 1, 5, 5, 6, 3], 'truth': list('uvwxyz'),
                         'rr:base': [1.0, 1.0, 0.5, 0.0, 0.2, 0.0], 'rr:new': [1.0, 0.5, 1.0, 0.5, 0.2, 0.0]})
    rep = report(mols, ['base', 'new'], ['base'], n_boot=200)
    assert rep['base']['mrr'] == {'c1': 1.0, 'c2p': 0.25, 'c2q': 0.2, 'c3': 0.0} and 'vs_base' not in rep['base']
    v = rep['new']['vs_base']
    assert v['by_class']['c2p']['diff'] == pytest.approx(0.5) and v['by_class']['c1']['diff'] == pytest.approx(-0.25)
    assert v['v32_no_c2pop']['diff'] == pytest.approx(0.14 * -0.25 + 0.12 * 0.5)
