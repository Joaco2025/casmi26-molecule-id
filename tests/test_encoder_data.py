import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.chem import ADDUCT_DELTA
from casmi.encoder_data import (ADDUCT_VOCAB, MODE_VOCAB, encoder_rows, library_tokens, query_tokens, split_of,
                                token_arrays)
from casmi.fingerprints import morgan_packed
from casmi.metric import identity
from casmi.validation import Holdout

_SPEC = importlib.util.spec_from_file_location('casmi_encoder_excl',
                                               Path(__file__).resolve().parents[1] / 'scripts/encoder_exclusions.py')
ex = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ex)


def test_token_arrays_pad_and_mask():
    t = token_arrays([[100.0, 50.0, 75.0]], [[0.5, 0.2, 0.9]], [200.0], ['[M+H]+'], ['positive'])
    assert t['mz'].shape == (1, 64) and t['mz'].dtype == np.float32
    assert t['mask'].dtype == bool and t['mask'].sum() == 3
    assert t['mz'][0, :3].tolist() == [50.0, 75.0, 100.0]
    assert (t['mz'][0, 3:] == 0).all() and (t['it'][0, 3:] == 0).all()
    assert t['adduct'].dtype == np.int64 and t['mode'][0] == 0 and t['prec'][0] == 200.0


def test_token_arrays_truncates_to_most_intense():
    mz = np.arange(100, dtype=float) + 10
    it = np.arange(100, dtype=float) + 1       # intensity grows with m/z: keep the top 64
    t = token_arrays([mz], [it], [500.0], ['[M+H]+'], ['positive'])
    assert t['mask'].all()
    assert t['mz'][0].tolist() == sorted(mz[36:].tolist())


def test_unknown_adduct_maps_to_oov():
    t = token_arrays([[1.0]], [[1.0]], [2.0], ['[M+X]+', '[M-H]-'], ['weird', 'negative'])
    assert t['adduct'].tolist() == [len(ADDUCT_VOCAB), ADDUCT_VOCAB.index('[M-H]-')]
    assert t['mode'].tolist() == [len(MODE_VOCAB), 1]


def test_vocab():
    assert ADDUCT_VOCAB == list(ADDUCT_DELTA) and MODE_VOCAB == ['positive', 'negative']


def test_query_tokens_skips_empty_spectra():
    q = pd.DataFrame({'molecule_id': ['a', 'b'], 'ms2_mzs': [np.array([60.0, 90.0, 120.0]), np.array([])],
                      'ms2_normalized_intensities': [np.array([0.5, 1.0, 0.3]), np.array([])],
                      'precursor_mz': [150.0, 150.0], 'adduct': ['[M+H]+', '[M+H]+'],
                      'ionization_mode': ['positive', 'positive']})
    tok, mids = query_tokens(q)
    assert mids.tolist() == ['a'] and tok['mz'].shape == (1, 64) and tok['mask'].sum() == 3
    assert np.isclose(np.linalg.norm(tok['it'][0]), 1.0, atol=1e-5)   # clean_peaks output kept as is


def test_library_tokens_match_library(tiny_library):
    tok = library_tokens(tiny_library, np.array([0, 1]))
    assert tok['mz'].shape == (2, 64) and (tok['mask'].sum(1) == tiny_library.npk[:2]).all()
    assert np.isfinite(tok['prec']).all()


def test_encoder_rows_drops_excluded_and_unknown_adduct(tiny_library):
    full = encoder_rows(tiny_library, set())
    assert list(full.columns) == ['row', 'ik', 'mode', 'split'] and len(full) == len(tiny_library.meta)
    ik = tiny_library.meta['ik'].iat[0]
    rows = encoder_rows(tiny_library, {ik})
    assert ik not in set(rows['ik']) and len(rows) < len(full)
    lib = tiny_library
    lib.meta.loc[1, 'adduct'] = '[M+X]+'
    assert 1 not in set(encoder_rows(lib, set())['row'])


def test_split_is_deterministic_and_about_5_percent():
    iks = [f'IK{i:06d}' for i in range(10000)]
    s = [split_of(i) for i in iks]
    assert s == [split_of(i) for i in iks]
    assert 0.04 <= np.mean([x == 'val' for x in s]) <= 0.06
    assert split_of('IK000001') == ('val' if int(hashlib.sha1(b'IK000001').hexdigest(), 16) % 20 == 0 else 'train')


def test_exclusions_cover_truths_and_neighbours(tmp_path):
    q = pd.DataFrame({'molecule_id': ['m1', 'm2'], 'spectrum_id': ['m1_s0', 'm2_s0'], 'cls': [1, 2],
                      'truth_smiles': ['CCCCO', 'c1ccccc1CCN']})
    h = tmp_path / 'holdout_v2_s0'
    Holdout(q).save(h)
    fp_iks = np.array(['IK_FAR', 'IK_NEAR'])
    fps = morgan_packed(['CCCCCCCCCCCCCCCCCCCC(=O)O', 'c1ccccc1CCN'])
    out = tmp_path / 'excl.json'
    res = ex.compute_exclusions([str(h)], fp_iks, fps, 0.85)
    assert identity('CCCCO') in res['ik'] and identity('c1ccccc1CCN') in res['ik']
    assert 'IK_NEAR' in res['ik'] and 'IK_FAR' not in res['ik']
    assert res['n_truth'] == 2 and res['n_neigh'] == 1 and res['threshold'] == 0.85
    ex.write(res, out)
    assert json.loads(out.read_text())['ik'] == res['ik']


def test_library_tokens_precursors_match_library_precursors(tiny_library):
    from casmi.analogs import library_precursors
    rows = np.array([3, 0, 2])
    assert np.allclose(library_tokens(tiny_library, rows)['prec'], library_precursors(tiny_library)[rows], atol=1e-4)


def test_library_tokens_fixed_width(tiny_library):
    from casmi.library import SpectralLibrary
    lib = tiny_library
    n = len(lib.meta)
    wide = SpectralLibrary(np.pad(lib.mz, ((0, 0), (0, 16))), np.pad(lib.it, ((0, 0), (0, 16))), lib.npk, lib.meta)
    narrow = SpectralLibrary(lib.mz[:, :8], lib.it[:, :8], np.minimum(lib.npk, 8), lib.meta)
    for x in (wide, narrow, lib):
        t = library_tokens(x, np.arange(n))
        assert t['mz'].shape == t['it'].shape == t['mask'].shape == (n, 64)


def test_exclusion_key_matches_library_ik(tiny_library):
    smiles = tiny_library.meta['smiles'].iat[0]
    ik = identity(smiles)
    same = tiny_library.meta['row'][tiny_library.meta['ik'] == ik]
    assert ik == tiny_library.meta['ik'].iat[0] and len(same) >= 1
    rows = encoder_rows(tiny_library, {identity(smiles)})
    assert not set(same) & set(rows['row'])
    assert len(rows) == len(tiny_library.meta) - len(same)
