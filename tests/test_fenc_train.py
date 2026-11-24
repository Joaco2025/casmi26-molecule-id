"""Training side of the formula-conditioned encoder (scripts/train_fenc.py) and its library tokens."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from casmi.fencoder import MODEL_KEYS, FEncoderConfig, load_fencoder  # noqa: E402
from casmi.fencoder_data import library_formula_tokens  # noqa: E402

TINY = dict(n_bits=2048, d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0)


def _rows_and_fps(lib):
    from casmi.encoder_data import encoder_rows
    from casmi.fingerprints import morgan_packed
    rows = encoder_rows(lib, set())
    rows['split'] = ['val' if i % 3 == 0 else 'train' for i in range(len(rows))]   # tiny library: force a val split
    smi = lib.meta.drop_duplicates('ik').set_index('ik')['smiles']
    packed = morgan_packed(smi.tolist())
    return rows, {ik: packed[i] for i, ik in enumerate(smi.index)}


def test_library_formula_tokens_annotate_each_row_with_its_own_formula(tiny_library):
    rows = np.arange(len(tiny_library.meta))
    tok = library_formula_tokens(tiny_library, rows)
    assert set(MODEL_KEYS) <= set(tok) and tok['sub'].shape == (len(rows), 64, 15) and tok['has_form'].all()
    caffeine = (tiny_library.meta['formula'] == 'C8H10N4O2').to_numpy()
    assert caffeine.sum() == 2 and (tok['expl_frac'][caffeine] > 0.99).all()       # both electron conventions
    assert (tok['expl'] <= tok['mask']).all()


def test_annotate_rows_in_a_pool_equals_the_serial_result(tiny_library):
    from train_fenc import annotate_rows
    rows = np.arange(len(tiny_library.meta))
    a, b = annotate_rows(tiny_library, rows, workers=1, chunk=4), annotate_rows(tiny_library, rows, workers=2, chunk=2)
    ref = library_formula_tokens(tiny_library, rows)
    for k in ref:
        assert np.array_equal(a[k], ref[k]) and np.array_equal(b[k], ref[k]), k


def test_drop_formula_only_clears_the_flag():
    from train_fenc import drop_formula
    t = {'prec': torch.zeros(1000), 'has_form': torch.ones(1000, dtype=torch.bool), 'sub': torch.ones(1000, 2, 15)}
    assert drop_formula(t, 0.0) is t
    torch.manual_seed(0)
    out = drop_formula(t, 0.25)
    assert 0.18 < 1 - out['has_form'].float().mean().item() < 0.32 and out['sub'] is t['sub'] and t['has_form'].all()
    assert not drop_formula(t, 1.0)['has_form'].any()


def test_fit_one_epoch_smoke_reports_metrics_with_and_without_formula(tiny_library, tmp_path):
    from train_fenc import fit
    rows, fp_by_ik = _rows_and_fps(tiny_library)
    cfg = FEncoderConfig(**TINY)
    res = fit(tiny_library, rows, fp_by_ik, cfg, epochs=1, batch=4, lr=1e-3, cap_per_key=16, seed=0, device='cpu',
              out=tmp_path / 'fenc', log_every=1, max_steps=5, formula_dropout=0.5, ann_workers=1, save_last=True)
    h = res['history'][-1]
    for k in ('val_bce', 'val_cos', 'val_tani@0.5', 'val_cos_nf', 'train_bce', 'val_expl_frac'):
        assert np.isfinite(h[k]), k
    assert (tmp_path / 'fenc' / 'best' / 'fencoder.pt').exists() and (tmp_path / 'fenc' / 'last' / 'fencoder.pt').exists()
    model, cfg2 = load_fencoder(tmp_path / 'fenc' / 'best')
    assert cfg2 == cfg
    import json
    meta = json.loads((tmp_path / 'fenc' / 'best' / 'fencoder.json').read_text())['meta']
    assert meta['formula_dropout'] == 0.5 and meta['annotation'] == {'ppm': 15.0, 'abs_tol': 0.002}


def test_init_from_a_plain_encoder_copies_the_shared_backbone(tiny_library, tmp_path):
    from casmi.encoder import EncoderConfig, SpectrumEncoder, save_encoder
    from casmi.fencoder import FormulaEncoder
    from train_fenc import init_from
    torch.manual_seed(1)
    plain = SpectrumEncoder(EncoderConfig(**TINY))
    save_encoder(plain, plain.cfg, tmp_path / 'plain', {})
    model = FormulaEncoder(FEncoderConfig(**TINY))
    missing = init_from(model, tmp_path / 'plain')
    assert sorted({k.split('.')[0] for k in missing}) == ['ann_proj', 'form_proj']
    assert torch.equal(model.head[1].weight, plain.head[1].weight)
    assert torch.equal(model.peak_proj.weight, plain.peak_proj.weight)
