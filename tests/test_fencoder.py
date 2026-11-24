"""Formula-conditioned peak transformer (casmi/fencoder.py)."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from casmi.encoder_data import token_arrays  # noqa: E402
from casmi.fencoder import (MODEL_KEYS, FEncoderConfig, FormulaEncoder, load_fencoder, predict_probs_f,  # noqa: E402
                            save_fencoder)
from casmi.fencoder_data import formula_tokens  # noqa: E402

TINY = dict(n_bits=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)
CAFF_FRAGS = [56.0495, 69.0447, 83.0604, 110.0713, 138.0662]
CAFF_INTS = [0.3, 0.5, 0.4, 0.7, 1.0]


def _tokens(formulas, n_peaks=16):
    b = len(formulas)
    tok = token_arrays([CAFF_FRAGS] * b, [CAFF_INTS] * b, [195.0877] * b, ['[M+H]+'] * b, ['positive'] * b,
                       n_peaks=n_peaks)
    return formula_tokens(tok, formulas, ['[M+H]+'] * b)


def _run(model, tokens):
    t = {k: torch.as_tensor(tokens[k]) for k in MODEL_KEYS}
    with torch.no_grad():
        return model(**t)


def _model(seed=0):
    torch.manual_seed(seed)
    return FormulaEncoder(FEncoderConfig(**TINY)).eval()


def test_forward_shape_and_finite():
    out = _run(_model(), _tokens(['C8H10N4O2', 'C10H10O4', None]))
    assert out.shape == (3, 64) and torch.isfinite(out).all()


def test_padding_does_not_change_output():
    model = _model()
    a, b = _run(model, _tokens(['C8H10N4O2', None], n_peaks=8)), _run(model, _tokens(['C8H10N4O2', None], n_peaks=32))
    assert torch.allclose(a, b, atol=1e-5)


def test_output_depends_on_the_formula_given():
    out = _run(_model(), _tokens(['C8H10N4O2', 'C10H10O4', 'C7H14N2O4']))
    assert not torch.allclose(out[0], out[1], atol=1e-4) and not torch.allclose(out[1], out[2], atol=1e-4)


def test_without_formula_the_formula_arrays_are_ignored():
    model = _model()
    none = _tokens([None])
    fake = _tokens(['C8H10N4O2'])
    fake['has_form'] = np.zeros(1, bool)                 # arrays filled in, but flagged as "no formula"
    assert torch.allclose(_run(model, none), _run(model, fake), atol=1e-6)
    assert not torch.allclose(_run(model, none), _run(model, _tokens(['C8H10N4O2'])), atol=1e-4)


def test_annotation_matters_beyond_the_formula_token():
    model = _model()
    tok = _tokens(['C8H10N4O2'])
    blind = dict(tok)
    blind['expl'] = np.zeros_like(tok['expl'])
    blind['sub'] = np.zeros_like(tok['sub'])
    assert not torch.allclose(_run(model, tok), _run(model, blind), atol=1e-4)


def test_save_load_roundtrip_identical(tmp_path):
    model = _model(3)
    tok = _tokens(['C8H10N4O2', None, 'C10H10O4'])
    save_fencoder(model, model.cfg, tmp_path / 'm', {'note': 'x'})
    loaded, cfg = load_fencoder(tmp_path / 'm')
    assert cfg == model.cfg and not loaded.training
    assert torch.equal(_run(model, tok), _run(loaded, tok))
    assert (tmp_path / 'm' / 'fencoder.pt').exists() and not (tmp_path / 'm' / 'encoder.pt').exists()


def test_predict_probs_f_batching_matches_and_is_a_probability():
    model = _model()
    tok = _tokens(['C8H10N4O2', None, 'C10H10O4', 'C7H14N2O4', 'C8H10N4O2'])
    a, b = predict_probs_f(model, tok, batch=2), predict_probs_f(model, tok, batch=64)
    assert a.shape == (5, 64) and a.dtype == np.float32 and np.allclose(a, b, atol=1e-6)
    assert (a > 0).all() and (a < 1).all() and np.allclose(a[0], a[4], atol=1e-6)


def test_config_json_roundtrip_and_defaults():
    cfg = FEncoderConfig(d_model=512, n_layers=6)
    assert FEncoderConfig.from_json(cfg.to_json()) == cfg and cfg.n_bits == 2048 and cfg.n_elem == 15


def test_overfits_tiny_batch_with_formulas():
    torch.manual_seed(0)
    model = FormulaEncoder(FEncoderConfig(**TINY)).train()
    tok = _tokens(['C8H10N4O2', 'C10H10O4', 'C7H14N2O4', 'C9H12N2O3'])     # identical spectra: only the formula differs
    t = {k: torch.as_tensor(tok[k]) for k in MODEL_KEYS}
    y = torch.as_tensor((np.random.default_rng(1).random((4, 64)) < 0.3).astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(300):
        opt.zero_grad()
        loss = loss_fn(model(**t), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
