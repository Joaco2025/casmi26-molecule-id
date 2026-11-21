import numpy as np
import pytest

torch = pytest.importorskip('torch')

from casmi.encoder import (EncoderConfig, SpectrumEncoder, fourier, load_encoder, predict_probs,  # noqa: E402
                           save_encoder)
from casmi.encoder_data import token_arrays  # noqa: E402

TINY = dict(n_bits=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)


def _tokens(b=3, n_peaks=64, seed=0):
    rng = np.random.default_rng(seed)
    mzs = [np.sort(rng.uniform(50, 400, rng.integers(3, 12))) for _ in range(b)]
    its = [rng.uniform(0.1, 1, m.size) for m in mzs]
    adducts = (['[M+H]+', '[M-H]-', 'weird'] * b)[:b]
    modes = (['positive', 'negative', 'x'] * b)[:b]
    return token_arrays(mzs, its, rng.uniform(300, 500, b), adducts, modes, n_peaks=n_peaks)


def _t(tokens):
    return {k: torch.as_tensor(v) for k, v in tokens.items()}


def test_forward_shape():
    cfg = EncoderConfig(**TINY)
    model = SpectrumEncoder(cfg).eval()
    t = _t(_tokens(3))
    out = model(t['mz'], t['it'], t['mask'], t['prec'], t['adduct'], t['mode'])
    assert out.shape == (3, 64)


def test_default_config_forward_shape():
    cfg = EncoderConfig()
    assert cfg.n_bits == 2048 and cfg.d_model == 256 and cfg.n_layers == 4 and cfg.n_heads == 8 and cfg.d_ff == 1024
    model = SpectrumEncoder(cfg).eval()
    t = _t(_tokens(2))
    assert model(t['mz'], t['it'], t['mask'], t['prec'], t['adduct'], t['mode']).shape == (2, 2048)


def test_padding_does_not_change_output():
    torch.manual_seed(0)
    model = SpectrumEncoder(EncoderConfig(**TINY)).eval()
    a, b = _t(_tokens(3, n_peaks=12)), _t(_tokens(3, n_peaks=64))
    with torch.no_grad():
        oa = model(a['mz'], a['it'], a['mask'], a['prec'], a['adduct'], a['mode'])
        ob = model(b['mz'], b['it'], b['mask'], b['prec'], b['adduct'], b['mode'])
    assert torch.allclose(oa, ob, atol=1e-5)


def test_overfits_tiny_batch():
    torch.manual_seed(0)
    model = SpectrumEncoder(EncoderConfig(**TINY)).train()
    t = _t(_tokens(8))
    y = torch.as_tensor((np.random.default_rng(1).random((8, 64)) < 0.3).astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(200):
        opt.zero_grad()
        loss = loss_fn(model(t['mz'], t['it'], t['mask'], t['prec'], t['adduct'], t['mode']), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_save_load_roundtrip_identical(tmp_path):
    torch.manual_seed(0)
    cfg = EncoderConfig(**TINY)
    model = SpectrumEncoder(cfg).eval()
    tokens = _tokens(3)
    before = predict_probs(model, tokens)
    save_encoder(model, cfg, tmp_path, {'commit': 'abc', 'epochs': 3, 'metrics': {'val_bce': 0.1}, 'excl_hash': 'h'})
    assert (tmp_path / 'encoder.pt').exists() and (tmp_path / 'encoder.json').exists()
    model2, cfg2 = load_encoder(tmp_path)
    assert cfg2 == cfg and not model2.training
    after = predict_probs(model2, tokens)
    assert before.dtype == np.float32 and before.shape == (3, 64)
    np.testing.assert_array_equal(before, after)
    assert ((before >= 0) & (before <= 1)).all()


def test_predict_probs_batching_matches():
    model = SpectrumEncoder(EncoderConfig(**TINY)).eval()
    tokens = _tokens(3)
    np.testing.assert_allclose(predict_probs(model, tokens, batch=1), predict_probs(model, tokens, batch=8), atol=1e-6)


def test_config_json_roundtrip():
    cfg = EncoderConfig(**TINY)
    assert EncoderConfig.from_json(cfg.to_json()) == cfg


def test_fourier_shape_and_range():
    cfg = EncoderConfig()
    x = torch.tensor([[0.0, 1.5, 300.0], [10.0, 500.0, 999.0]])
    f = fourier(x, cfg)
    assert f.shape == (2, 3, 2 * cfg.n_freq)
    assert f.abs().max() <= 1.0 + 1e-6
    assert torch.isfinite(f).all()


def test_train_one_epoch_smoke(tiny_library, tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from casmi.encoder_data import encoder_rows
    from casmi.fingerprints import morgan_packed
    from train_encoder import fit

    rows = encoder_rows(tiny_library, set())
    rows['split'] = ['val' if i % 3 == 0 else 'train' for i in range(len(rows))]   # tiny library: force a val split
    smi = tiny_library.meta.drop_duplicates('ik').set_index('ik')['smiles']
    packed = morgan_packed(smi.tolist())
    fp_by_ik = {ik: packed[i] for i, ik in enumerate(smi.index)}
    cfg = EncoderConfig(n_bits=2048, d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0)
    res = fit(tiny_library, rows, fp_by_ik, cfg, epochs=1, batch=4, lr=1e-3, cap_per_key=16, seed=0,
              device='cpu', out=tmp_path / 'enc', log_every=1, max_steps=5)
    assert (tmp_path / 'enc' / 'best' / 'encoder.pt').exists()
    h = res['history'][-1]
    assert np.isfinite(h['val_bce']) and np.isfinite(h['train_bce'])
    assert 0 <= h['val_cos'] <= 1 and 0 <= h['val_tani@0.5'] <= 1
    assert set(res['baseline']) >= {'val_cos', 'val_tani@0.5', 'val_bce'}
    model, cfg2 = load_encoder(tmp_path / 'enc' / 'best')
    assert cfg2 == cfg


def _load_predict_script():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('casmi_predict_encoder',
                                                  Path(__file__).resolve().parents[1] / 'scripts/predict_encoder.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _StubEncoder(torch.nn.Module):
    """logits = (precursor - 195) * [1, -1, 2, 0]: a known function of each spectrum."""
    def __init__(self):
        super().__init__()
        self.cfg = EncoderConfig(n_bits=4)

    def forward(self, mz, it, mask, prec, adduct, mode):
        return (prec - 195.0).unsqueeze(1) * torch.tensor([1.0, -1.0, 2.0, 0.0])


def test_predict_encoder_means_over_spectra():
    import pandas as pd
    from conftest import CAFF_FRAGS, CAFF_INTS
    mod = _load_predict_script()

    def spec(mid, prec, mode='positive', adduct='[M+H]+', mzs=CAFF_FRAGS):
        return dict(molecule_id=mid, ms2_mzs=np.array(mzs, float), ms2_normalized_intensities=np.array(CAFF_INTS[:len(mzs)], float),
                    adduct=adduct, ionization_mode=mode, precursor_mz=prec)

    q = pd.DataFrame([spec('a', 196.0), spec('b', 197.0), spec('a', 199.0, 'negative', '[M-H]-'),
                      spec('c', 200.0, mzs=[]), spec('b', 195.0)])
    out = mod.predict_molecules(_StubEncoder(), q, device='cpu', batch=2)
    assert sorted(out['molecule_id']) == ['a', 'b']   # 'c' has no non-empty spectrum
    sig = lambda x: 1 / (1 + np.exp(-x))
    scale = np.array([1.0, -1.0, 2.0, 0.0])
    for mid, precs in (('a', [196.0, 199.0]), ('b', [197.0, 195.0])):
        want = np.mean([sig((p - 195.0) * scale) for p in precs], axis=0)
        got = out.set_index('molecule_id').loc[mid, 'probs']
        assert got.dtype == np.float16
        np.testing.assert_allclose(got.astype(np.float32), want, atol=2e-3)


def test_predict_encoder_parquet_roundtrip(tmp_path):
    import pandas as pd
    mod = _load_predict_script()
    df = pd.DataFrame({'molecule_id': ['x', 'y'], 'probs': [np.full(8, .25, np.float16), np.full(8, .75, np.float16)]})
    path = tmp_path / 'p.parquet'
    mod.write_predictions([('data/artifacts/holdout_v2_s0/queries.parquet', df)], path)
    back = pd.read_parquet(path)
    assert list(back.columns) == ['source', 'molecule_id', 'probs']
    assert back['source'].iat[0].endswith('holdout_v2_s0/queries.parquet')
    assert np.asarray(back['probs'].iat[1], np.float32) == pytest.approx(0.75, abs=1e-3)
