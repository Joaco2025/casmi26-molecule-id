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


# ---------- phase 3: model-size flags and training augmentation ----------

def _train_mod():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import train_encoder
    return train_encoder


def test_parser_defaults_build_current_config_and_no_aug():
    te = _train_mod()
    args = te.build_parser().parse_args(['--out', 'x'])
    assert te.config_from_args(args) == EncoderConfig()
    aug = te.augment_from_args(args)
    assert aug == te.Augment() and not aug.enabled()
    assert args.batch == 512 and args.lr == 3e-4 and args.weight_decay == 0.01


def test_parser_model_size_flags():
    te = _train_mod()
    args = te.build_parser().parse_args(['--out', 'x', '--d-model', '512', '--n-layers', '6', '--n-heads', '16',
                                         '--d-ff', '2048', '--dropout', '0.2'])
    cfg = te.config_from_args(args)
    assert (cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.d_ff, cfg.dropout) == (512, 6, 16, 2048, 0.2)
    assert cfg.n_bits == 2048 and cfg.n_freq == EncoderConfig().n_freq


def test_parser_aug_flags():
    te = _train_mod()
    args = te.build_parser().parse_args(['--out', 'x', '--prec-jitter-mda', '5', '--prec-jitter-ppm', '3',
                                         '--mz-jitter-ppm', '10', '--mz-jitter-mda', '2', '--peak-dropout', '0.1',
                                         '--intensity-noise', '0.2'])
    aug = te.augment_from_args(args)
    assert aug == te.Augment(prec_jitter_mda=5, prec_jitter_ppm=3, mz_jitter_ppm=10, mz_jitter_mda=2,
                             peak_dropout=0.1, intensity_noise=0.2)
    assert aug.enabled()


def _aug_batch(b=64, seed=0):
    return _t(_tokens(b, seed=seed))


def test_augment_disabled_is_identity():
    te = _train_mod()
    t = _aug_batch()
    out = te.augment_batch(t, te.Augment())
    for k in t:
        assert torch.equal(out[k], t[k])


def test_augment_prec_jitter_only_moves_precursor():
    te = _train_mod()
    torch.manual_seed(0)
    t = _aug_batch(4000)
    out = te.augment_batch(t, te.Augment(prec_jitter_mda=5.0))
    d = (out['prec'].double() - t['prec'].double())
    assert 0.004 < d.std().item() < 0.006 and abs(d.mean().item()) < 0.001
    for k in ('mz', 'it', 'mask', 'adduct', 'mode'):
        assert torch.equal(out[k], t[k])
    assert torch.equal(t['prec'], _aug_batch(4000)['prec'])   # input not modified in place


def test_augment_prec_jitter_ppm_scales_with_mass():
    te = _train_mod()
    torch.manual_seed(0)
    t = _aug_batch(4000)
    out = te.augment_batch(t, te.Augment(prec_jitter_ppm=10.0))
    rel = (out['prec'].double() - t['prec'].double()) / t['prec'].double() * 1e6
    assert 8 < rel.std().item() < 12


def test_augment_mz_jitter_only_on_valid_peaks():
    te = _train_mod()
    torch.manual_seed(0)
    t = _aug_batch(500)
    out = te.augment_batch(t, te.Augment(mz_jitter_mda=3.0))
    d = (out['mz'].double() - t['mz'].double())
    m = t['mask']
    assert torch.all(d[~m] == 0)
    assert 0.002 < d[m].std().item() < 0.004
    assert torch.equal(out['mask'], m) and torch.equal(out['it'], t['it'])


def test_augment_peak_dropout_keeps_at_least_one_and_zeroes_dropped():
    te = _train_mod()
    torch.manual_seed(0)
    t = _aug_batch(500)
    out = te.augment_batch(t, te.Augment(peak_dropout=0.9))
    m, m2 = t['mask'], out['mask']
    assert torch.all(m2 <= m)                    # never adds peaks
    assert torch.all(m2.sum(1) >= 1)
    assert m2.sum() < 0.3 * m.sum()
    assert torch.all(out['mz'][~m2] == 0) and torch.all(out['it'][~m2] == 0)
    assert torch.equal(out['mz'][m2], t['mz'][m2])


def test_augment_intensity_noise_renormalises_to_max_one():
    te = _train_mod()
    torch.manual_seed(0)
    t = _aug_batch(200)
    out = te.augment_batch(t, te.Augment(intensity_noise=0.3))
    m = t['mask']
    assert torch.all(out['it'][~m] == 0) and torch.all(out['it'][m] > 0)
    assert torch.allclose(out['it'].max(1).values, torch.ones(200))
    assert not torch.allclose(out['it'], t['it'])


def test_augmented_model_output_finite_and_padding_invariant():
    te = _train_mod()
    torch.manual_seed(0)
    model = SpectrumEncoder(EncoderConfig(**TINY)).eval()
    t = _aug_batch(16)
    a = te.augment_batch(t, te.Augment(prec_jitter_mda=5, mz_jitter_ppm=10, peak_dropout=0.3, intensity_noise=0.2))
    with torch.no_grad():
        o = model(a['mz'], a['it'], a['mask'], a['prec'], a['adduct'], a['mode'])
    assert torch.isfinite(o).all()


def test_fit_with_augmentation_records_aug_and_bigger_cfg(tiny_library, tmp_path):
    import json
    te = _train_mod()
    from casmi.encoder_data import encoder_rows
    from casmi.fingerprints import morgan_packed
    rows = encoder_rows(tiny_library, set())
    rows['split'] = ['val' if i % 3 == 0 else 'train' for i in range(len(rows))]
    smi = tiny_library.meta.drop_duplicates('ik').set_index('ik')['smiles']
    packed = morgan_packed(smi.tolist())
    fp_by_ik = {ik: packed[i] for i, ik in enumerate(smi.index)}
    cfg = EncoderConfig(n_bits=2048, d_model=48, n_layers=2, n_heads=4, d_ff=96, dropout=0.1)
    aug = te.Augment(prec_jitter_mda=5, peak_dropout=0.2, intensity_noise=0.1, mz_jitter_ppm=10)
    res = te.fit(tiny_library, rows, fp_by_ik, cfg, epochs=1, batch=4, lr=1e-3, cap_per_key=16, seed=0,
                 device='cpu', out=tmp_path / 'enc', log_every=1, max_steps=5, aug=aug)
    assert np.isfinite(res['history'][-1]['val_bce'])
    meta = json.loads((tmp_path / 'enc' / 'best' / 'encoder.json').read_text())['meta']
    assert meta['aug'] == {'prec_jitter_mda': 5, 'prec_jitter_ppm': 0.0, 'mz_jitter_ppm': 10, 'mz_jitter_mda': 0.0,
                           'peak_dropout': 0.2, 'intensity_noise': 0.1}
    model, cfg2 = load_encoder(tmp_path / 'enc' / 'best')
    assert cfg2 == cfg


def test_existing_encoder_json_still_loads():
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / 'data' / 'artifacts' / 'encoder' / 'encoder.json'
    if not p.exists():
        pytest.skip('no production encoder artifact')
    cfg = EncoderConfig.from_json(json.loads(p.read_text())['cfg'])
    assert cfg == EncoderConfig()


def test_parser_select_by_and_save_last_defaults():
    te = _train_mod()
    args = te.build_parser().parse_args(['--out', 'x'])
    assert args.select_by == 'val_bce' and args.save_last is False
    args = te.build_parser().parse_args(['--out', 'x', '--select-by', 'val_cos', '--save-last'])
    assert args.select_by == 'val_cos' and args.save_last is True


def test_is_better_direction():
    te = _train_mod()
    assert te.is_better({'val_bce': 0.05}, {'val_bce': 0.06}, 'val_bce')
    assert not te.is_better({'val_bce': 0.07}, {'val_bce': 0.06}, 'val_bce')
    assert te.is_better({'val_cos': 0.7}, {'val_cos': 0.6}, 'val_cos')
    assert te.is_better({'val_tani@0.5': 0.5}, {'val_tani@0.5': 0.4}, 'val_tani@0.5')
    assert te.is_better({'val_cos': 0.1}, None, 'val_cos')


def test_fit_select_by_cos_and_save_last(tiny_library, tmp_path):
    import json
    te = _train_mod()
    from casmi.encoder_data import encoder_rows
    from casmi.fingerprints import morgan_packed
    rows = encoder_rows(tiny_library, set())
    rows['split'] = ['val' if i % 3 == 0 else 'train' for i in range(len(rows))]
    smi = tiny_library.meta.drop_duplicates('ik').set_index('ik')['smiles']
    packed = morgan_packed(smi.tolist())
    fp_by_ik = {ik: packed[i] for i, ik in enumerate(smi.index)}
    cfg = EncoderConfig(n_bits=2048, d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0)
    res = te.fit(tiny_library, rows, fp_by_ik, cfg, epochs=3, batch=4, lr=1e-3, cap_per_key=16, seed=0,
                 device='cpu', out=tmp_path / 'enc', log_every=0, select_by='val_cos', save_last=True)
    h = res['history']
    assert res['best']['val_cos'] == max(m['val_cos'] for m in h)
    best = json.loads((tmp_path / 'enc' / 'best' / 'encoder.json').read_text())['meta']
    last = json.loads((tmp_path / 'enc' / 'last' / 'encoder.json').read_text())['meta']
    assert best['select_by'] == 'val_cos' and best['epoch'] == res['best']['epoch']
    assert last['epoch'] == h[-1]['epoch']
    load_encoder(tmp_path / 'enc' / 'last')


class _StubEncoder2(_StubEncoder):
    def forward(self, mz, it, mask, prec, adduct, mode):
        return -2.0 * super().forward(mz, it, mask, prec, adduct, mode)


def test_predict_encoder_ensemble_averages_spectrum_probs():
    import pandas as pd
    from conftest import CAFF_FRAGS, CAFF_INTS
    mod = _load_predict_script()
    q = pd.DataFrame([dict(molecule_id='a', ms2_mzs=np.array(CAFF_FRAGS, float),
                           ms2_normalized_intensities=np.array(CAFF_INTS, float), adduct='[M+H]+',
                           ionization_mode='positive', precursor_mz=p) for p in (196.0, 198.0)])
    single = mod.predict_molecules(_StubEncoder(), q, device='cpu')
    one = mod.predict_molecules([_StubEncoder()], q, device='cpu')
    np.testing.assert_array_equal(np.stack(single['probs']), np.stack(one['probs']))
    out = mod.predict_molecules([_StubEncoder(), _StubEncoder2()], q, device='cpu')
    sig = lambda x: 1 / (1 + np.exp(-x))
    s = np.array([1.0, -1.0, 2.0, 0.0])
    want = np.mean([(sig((p - 195) * s) + sig(-2 * (p - 195) * s)) / 2 for p in (196.0, 198.0)], axis=0)
    np.testing.assert_allclose(out['probs'].iat[0].astype(np.float32), want, atol=2e-3)
