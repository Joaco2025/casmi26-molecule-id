import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')

from casmi import generator as G  # noqa: E402
from casmi.fingerprints import morgan_packed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

CAFFEINE = 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C'
TINY = dict(d_model=32, n_layers=2, n_heads=4, d_ff=64, n_mem=4, dropout=0.0, fp_hidden=64, max_len=40)
SMILES = ['Cn1c(=O)c2c(ncn2C)n(C)c1=O', 'OCC1OC(O)C(O)C(O)C1O', 'Clc1ccc(Br)cc1', 'C[NH3+].[Cl-]',
          'CC(=O)Oc1ccccc1C(=O)O', 'c1ccc2[nH]ccc2c1']


# ------------------------------------------------------------------ chemistry / tokens

def test_tokenize_roundtrip():
    for s in ['Clc1ccc(Br)cc1', 'C[C@@H](N)C(=O)O', 'c1ccc2[nH]ccc2c1', 'C1CC%10CC1', 'O=[N+]([O-])c1ccccc1']:
        assert ''.join(G.tokenize(s)) == s
    assert G.tokenize('Clc1ccc(Br)cc1')[:2] == ['Cl', 'c']


def test_token_atoms():
    assert G.token_atoms('C') == {'C': 1}
    assert G.token_atoms('c') == {'C': 1}
    assert G.token_atoms('Cl') == {'Cl': 1}
    assert G.token_atoms('[nH]') == {'N': 1}
    assert G.token_atoms('[N+]') == {'N': 1}
    assert G.token_atoms('[O-]') == {'O': 1}
    assert G.token_atoms('[13CH3]') == {'C': 1}
    assert G.token_atoms('(') == {} and G.token_atoms('=') == {} and G.token_atoms('%10') == {}


def test_canonical_smiles_filters():
    can = G.canonical_smiles('C[C@@H](N)C(=O)O')
    assert can is not None and '@' not in can
    assert G.canonical_smiles(CAFFEINE) == G.canonical_smiles('Cn1c(=O)c2c(ncn2C)n(C)c1=O')
    assert G.canonical_smiles('C[NH3+].[Cl-]') is None          # two fragments
    assert G.canonical_smiles('C[N+](C)(C)C') is None            # net charge
    assert G.canonical_smiles('C[Si](C)(C)C') is None            # element outside ELEMENTS
    assert G.canonical_smiles('O=[N+]([O-])c1ccccc1') is not None  # zwitterion, net 0
    assert G.canonical_smiles('not a smiles') is None


def test_formula_vectors_agree():
    v = G.formula_vector(G.canonical_smiles(CAFFEINE))
    assert v.tolist() == G.parse_formula('C8H10N4O2').tolist()
    assert G.parse_formula('C6H5Cl').tolist()[G.ELEMENTS.index('Cl')] == 1
    assert G.parse_formula('C6H5Na') is None
    assert G.parse_formula('C6H6+') is None


def test_vocab_encode_decode_and_atom_matrix():
    can = [G.canonical_smiles(s) for s in SMILES]
    vocab = G.Vocab.build([c for c in can if c], min_count=1)
    s = G.canonical_smiles(CAFFEINE)
    ids = vocab.encode(s, max_len=40)
    assert ids is not None and ids[0] == G.BOS and G.EOS in ids
    assert vocab.decode(ids) == s
    assert vocab.encode('C' * 100, max_len=40) is None            # too long
    m = vocab.atom_matrix()
    assert m.shape == (len(vocab.tokens), len(G.ELEMENTS))
    assert m[vocab.index['c'], G.ELEMENTS.index('C')] == 1
    assert m[:, G.ELEMENTS.index('H')].sum() == 0                 # H is never tracked per token
    v2 = G.Vocab.from_json(vocab.to_json())
    assert v2.tokens == vocab.tokens


def test_allowed_mask():
    vocab = G.Vocab.build(['CCO', 'c1ccccc1', 'CN', 'CCl'], min_count=1)
    am = torch.as_tensor(vocab.atom_matrix(), dtype=torch.int16)
    heavy = torch.tensor([[2, 0, 0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int16)
    ok = G.allowed_mask(heavy, am)
    C, N, Cl, O = (vocab.index[t] for t in ('C', 'N', 'Cl', 'O'))
    assert ok[0, C] and ok[0, O] and not ok[0, N] and not ok[0, Cl]
    assert not ok[0, G.EOS]                    # atoms still left
    assert ok[1, G.EOS] and not ok[1, C]       # nothing left: only EOS / non-atom tokens
    assert not ok[0, G.PAD] and not ok[0, G.BOS]


# ------------------------------------------------------------------ fingerprints / noise

def test_unpack_bits_torch_matches_numpy():
    from casmi.ltr import unpack_bits
    fps = morgan_packed(SMILES[:3])
    packed = G.pack_u8(fps)
    assert packed.shape == (3, 256) and packed.dtype == np.uint8
    bits = G.unpack_bits_torch(torch.as_tensor(packed))
    assert np.array_equal(bits.numpy().astype(np.uint8), unpack_bits(fps))


def test_noise_model_shapes_and_clean_fraction():
    q_on = np.linspace(0.3, 1.0, 101).astype(np.float32)
    q_off = np.linspace(0.0, 0.2, 101).astype(np.float32)
    nm = G.NoiseModel(q_on, q_off, p_clean=0.5)
    bits = torch.zeros(1000, 64)
    bits[:, :8] = 1
    gen = torch.Generator().manual_seed(0)
    p = nm.sample(bits, gen)
    assert p.shape == bits.shape and float(p.min()) >= 0 and float(p.max()) <= 1
    clean = (p == bits).all(1).float().mean().item()
    assert 0.35 < clean < 0.65
    noisy = ~(p == bits).all(1)
    assert float(p[noisy][:, :8].mean()) > float(p[noisy][:, 8:].mean())


def test_calibration_quantiles():
    from build_generator_data import calibration_quantiles
    rng = np.random.default_rng(0)
    fps = morgan_packed(SMILES[:4])
    from casmi.ltr import unpack_bits
    bits = unpack_bits(fps).astype(np.float32)
    probs = np.clip(bits * 0.7 + rng.uniform(0, 0.1, bits.shape), 0, 1).astype(np.float32)
    q_on, q_off = calibration_quantiles(probs, fps, n_q=11)
    assert q_on.shape == (11,) and q_off.shape == (11,)
    assert np.all(np.diff(q_on) >= 0) and q_on[0] >= 0.69 and q_off[-1] <= 0.11


# ------------------------------------------------------------------ data building / exclusion

def test_process_smiles_excludes_truth_neighbours():
    from build_generator_data import TruthSet, process_smiles
    truths = TruthSet.from_smiles([CAFFEINE])
    smiles = ['Cn1c(=O)c2c(ncn2C)n(C)c1=O',    # the truth itself (other SMILES)
              'CN1C=NC2=C1C(=O)N(C)C(=O)N2CC',  # close analog (Tanimoto high?) - decided by threshold
              'OCC1OC(O)C(O)C(O)C1O', 'C[Si](C)(C)C', 'CC(=O)Oc1ccccc1C(=O)O']
    out = process_smiles(smiles, truths, threshold=0.85)
    kept = set(out['smiles'])
    assert G.canonical_smiles(CAFFEINE) not in kept
    assert G.canonical_smiles('OCC1OC(O)C(O)C(O)C1O') in kept
    assert G.canonical_smiles('CC(=O)Oc1ccccc1C(=O)O') in kept
    assert out['n_excluded'] >= 1 and out['n_invalid'] >= 1
    assert out['fps'].shape == (len(out['smiles']), 256)
    assert out['formula'].shape == (len(out['smiles']), len(G.ELEMENTS))
    # every kept structure is < threshold to the truth
    from casmi.fingerprints import tanimoto_one_to_many
    t = tanimoto_one_to_many(morgan_packed([CAFFEINE])[0], morgan_packed(out['smiles']))
    assert (t < 0.85).all()


def test_keep_row_sampling_is_deterministic():
    from build_generator_data import keep_row
    ks = [keep_row(f'IK{i:012d}', 0.3) for i in range(2000)]
    assert ks == [keep_row(f'IK{i:012d}', 0.3) for i in range(2000)]
    assert 0.25 < np.mean(ks) < 0.35


# ------------------------------------------------------------------ model

def _vocab():
    can = [G.canonical_smiles(s) for s in SMILES + [CAFFEINE, 'CCO', 'CN', 'CCl', 'c1ccncc1']]
    return G.Vocab.build([c for c in can if c], min_count=1)


def test_model_forward_shape_and_cache_equivalence():
    vocab = _vocab()
    cfg = G.GeneratorConfig(vocab_size=len(vocab.tokens), **TINY)
    torch.manual_seed(0)
    model = G.FPDecoder(cfg).eval()
    b, L = 3, 12
    probs = torch.rand(b, 2048)
    formula = torch.randint(0, 20, (b, len(G.ELEMENTS)))
    tok = torch.randint(3, len(vocab.tokens), (b, L))
    tok[:, 0] = G.BOS
    with torch.no_grad():
        full = model(probs, formula, tok)
        assert full.shape == (b, L, len(vocab.tokens))
        mem = model.memory(probs, formula)
        cache = model.new_cache(mem)
        steps = [model.step(tok[:, t], cache) for t in range(L)]
    inc = torch.stack(steps, 1)
    assert torch.allclose(full, inc, atol=1e-4)


def test_cache_reorder_for_beams():
    vocab = _vocab()
    cfg = G.GeneratorConfig(vocab_size=len(vocab.tokens), **TINY)
    model = G.FPDecoder(cfg).eval()
    with torch.no_grad():
        mem = model.memory(torch.rand(2, 2048), torch.randint(0, 9, (2, len(G.ELEMENTS))))
        cache = model.new_cache(mem)
        model.step(torch.full((2,), G.BOS), cache)
        cache.reorder(torch.tensor([1, 1, 0]))
        out = model.step(torch.tensor([5, 5, 5]), cache)
    assert out.shape == (3, len(vocab.tokens))
    assert torch.allclose(out[0], out[1], atol=1e-5)


def test_save_load_roundtrip(tmp_path):
    vocab = _vocab()
    cfg = G.GeneratorConfig(vocab_size=len(vocab.tokens), **TINY)
    model = G.FPDecoder(cfg).eval()
    G.save_generator(model, cfg, vocab, tmp_path / 'g', {'step': 1})
    m2, cfg2, v2 = G.load_generator(tmp_path / 'g')
    assert cfg2 == cfg and v2.tokens == vocab.tokens
    p, f = torch.rand(1, 2048), torch.randint(0, 9, (1, len(G.ELEMENTS)))
    t = torch.tensor([[G.BOS, 4, 5]])
    with torch.no_grad():
        assert torch.allclose(model(p, f, t), m2(p, f, t))


def _overfit(smiles_list, steps=300):
    vocab = G.Vocab.build(smiles_list, min_count=1)
    cfg = G.GeneratorConfig(vocab_size=len(vocab.tokens), **{**TINY, 'd_model': 64, 'd_ff': 128})
    torch.manual_seed(0)
    model = G.FPDecoder(cfg)
    ids = torch.as_tensor(np.stack([vocab.encode(s, cfg.max_len) for s in smiles_list]))
    probs = G.unpack_bits_torch(torch.as_tensor(G.pack_u8(morgan_packed(smiles_list))))
    formula = torch.as_tensor(np.stack([G.formula_vector(s) for s in smiles_list]))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = G.lm_loss(model(probs, formula, ids[:, :-1]), ids[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), vocab, probs, formula


def test_beam_search_recovers_overfit_structures_with_formula():
    smiles = [G.canonical_smiles(s) for s in [CAFFEINE, 'CC(=O)Oc1ccccc1C(=O)O', 'OCC1OC(O)C(O)C(O)C1O']]
    model, vocab, probs, formula = _overfit(smiles)
    for i, s in enumerate(smiles):
        out = G.beam_search(model, vocab, probs[i].numpy(), formula[i].numpy(), beam=8, n_return=5)
        assert len(out) >= 1
        assert out[0][0] == s
        for smi, lp in out:   # every returned structure has exactly the requested formula
            assert G.formula_vector(smi).tolist() == formula[i].tolist()
            assert np.isfinite(lp)


def test_sample_respects_formula():
    smiles = [G.canonical_smiles(s) for s in [CAFFEINE, 'CC(=O)Oc1ccccc1C(=O)O']]
    model, vocab, probs, formula = _overfit(smiles, steps=150)
    out = G.sample(model, vocab, probs[0].numpy(), formula[0].numpy(), n=16, temperature=1.0, seed=0)
    for smi, lp in out:
        assert G.formula_vector(smi).tolist() == formula[0].tolist()
    assert len({s for s, _ in out}) == len(out)    # deduped


# ------------------------------------------------------------------ evaluation helpers

def test_merge_rr():
    from generate_candidates import merged_rr
    # truth at base rank 3, generated insert after k=1 of 2 items -> base truth moves to 5
    assert merged_rr(base_rank=3, gen_rank=0, k=1, n_ins=2) == pytest.approx(1 / 5)
    # generated truth at gen position 2 -> final rank k+2
    assert merged_rr(base_rank=0, gen_rank=2, k=5, n_ins=10) == pytest.approx(1 / 7)
    # base truth above the insertion point is untouched
    assert merged_rr(base_rank=1, gen_rank=0, k=1, n_ins=10) == 1.0
    # pushed beyond 25 -> 0
    assert merged_rr(base_rank=20, gen_rank=0, k=5, n_ins=10) == 0.0
    # generated beyond the inserted slice does not count
    assert merged_rr(base_rank=0, gen_rank=5, k=5, n_ins=3) == 0.0


def test_recall_summary():
    from generate_candidates import recall_summary
    df = pd.DataFrame({'gen_rank': [1, 0, 12, 30, 0], 'best_tani': [1.0, 0.4, 1.0, 1.0, 0.6]})
    s = recall_summary(df)
    assert s['n'] == 5
    assert s['top1'] == pytest.approx(0.2) and s['top10'] == pytest.approx(0.2)
    assert s['top25'] == pytest.approx(0.4) and s['top100'] == pytest.approx(0.6)
    assert s['mrr25'] == pytest.approx((1 + 1 / 12) / 5)
    assert s['best_tani_mean'] == pytest.approx(0.8)
