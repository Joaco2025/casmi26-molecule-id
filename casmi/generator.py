"""De novo structure generator: (predicted Morgan-2048 bit probabilities, molecular formula) -> SMILES.

A transformer decoder (trained from scratch, scripts/train_generator.py) reads a memory built from the encoder's bit
probabilities (MLP -> n_mem tokens) and one token per element count of the formula, and writes a stereo-free
canonical SMILES. Decoding (beam search or sampling) is formula-constrained: every token knows the heavy atoms it
adds, tokens that would exceed the remaining counts are masked and EOS is only allowed once every heavy-atom count is
used; finished strings must parse in RDKit and match the full formula (hydrogens included).

The decoder has its own key/value cache so CPU decoding (Kaggle, 4 CPUs) is linear in the length.
"""
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from torch import nn

RDLogger.DisableLog('rdApp.*')

ELEMENTS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I']
_EIDX = {e: i for i, e in enumerate(ELEMENTS)}
_H = _EIDX['H']
SPECIALS = ['<pad>', '<bos>', '<eos>', '<unk>']
PAD, BOS, EOS, UNK = 0, 1, 2, 3

_SMILES_RE = re.compile(r'(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%\d{2}|\d)')
_BRACKET_RE = re.compile(r'^\[(\d*)(se|as|[A-Z][a-z]?|[bcnops])')
_ORGANIC = {'B': 'B', 'C': 'C', 'N': 'N', 'O': 'O', 'S': 'S', 'P': 'P', 'F': 'F', 'I': 'I', 'Cl': 'Cl', 'Br': 'Br',
            'b': 'B', 'c': 'C', 'n': 'N', 'o': 'O', 's': 'S', 'p': 'P'}
_FORMULA_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


# ---------------------------------------------------------------- chemistry / tokens

def tokenize(smiles: str) -> list:
    return _SMILES_RE.findall(smiles)


def token_atoms(tok: str) -> dict:
    """Heavy atoms a SMILES token adds ({} for bonds, branches, ring closures). Hydrogens are not counted."""
    if tok in _ORGANIC:
        return {_ORGANIC[tok]: 1}
    if tok.startswith('['):
        m = _BRACKET_RE.match(tok)
        if m:
            el = m.group(2)
            el = el.capitalize() if el.islower() else el
            return {} if el == 'H' else {el: 1}
    return {}


def canonical_smiles(smiles):
    """Stereo- and isotope-free canonical SMILES of a single-fragment, net-neutral, radical-free molecule made only of
    ELEMENTS; None otherwise."""
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            return None
        charge = 0
        for a in mol.GetAtoms():
            if a.GetSymbol() not in _EIDX or a.GetNumRadicalElectrons():
                return None
            charge += a.GetFormalCharge()
            a.SetIsotope(0)
        if charge != 0:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol)
    except (ValueError, RuntimeError):
        return None


def formula_vector(smiles):
    """Element counts (hydrogens included) in ELEMENTS order, int16; None if unparsable or another element."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    v = np.zeros(len(ELEMENTS), np.int16)
    for a in mol.GetAtoms():
        i = _EIDX.get(a.GetSymbol())
        if i is None:
            return None
        v[i] += 1
        v[_H] += a.GetTotalNumHs()
    return v


def parse_formula(formula):
    """'C8H10N4O2' -> counts in ELEMENTS order (int16); None for charged / unknown-element / malformed formulas."""
    if not isinstance(formula, str) or not formula:
        return None
    tokens = _FORMULA_RE.findall(formula)
    if ''.join(e + n for e, n in tokens) != formula:
        return None
    v = np.zeros(len(ELEMENTS), np.int16)
    for e, n in tokens:
        if e not in _EIDX:
            return None
        v[_EIDX[e]] += int(n) if n else 1
    return v


class Vocab:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.index = {t: i for i, t in enumerate(self.tokens)}

    @classmethod
    def build(cls, smiles_iter, min_count: int = 1):
        cnt = Counter()
        for s in smiles_iter:
            cnt.update(tokenize(s))
        kept = sorted((t for t, c in cnt.items() if c >= min_count), key=lambda t: (-cnt[t], t))
        return cls(SPECIALS + kept)

    def encode(self, smiles: str, max_len: int):
        """[BOS, tokens..., EOS, PAD...] of length max_len (int64), or None (unknown token / too long)."""
        toks = tokenize(smiles)
        if ''.join(toks) != smiles or len(toks) + 2 > max_len:
            return None
        ids = [self.index.get(t, UNK) for t in toks]
        if UNK in ids:
            return None
        out = np.full(max_len, PAD, np.int64)
        out[:len(ids) + 2] = [BOS] + ids + [EOS]
        return out

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i >= len(SPECIALS):
                out.append(self.tokens[i])
        return ''.join(out)

    def atom_matrix(self) -> np.ndarray:
        """(V, len(ELEMENTS)) heavy atoms per token (the H column is always 0)."""
        m = np.zeros((len(self.tokens), len(ELEMENTS)), np.int16)
        for i, t in enumerate(self.tokens):
            if i < len(SPECIALS):
                continue
            for e, n in token_atoms(t).items():
                if e in _EIDX:
                    m[i, _EIDX[e]] += n
                else:     # element outside ELEMENTS: never allowed under a formula
                    m[i, :] = 999
        m[:, _H] = 0
        return m

    def to_json(self) -> str:
        return json.dumps(self.tokens)

    @classmethod
    def from_json(cls, s):
        return cls(json.loads(s) if isinstance(s, str) else s)


def allowed_mask(remaining: torch.Tensor, atom_matrix: torch.Tensor) -> torch.Tensor:
    """remaining (B, E) heavy-atom counts left (H column ignored), atom_matrix (V, E) -> (B, V) bool."""
    rem = remaining.clone()
    rem[:, _H] = 0
    ok = (atom_matrix.unsqueeze(0) <= rem.unsqueeze(1)).all(-1)
    ok[:, PAD] = False
    ok[:, BOS] = False
    ok[:, UNK] = False
    ok[:, EOS] = (rem == 0).all(-1)
    return ok


# ---------------------------------------------------------------- fingerprints / noise

def pack_u8(fps: np.ndarray) -> np.ndarray:
    """(n, 32) uint64 packed Morgan words (casmi.fingerprints) -> (n, 256) uint8, same little-endian bit order."""
    return np.ascontiguousarray(fps, dtype=np.uint64).view(np.uint8).reshape(len(fps), -1)


def unpack_bits_torch(packed: torch.Tensor) -> torch.Tensor:
    """(n, 256) uint8 -> (n, 2048) float32 bits; bit i of byte j is bit 8j+i (numpy bitorder='little')."""
    shifts = torch.arange(8, device=packed.device, dtype=torch.int16)
    bits = (packed.to(torch.int16).unsqueeze(-1) >> shifts) & 1
    return bits.reshape(packed.shape[0], -1).to(torch.float32)


class NoiseModel:
    """Turns true bits into encoder-like probabilities: each bit draws a value from the empirical quantiles of the
    encoder's predicted probability on true-on (q_on) or true-off (q_off) bits; a fraction p_clean of the rows stays
    clean (exact bits)."""

    def __init__(self, q_on, q_off, p_clean: float = 0.1):
        self.q_on = torch.as_tensor(np.asarray(q_on, np.float32))
        self.q_off = torch.as_tensor(np.asarray(q_off, np.float32))
        self.p_clean = float(p_clean)

    def _draw(self, q, u):
        pos = u * (len(q) - 1)
        lo = pos.floor().long().clamp(0, len(q) - 1)
        hi = (lo + 1).clamp(max=len(q) - 1)
        w = pos - lo
        return q[lo] * (1 - w) + q[hi] * w

    def sample(self, bits: torch.Tensor, gen=None) -> torch.Tensor:
        dev = bits.device
        q_on, q_off = self.q_on.to(dev), self.q_off.to(dev)
        u = torch.rand(bits.shape, generator=gen, device=dev)
        p = torch.where(bits > 0.5, self._draw(q_on, u), self._draw(q_off, u))
        clean = torch.rand((bits.shape[0], 1), generator=gen, device=dev) < self.p_clean
        return torch.where(clean, bits, p).clamp(0, 1)


# ---------------------------------------------------------------- model

@dataclass
class GeneratorConfig:
    vocab_size: int
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 2048
    n_mem: int = 16
    dropout: float = 0.1
    fp_hidden: int = 1024
    max_len: int = 152
    n_bits: int = 2048
    n_elements: int = len(ELEMENTS)
    max_count: int = 256


class _Layer(nn.Module):
    def __init__(self, cfg: GeneratorConfig):
        super().__init__()
        d = cfg.d_model
        self.h, self.dh, self.p = cfg.n_heads, d // cfg.n_heads, cfg.dropout
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o1 = nn.Linear(d, d)
        self.q2 = nn.Linear(d, d)
        self.kv2 = nn.Linear(d, 2 * d)
        self.o2 = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, cfg.d_ff), nn.GELU(), nn.Linear(cfg.d_ff, d))
        self.drop = nn.Dropout(cfg.dropout)

    def _split(self, x):          # (B, L, d) -> (B, H, L, dh)
        b, l, _ = x.shape
        return x.view(b, l, self.h, self.dh).transpose(1, 2)

    def _merge(self, x):
        b, _, l, _ = x.shape
        return x.transpose(1, 2).reshape(b, l, self.h * self.dh)

    def mem_kv(self, mem):
        k, v = self.kv2(mem).chunk(2, -1)
        return self._split(k), self._split(v)

    def forward(self, x, mk, mv, past=None):
        """x (B, L, d). Without `past`: causal over x. With past=(k, v) (B, H, T, dh): x attends to past + itself
        (no causal mask needed for one new token); returns (x, (k, v)) with the new keys appended."""
        p = self.p if self.training else 0.0
        q, k, v = (self._split(t) for t in self.qkv(self.ln1(x)).chunk(3, -1))
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        else:
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        x = x + self.drop(self.o1(self._merge(a)))
        q2 = self._split(self.q2(self.ln2(x)))
        x = x + self.drop(self.o2(self._merge(F.scaled_dot_product_attention(q2, mk, mv, dropout_p=p))))
        x = x + self.drop(self.ff(self.ln3(x)))
        return x, (k, v)


class DecodeCache:
    def __init__(self, mem_kv, t=0):
        self.mem_kv = mem_kv              # per layer (k, v) of the memory
        self.self_kv = [None] * len(mem_kv)
        self.t = t

    def reorder(self, idx: torch.Tensor):
        self.mem_kv = [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in self.mem_kv]
        self.self_kv = [None if kv is None else (kv[0].index_select(0, idx), kv[1].index_select(0, idx))
                        for kv in self.self_kv]


class FPDecoder(nn.Module):
    def __init__(self, cfg: GeneratorConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.fp_mlp = nn.Sequential(nn.Linear(cfg.n_bits, cfg.fp_hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                                    nn.Linear(cfg.fp_hidden, cfg.n_mem * d))
        self.mem_pos = nn.Parameter(torch.zeros(cfg.n_mem, d))
        self.elem_emb = nn.Embedding(cfg.n_elements, d)
        self.count_emb = nn.Embedding(cfg.max_count, d)
        self.mem_norm = nn.LayerNorm(d)
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        self.layers = nn.ModuleList(_Layer(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.vocab_size)
        nn.init.normal_(self.mem_pos, std=0.02)

    def memory(self, probs, formula):
        cfg = self.cfg
        b = probs.shape[0]
        fp = self.fp_mlp(probs.float()).view(b, cfg.n_mem, cfg.d_model) + self.mem_pos
        el = torch.arange(cfg.n_elements, device=probs.device)
        fm = self.elem_emb(el).unsqueeze(0) + self.count_emb(formula.long().clamp(0, cfg.max_count - 1))
        return self.mem_norm(torch.cat([fp, fm], 1))

    def forward(self, probs, formula, tokens):
        mem = self.memory(probs, formula)
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        for layer in self.layers:
            mk, mv = layer.mem_kv(mem)
            x, _ = layer(x, mk, mv)
        return self.out(self.ln_f(x))

    def new_cache(self, mem) -> DecodeCache:
        return DecodeCache([layer.mem_kv(mem) for layer in self.layers])

    def step(self, tok: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        """One decoding step for tokens (B,) at position cache.t -> logits (B, V); updates the cache."""
        pos = torch.full((1,), cache.t, device=tok.device, dtype=torch.long)
        x = (self.tok_emb(tok) + self.pos_emb(pos)).unsqueeze(1)
        for i, layer in enumerate(self.layers):
            mk, mv = cache.mem_kv[i]
            past = cache.self_kv[i]
            if past is None:
                b = x.shape[0]
                empty = x.new_zeros((b, layer.h, 0, layer.dh))
                past = (empty, empty)
            x, cache.self_kv[i] = layer(x, mk, mv, past)
        cache.t += 1
        return self.out(self.ln_f(x[:, 0]))


def lm_loss(logits, targets, label_smoothing: float = 0.0):
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=PAD,
                           label_smoothing=label_smoothing)


def save_generator(model: nn.Module, cfg: GeneratorConfig, vocab: Vocab, dir, meta: dict) -> None:
    d = Path(dir)
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().to(torch.float32) if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    torch.save(state, d / 'generator.pt')
    (d / 'generator.json').write_text(json.dumps({'cfg': asdict(cfg), 'vocab': vocab.tokens, 'meta': meta},
                                                 indent=1, default=str))


def load_generator(dir, device='cpu'):
    """(model in inference mode, cfg, vocab)."""
    d = Path(dir)
    js = json.loads((d / 'generator.json').read_text())
    cfg = GeneratorConfig(**js['cfg'])
    model = FPDecoder(cfg)
    model.load_state_dict(torch.load(d / 'generator.pt', map_location='cpu', weights_only=True))
    return model.to(device).train(False), cfg, Vocab(js['vocab'])


# ---------------------------------------------------------------- decoding

def _dedupe_key(smi, dedupe):
    if dedupe == 'identity':
        from casmi.metric import identity
        return identity(smi) or smi
    return smi


def _finish(vocab, ids, formula, seen, dedupe):
    can = canonical_smiles(vocab.decode(ids))
    if can is None:
        return None
    fv = formula_vector(can)
    if fv is None or not np.array_equal(fv, formula):
        return None
    key = _dedupe_key(can, dedupe)
    if key in seen:
        return None
    seen.add(key)
    return can


def _setup(model, probs, formula, n):
    dev = next(model.parameters()).device
    p = torch.as_tensor(np.asarray(probs, np.float32), device=dev).unsqueeze(0)
    f = torch.as_tensor(np.asarray(formula, np.int64), device=dev).unsqueeze(0)
    mem = model.memory(p, f).expand(n, -1, -1).contiguous()
    return dev, model.new_cache(mem)


@torch.no_grad()
def beam_search(model, vocab: Vocab, probs, formula, beam: int = 32, n_return: int = 100, max_len: int = None,
                dedupe: str = 'canonical') -> list:
    """Formula-constrained beam search -> [(smiles, log-prob)] sorted by log-prob (valid, formula-exact, unique)."""
    model.train(False)
    formula = np.asarray(formula, np.int16)
    max_len = min(max_len or model.cfg.max_len, model.cfg.max_len)
    dev, cache = _setup(model, probs, formula, 1)
    am = torch.as_tensor(vocab.atom_matrix(), device=dev)
    rem = torch.as_tensor(formula, device=dev).unsqueeze(0).clone()
    rem[:, _H] = 0
    scores = torch.zeros(1, device=dev)
    seqs = [[BOS]]
    logits = model.step(torch.full((1,), BOS, device=dev), cache)
    finished, seen = [], set()
    for t in range(1, max_len):
        logp = torch.log_softmax(logits.float(), -1)
        logp = logp.masked_fill(~allowed_mask(rem, am), float('-inf'))
        if t == max_len - 1:     # last position: only EOS
            keep = torch.full_like(logp, float('-inf'))
            keep[:, EOS] = logp[:, EOS]
            logp = keep
        total = (scores.unsqueeze(1) + logp).view(-1)
        k = min(2 * beam, total.numel())
        top_v, top_i = total.topk(k)
        nb, nt, ns = [], [], []
        V = logp.shape[1]
        for val, idx in zip(top_v.tolist(), top_i.tolist()):
            if val == float('-inf'):
                break
            b, tok = divmod(idx, V)
            if tok == EOS:
                can = _finish(vocab, seqs[b][1:], formula, seen, dedupe)
                if can is not None:
                    finished.append((can, val))
            elif len(nb) < beam:
                nb.append(b); nt.append(tok); ns.append(val)
        if len(finished) >= n_return or not nb:
            break
        bidx = torch.tensor(nb, device=dev)
        cache.reorder(bidx)
        rem = rem.index_select(0, bidx) - am[torch.tensor(nt, device=dev)]
        seqs = [seqs[b] + [tok] for b, tok in zip(nb, nt)]
        scores = torch.tensor(ns, device=dev)
        logits = model.step(torch.tensor(nt, device=dev), cache)
    finished.sort(key=lambda x: -x[1])
    return finished[:n_return]


@torch.no_grad()
def sample(model, vocab: Vocab, probs, formula, n: int = 64, temperature: float = 1.0, seed: int = 0,
           max_len: int = None, dedupe: str = 'canonical') -> list:
    """n formula-constrained samples in parallel -> unique valid [(smiles, log-prob)] sorted by log-prob."""
    model.train(False)
    formula = np.asarray(formula, np.int16)
    max_len = min(max_len or model.cfg.max_len, model.cfg.max_len)
    dev, cache = _setup(model, probs, formula, n)
    gen = torch.Generator(device=dev).manual_seed(seed)
    am = torch.as_tensor(vocab.atom_matrix(), device=dev)
    rem = torch.as_tensor(formula, device=dev).unsqueeze(0).repeat(n, 1)
    rem[:, _H] = 0
    tok = torch.full((n,), BOS, device=dev)
    out = torch.full((n, max_len), PAD, device=dev)
    out[:, 0] = BOS
    lp = torch.zeros(n, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    for t in range(1, max_len):
        logits = model.step(tok, cache).float()
        mask = allowed_mask(rem, am)
        if t == max_len - 1:
            mask[:, :] = False
            mask[:, EOS] = True
        logits = logits.masked_fill(~mask, float('-inf'))
        logp = torch.log_softmax(logits, -1)
        probs_t = torch.softmax(logits / temperature, -1)
        bad = ~torch.isfinite(probs_t).all(-1) | (probs_t.sum(-1) <= 0)
        probs_t[bad] = 0
        probs_t[bad, EOS] = 1
        nxt = torch.multinomial(probs_t, 1, generator=gen).squeeze(1)
        nxt = torch.where(alive, nxt, torch.full_like(nxt, PAD))
        lp = lp + torch.where(alive, logp.gather(1, nxt.clamp(min=0).unsqueeze(1)).squeeze(1), torch.zeros_like(lp))
        out[:, t] = nxt
        rem = rem - am[nxt] * alive.unsqueeze(1).to(am.dtype)
        alive = alive & (nxt != EOS)
        if not alive.any():
            break
        tok = nxt
    res, seen = [], set()
    for i in range(n):
        ids = out[i].tolist()
        if EOS not in ids or not np.isfinite(lp[i].item()):
            continue
        can = _finish(vocab, ids[1:], formula, seen, dedupe)
        if can is not None:
            res.append((can, float(lp[i])))
    res.sort(key=lambda x: -x[1])
    return res
