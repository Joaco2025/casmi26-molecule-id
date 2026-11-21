"""Peak transformer: MS/MS spectrum -> 2048 Morgan-bit logits (single fingerprint head).

Input is the dict produced by `casmi.encoder_data.token_arrays`. Pre-norm transformer encoder over
[precursor token, peak tokens]; the head reads the precursor position."""
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from casmi.encoder_data import ADDUCT_VOCAB


@dataclass
class EncoderConfig:
    n_bits: int = 2048
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.1
    n_freq: int = 32
    lambda_min: float = 0.01
    lambda_max: float = 1000.0
    n_adducts: int = len(ADDUCT_VOCAB) + 1
    n_modes: int = 3

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, s):
        return cls(**(json.loads(s) if isinstance(s, str) else s))


def fourier(x: torch.Tensor, cfg: EncoderConfig) -> torch.Tensor:
    """sin/cos of 2*pi*x/lambda_k with n_freq log-spaced wavelengths in [lambda_min, lambda_max] -> (..., 2*n_freq)."""
    lam = torch.logspace(math.log10(cfg.lambda_min), math.log10(cfg.lambda_max), cfg.n_freq,
                         dtype=torch.float64, device=x.device)
    # float64 phase: x/0.01 reaches ~1e5 rad, beyond float32 precision for sin/cos
    ang = 2 * math.pi * x.to(torch.float64).unsqueeze(-1) / lam
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(torch.float32)


class SpectrumEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        nf2 = 2 * cfg.n_freq
        self.peak_proj = nn.Linear(2 * nf2 + 1, cfg.d_model)
        self.prec_proj = nn.Linear(nf2, cfg.d_model)
        self.adduct_emb = nn.Embedding(cfg.n_adducts, cfg.d_model)
        self.mode_emb = nn.Embedding(cfg.n_modes, cfg.d_model)
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, activation='gelu',
                                           batch_first=True, norm_first=True)
        # nested-tensor fast path off: it changes shapes/numerics with padding in inference mode
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, 1024), nn.GELU(),
                                  nn.Linear(1024, cfg.n_bits))

    def forward(self, mz, it, mask, prec, adduct, mode):
        cfg = self.cfg
        peaks = self.peak_proj(torch.cat([fourier(mz, cfg), fourier(prec.unsqueeze(-1) - mz, cfg), it.unsqueeze(-1)], -1))
        head = (self.prec_proj(fourier(prec, cfg)) + self.adduct_emb(adduct) + self.mode_emb(mode)).unsqueeze(1)
        x = torch.cat([head, peaks], dim=1)
        keep = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=~keep)
        return self.head(x[:, 0])


def save_encoder(model: nn.Module, cfg: EncoderConfig, dir, meta: dict) -> None:
    d = Path(dir)
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().to(torch.float32) if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    torch.save(state, d / 'encoder.pt')
    (d / 'encoder.json').write_text(json.dumps({'cfg': asdict(cfg), 'meta': meta}, indent=1, sort_keys=True, default=str))


def load_encoder(dir, device='cpu'):
    """Returns (model in inference mode, cfg)."""
    d = Path(dir)
    cfg = EncoderConfig.from_json(json.loads((d / 'encoder.json').read_text())['cfg'])
    model = SpectrumEncoder(cfg)
    model.load_state_dict(torch.load(d / 'encoder.pt', map_location='cpu', weights_only=True))
    return model.to(device).train(False), cfg


def predict_probs(model: nn.Module, tokens: dict, batch: int = 1024, device='cpu') -> np.ndarray:
    """Sigmoid probabilities (b, n_bits) float32, in inference mode under no_grad."""
    was_training = model.training
    model.train(False)
    model.to(device)
    n = len(tokens['prec'])
    out = []
    with torch.no_grad():
        for s in range(0, n, batch):
            t = {k: torch.as_tensor(np.asarray(v[s:s + batch])).to(device) for k, v in tokens.items()}
            logits = model(t['mz'], t['it'], t['mask'], t['prec'], t['adduct'], t['mode'])
            out.append(torch.sigmoid(logits).float().cpu().numpy())
    model.train(was_training)
    return np.concatenate(out, 0).astype(np.float32) if out else np.zeros((0, model.cfg.n_bits), np.float32)
