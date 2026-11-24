"""Formula-conditioned peak transformer: MS/MS spectrum + a molecular formula -> Morgan-bit logits.

Same backbone as `casmi.encoder.SpectrumEncoder` (pre-norm transformer over [precursor token, peak tokens], head on the
precursor position). Two additions, both zero when no formula is given (`has_form` False), so one model also runs
formula-free:
  precursor token  += projection of the formula and of the precursor-ion atoms (element counts)
  each peak token  += projection of its subformula annotation (casmi.fencoder_data): subformula, neutral loss
                      (precursor ion - subformula), explained flag, mass error / tolerance, number of alternatives
At inference the formula is the candidate's: the model runs once per distinct formula of the mass window and each
candidate is compared with the prediction made under its own formula. Input: the dict of
`casmi.fencoder_data.formula_tokens` (keys MODEL_KEYS). Own code and weights; nothing external."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from casmi.encoder import EncoderConfig, fourier
from casmi.fencoder_data import ELEMENTS, N_ELEM

MODEL_KEYS = ['mz', 'it', 'mask', 'prec', 'adduct', 'mode', 'form', 'has_form', 'pion', 'sub', 'expl', 'err', 'nalt']
# rough upper range of each element count in natural products / drug-like molecules (input scaling only)
_SCALE = {'C': 50.0, 'H': 100.0, 'N': 10.0, 'O': 30.0}


@dataclass
class FEncoderConfig(EncoderConfig):
    n_elem: int = N_ELEM


class FormulaEncoder(nn.Module):
    def __init__(self, cfg: FEncoderConfig):
        super().__init__()
        self.cfg = cfg
        nf2 = 2 * cfg.n_freq
        e2 = 2 * cfg.n_elem
        self.peak_proj = nn.Linear(2 * nf2 + 1, cfg.d_model)
        self.prec_proj = nn.Linear(nf2, cfg.d_model)
        self.adduct_emb = nn.Embedding(cfg.n_adducts, cfg.d_model)
        self.mode_emb = nn.Embedding(cfg.n_modes, cfg.d_model)
        self.form_proj = nn.Linear(2 * e2, cfg.d_model)        # formula + precursor-ion atoms
        self.ann_proj = nn.Linear(2 * e2 + 3, cfg.d_model)     # subformula + loss + (explained, error, alternatives)
        self.register_buffer('scale', torch.tensor([_SCALE.get(e, 5.0) for e in ELEMENTS][:cfg.n_elem]),
                             persistent=False)
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, 1024), nn.GELU(),
                                  nn.Linear(1024, cfg.n_bits))

    def _counts(self, c: torch.Tensor) -> torch.Tensor:
        c = c.to(torch.float32)
        return torch.cat([c / self.scale, torch.log1p(c)], dim=-1)

    def forward(self, mz, it, mask, prec, adduct, mode, form, has_form, pion, sub, expl, err, nalt):
        cfg = self.cfg
        hf = has_form.to(torch.float32)
        ex = expl.to(torch.float32).unsqueeze(-1)
        sub = sub.to(torch.float32) * ex
        loss = (pion.to(torch.float32).unsqueeze(1) - sub).clamp_min(0) * ex
        ann = torch.cat([self._counts(sub), self._counts(loss), ex, err.to(torch.float32).unsqueeze(-1) * ex,
                         torch.log1p(nalt.to(torch.float32)).unsqueeze(-1) / 3.0], dim=-1)
        peaks = self.peak_proj(torch.cat([fourier(mz, cfg), fourier(prec.unsqueeze(-1) - mz, cfg), it.unsqueeze(-1)], -1))
        peaks = peaks + self.ann_proj(ann) * hf[:, None, None]
        head = self.prec_proj(fourier(prec, cfg)) + self.adduct_emb(adduct) + self.mode_emb(mode)
        head = head + self.form_proj(torch.cat([self._counts(form), self._counts(pion)], dim=-1)) * hf[:, None]
        x = torch.cat([head.unsqueeze(1), peaks], dim=1)
        keep = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=~keep)
        return self.head(x[:, 0])


def save_fencoder(model: nn.Module, cfg: FEncoderConfig, dir, meta: dict) -> None:
    d = Path(dir)
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().to(torch.float32) if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    torch.save(state, d / 'fencoder.pt')
    (d / 'fencoder.json').write_text(json.dumps({'cfg': asdict(cfg), 'meta': meta}, indent=1, sort_keys=True, default=str))


def load_fencoder(dir, device='cpu'):
    """Returns (model in inference mode, cfg)."""
    d = Path(dir)
    cfg = FEncoderConfig.from_json(json.loads((d / 'fencoder.json').read_text())['cfg'])
    model = FormulaEncoder(cfg)
    model.load_state_dict(torch.load(d / 'fencoder.pt', map_location='cpu', weights_only=True))
    return model.to(device).train(False), cfg


def predict_probs_f(model: nn.Module, tokens: dict, batch: int = 512, device='cpu') -> np.ndarray:
    """Sigmoid probabilities (b, n_bits) float32 for a `formula_tokens` dict, in inference mode under no_grad."""
    was_training = model.training
    model.train(False)
    model.to(device)
    n = len(tokens['prec'])
    out = []
    with torch.no_grad():
        for s in range(0, n, batch):
            t = {k: torch.as_tensor(np.asarray(tokens[k][s:s + batch])).to(device) for k in MODEL_KEYS}
            out.append(torch.sigmoid(model(**t)).float().cpu().numpy())
    model.train(was_training)
    return np.concatenate(out, 0).astype(np.float32) if out else np.zeros((0, model.cfg.n_bits), np.float32)
