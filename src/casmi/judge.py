"""Isomer judge: cross-encoder over (spectrum, candidate) -> one score per candidate.

Same peak transformer as casmi.encoder (so its trunk can start from a trained encoder), with two additions:
each peak token also carries the candidate's fragment annotation (explained flag, scaled penalty; see
casmi.judge_data) and the head token carries an embedding of the candidate's Morgan bits. Trained listwise against
same-mass decoys (the truth is candidate 0 of each list)."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from casmi.encoder import EncoderConfig, fourier
from casmi.judge_data import PEN_SCALE, PEN_STEP, UNEXPLAINED

N_ANN = 2


@dataclass
class JudgeConfig(EncoderConfig):
    cand_hidden: int = 512


class IsomerJudge(nn.Module):
    def __init__(self, cfg: JudgeConfig):
        super().__init__()
        self.cfg = cfg
        nf2 = 2 * cfg.n_freq
        self.peak_proj = nn.Linear(2 * nf2 + 1 + N_ANN, cfg.d_model)
        self.prec_proj = nn.Linear(nf2, cfg.d_model)
        self.adduct_emb = nn.Embedding(cfg.n_adducts, cfg.d_model)
        self.mode_emb = nn.Embedding(cfg.n_modes, cfg.d_model)
        self.cand_proj = nn.Sequential(nn.Linear(cfg.n_bits, cfg.cand_hidden), nn.GELU(),
                                       nn.Linear(cfg.cand_hidden, cfg.d_model))
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.score = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(),
                                   nn.Linear(cfg.d_model, 1))

    def forward(self, mz, it, mask, prec, adduct, mode, fp, expl, pen):
        cfg = self.cfg
        peaks = self.peak_proj(torch.cat([fourier(mz, cfg), fourier(prec.unsqueeze(-1) - mz, cfg), it.unsqueeze(-1),
                                          expl.unsqueeze(-1), pen.unsqueeze(-1)], -1))
        head = (self.prec_proj(fourier(prec, cfg)) + self.adduct_emb(adduct) + self.mode_emb(mode)
                + self.cand_proj(fp)).unsqueeze(1)
        x = torch.cat([head, peaks], dim=1)
        keep = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=~keep)
        return self.score(x[:, 0]).squeeze(-1)


def score_lists(model: IsomerJudge, tok: dict, fp: torch.Tensor, ann: torch.Tensor) -> torch.Tensor:
    """Scores (b, c) of c candidates per spectrum. `tok`: token tensors of b spectra; `fp` (b, c, n_bits) 0/1;
    `ann` (b, c, n_peaks) uint8 annotations."""
    b, c = fp.shape[:2]

    def rep(x):
        return x.unsqueeze(1).expand(b, c, *x.shape[1:]).reshape(b * c, *x.shape[1:])

    explained = ann != UNEXPLAINED
    pen = torch.where(explained, ann.to(torch.float32) * (PEN_STEP / PEN_SCALE), torch.zeros((), device=ann.device))
    s = model(rep(tok['mz']), rep(tok['it']), rep(tok['mask']), rep(tok['prec']), rep(tok['adduct']),
              rep(tok['mode']), fp.reshape(b * c, -1).to(torch.float32),
              explained.reshape(b * c, -1).to(torch.float32), pen.reshape(b * c, -1))
    return s.reshape(b, c)


def list_loss(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean softmax cross-entropy with the truth at index 0; candidates with valid == False are ignored."""
    s = scores.float().masked_fill(~valid, float('-inf'))
    return nn.functional.cross_entropy(s, torch.zeros(len(s), dtype=torch.long, device=s.device))


def save_judge(model: nn.Module, cfg: JudgeConfig, dir, meta: dict) -> None:
    d = Path(dir)
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().to(torch.float32) if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    torch.save(state, d / 'judge.pt')
    (d / 'judge.json').write_text(json.dumps({'cfg': asdict(cfg), 'meta': meta}, indent=1, sort_keys=True, default=str))


def load_judge(dir, device='cpu'):
    """Returns (model in inference mode, cfg)."""
    d = Path(dir)
    cfg = JudgeConfig.from_json(json.loads((d / 'judge.json').read_text())['cfg'])
    model = IsomerJudge(cfg)
    model.load_state_dict(torch.load(d / 'judge.pt', map_location='cpu', weights_only=True))
    return model.to(device).train(False), cfg


def init_from_encoder(model: IsomerJudge, encoder_dir) -> int:
    """Copy the trunk of a trained SpectrumEncoder (same d_model/layers) into the judge; the two annotation columns
    of peak_proj start at zero, so the judge starts as that encoder plus an untrained candidate path. Returns the
    number of tensors copied."""
    src = torch.load(Path(encoder_dir) / 'encoder.pt', map_location='cpu', weights_only=True)
    dst = model.state_dict()
    n = 0
    for k, v in src.items():
        if k.startswith('head.') or k not in dst:
            continue
        if k == 'peak_proj.weight':
            w = torch.zeros_like(dst[k])
            w[:, :v.shape[1]] = v
            dst[k] = w
        elif dst[k].shape == v.shape:
            dst[k] = v.clone()
        else:
            raise ValueError(f'shape mismatch for {k}: {tuple(v.shape)} vs {tuple(dst[k].shape)}')
        n += 1
    model.load_state_dict(dst)
    return n


def init_from_judge(model: IsomerJudge, judge_dir) -> int:
    """Copy every tensor of a saved judge (scripts/train_judge.py --init-judge: fine-tuning); the architecture must
    match (dropout may differ). Returns the number of tensors copied."""
    src = torch.load(Path(judge_dir) / 'judge.pt', map_location='cpu', weights_only=True)
    dst = model.state_dict()
    if set(src) != set(dst):
        raise ValueError(f'judge tensors differ: {sorted(set(src) ^ set(dst))[:5]}')
    for k, v in src.items():
        if dst[k].shape != v.shape:
            raise ValueError(f'shape mismatch for {k}: {tuple(v.shape)} vs {tuple(dst[k].shape)}')
    model.load_state_dict({k: v.to(dst[k].dtype) for k, v in src.items()})
    return len(src)


def predict_scores(model: IsomerJudge, tok: dict, fp: np.ndarray, ann: np.ndarray, batch: int = 64,
                   device='cpu') -> np.ndarray:
    """(b, c) float32 scores in inference mode. `tok` numpy token arrays of b spectra, `fp` (b, c, n_bits) or
    (c, n_bits) shared by all spectra, `ann` (b, c, n_peaks) uint8."""
    model.train(False).to(device)
    b = len(tok['prec'])
    out = []
    with torch.no_grad():
        for s in range(0, b, batch):
            t = {k: torch.as_tensor(np.asarray(v[s:s + batch])).to(device) for k, v in tok.items()}
            f = fp[s:s + batch] if fp.ndim == 3 else np.broadcast_to(fp, (len(t['prec']),) + fp.shape)
            out.append(score_lists(model, t, torch.as_tensor(np.array(f)).to(device),
                                   torch.as_tensor(np.asarray(ann[s:s + batch])).to(device)).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 0), np.float32)
