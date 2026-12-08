"""Weight network f_theta and skeleton reconstruction network (Section 3.3), copied from the research code.

Layer names and creation order are kept so that the released weights load and training is bit-reproducible."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from . import config as C


class WeightNet(nn.Module):
    """Weight network: standardized Z (B, L, 24) -> h (B, L - 1); weights w = exp(log(C_MAX) * tanh(h))."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(24, 64, 5, padding=2)
        self.c2 = nn.Conv1d(64, 64, 5, padding=2)
        self.c3 = nn.Conv1d(64, 64, 5, padding=2)
        self.gru = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.lin = nn.Linear(128, 1)
        self.act = nn.GELU()

    def forward(self, Zs):
        x = Zs.transpose(1, 2)
        x = self.act(self.c3(self.act(self.c2(self.act(self.c1(x))))))
        y, _ = self.gru(x.transpose(1, 2))
        o = self.lin(y).squeeze(-1)
        return 0.5 * (o[:, :-1] + o[:, 1:])


class ReconstructionNet(nn.Module):
    """Reconstruction network used only in training: encoder of M_CANON canonical postures, decoder over progress."""

    def __init__(self):
        super().__init__()
        self.e1 = nn.Conv1d(24, 64, 5, padding=2)
        self.e2 = nn.Conv1d(64, 64, 5, padding=2)
        self.eo = nn.Linear(64 * C.M_CANON, 2 * C.Z_DIM)
        self.d1 = nn.Linear(C.Z_DIM + 1 + 2 * C.N_FREQ, 128)
        self.d2 = nn.Linear(128, 128)
        self.d3 = nn.Linear(128, 24)
        self.act = nn.GELU()

    def encode(self, Zc):
        x = self.act(self.e2(self.act(self.e1(Zc.transpose(1, 2)))))
        mu, lv = self.eo(x.flatten(1)).chunk(2, dim=1)
        return mu, lv

    def decode(self, z, s):
        f = torch.arange(1, C.N_FREQ + 1, dtype=s.dtype) * (2 * math.pi)
        ang = s[..., None] * f
        inp = torch.cat([z[:, None, :].expand(-1, s.shape[1], -1), s[..., None], torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.d3(self.act(self.d2(self.act(self.d1(inp)))))


def build_models(seed: int):
    torch.manual_seed(seed)
    return WeightNet(), ReconstructionNet()


def weights_t(h):
    return torch.exp(math.log(C.C_MAX) * torch.tanh(h))


def weights_np(weight_net, Zs_np: np.ndarray, batch: int = 512) -> np.ndarray:
    """Inference: weights (n, L - 1) for standardized Z (n, L, 24)."""
    out = []
    weight_net.eval()
    with torch.no_grad():
        for i in range(0, len(Zs_np), batch):
            out.append(weights_t(weight_net(torch.from_numpy(Zs_np[i:i + batch]))).numpy())
    return np.concatenate(out) if out else np.zeros((0, Zs_np.shape[1] - 1))


# numpy objects stored in the model files (z_mean, z_sd); allowed so that torch.load can run with weights_only=True
torch.serialization.add_safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float64))])


def load(path) -> tuple[WeightNet, np.ndarray, np.ndarray]:
    """A released PPT model file -> (weight network, z_mean, z_sd)."""
    st = torch.load(path, map_location="cpu", weights_only=True)
    weight_net, _ = build_models(int(st["seed"]))
    weight_net.load_state_dict(st["weight_net"])
    weight_net.eval()
    return weight_net, np.asarray(st["z_mean"]), np.asarray(st["z_sd"])
