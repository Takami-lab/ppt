"""Training of the PPT weight network without class labels (Section 3.3), copied from the research code.

Loss = reconstruction + BETA x KL + LAMBDA x path-length penalty. The training-time time warp of the research code is
kept with strength WARP_SD = 0 (PPT): it is then the identity but still draws random numbers, which keeps the released
code bit-identical to the training that produced the released models (CPU, 8 threads, deterministic algorithms)."""
from __future__ import annotations

import time

import numpy as np
import torch

from . import config as C
from .coordinate import grid_coordinate, positions
from .model import build_models, weights_np, weights_t
from .skeleton import prepare


# ----------------------------------------------------------------------------- inputs
def inputs(items) -> dict:
    """items: iterable of (trial_id, kp, sc, fps, duration). Trials with too little skeleton coverage are listed and skipped."""
    ids, Z, OBS, SP, HOLDS, FIXED, fb = [], [], [], [], [], [], []
    for tid, kp, sc, fps, dur in items:
        g = prepare(kp, sc, fps, dur)
        if g is None:
            fb.append(tid)
            continue
        if g["Z"].shape != (C.L, 24) or not np.isfinite(g["Z"]).all():
            raise ValueError(f"{tid}: Z not finite or of unexpected shape")
        ids.append(tid)
        Z.append(g["Z"])
        OBS.append(g["obs"])
        SP.append(g["speed"])
        HOLDS.append(g["holds"])
        FIXED.append(g["fixed"])
    return {"ids": ids, "Z": np.asarray(Z), "OBS": np.asarray(OBS, bool), "SP": np.asarray(SP), "HOLDS": HOLDS, "FIXED": FIXED,
            "fallback": fb}


# ----------------------------------------------------------------------------- loss pieces
def _incr(x):
    """x + EPS_FRAC * mean (1.0 if the mean is 0), on a batch (B, L - 1)."""
    m = x.mean(1, keepdim=True)
    return x + C.EPS_FRAC * torch.where(m > 0, m, torch.ones_like(m))


def _coordinate(w, sp):
    """tau_C from d' = w s + floor. Returns tau (B, L) and d' (B, L - 1)."""
    dp = _incr(w * sp)
    c = torch.cumsum(dp, dim=1)
    return torch.cat([torch.zeros_like(c[:, :1]), c], dim=1) / c[:, -1:], dp


def _penalty(dp, sp):
    """Path-length regularization: sum_k p_k (r_k - 1) log r_k, r_k = q_k / p_k (Eq. (9))."""
    d = _incr(sp)
    p = d / d.sum(1, keepdim=True)
    h = (dp / dp.sum(1, keepdim=True)) / p
    return (p * (h - 1.0) * torch.log(h)).sum(1).mean()


def _canon(Zs, tau):
    """Postures at M_CANON equal steps of progress, linear interpolation. (B, L, 24), (B, L) -> (B, M, 24)."""
    B, L = tau.shape
    s = ((torch.arange(C.M_CANON, dtype=tau.dtype) + 0.5) / C.M_CANON).expand(B, C.M_CANON).contiguous()
    idx = torch.searchsorted(tau.detach().contiguous(), s, right=True).clamp(1, L - 1)
    lo, hi = torch.gather(tau, 1, idx - 1), torch.gather(tau, 1, idx)
    f = ((s - lo) / (hi - lo).clamp_min(1e-12)).clamp(0.0, 1.0)[..., None]
    gi = idx[..., None].expand(-1, -1, Zs.shape[2])
    return torch.gather(Zs, 1, gi - 1) * (1 - f) + torch.gather(Zs, 1, gi) * f


def warp(Zraw, obs, gen, sd: float = C.WARP_SD):
    """Random monotone time warp of a batch (identity for sd = 0). Returns the warped Zraw, obs and posture speed."""
    B, L, Ch = Zraw.shape
    v = torch.exp(sd * torch.randn(B, C.WARP_K, generator=gen))
    v = v / v.mean(1, keepdim=True)
    y = torch.cat([torch.zeros(B, 1), torch.cumsum(v, dim=1) / C.WARP_K], dim=1)
    u = torch.arange(L, dtype=torch.float32) / (L - 1)
    j = torch.clamp(torch.floor(u * C.WARP_K), max=C.WARP_K - 1).long()
    phi = y[:, j] + (u * C.WARP_K - j) * v[:, j] / C.WARP_K
    f = torch.clamp(phi * (L - 1), 0.0, float(L - 1))
    lo = torch.clamp(torch.floor(f).long(), max=L - 1)
    hi = torch.clamp(lo + 1, max=L - 1)
    r = (f - lo)[..., None]
    gl, gh = lo[..., None].expand(-1, -1, Ch), hi[..., None].expand(-1, -1, Ch)
    Zw = torch.gather(Zraw, 1, gl) * (1 - r) + torch.gather(Zraw, 1, gh) * r
    ow = torch.gather(obs, 1, lo) & torch.gather(obs, 1, hi)
    return Zw, ow, torch.linalg.norm(Zw[:, 1:] - Zw[:, :-1], dim=-1)


def loss(weight_net, recon_net, Zs, sp, obs, eps=None, lam: float = C.LAMBDA):
    """Reconstruction + BETA x KL + lam x penalty. eps None -> z = mean."""
    tau, dp = _coordinate(weights_t(weight_net(Zs)), sp)
    mu, lv = recon_net.encode(_canon(Zs, tau))
    z = mu if eps is None else mu + eps * torch.exp(0.5 * lv)
    rec = (((recon_net.decode(z, tau) - Zs) ** 2) * obs[..., None]).sum() / (obs.sum() * Zs.shape[2])
    kl = (-0.5 * (1 + lv - mu ** 2 - torch.exp(lv))).mean()
    pen = _penalty(dp, sp)
    return rec + C.BETA * kl + lam * pen, rec, kl, pen


# ----------------------------------------------------------------------------- training
def train(seed: int, I: dict, steps: int = C.STEPS, lam: float = C.LAMBDA, sd: float = C.WARP_SD):
    """One training. Returns (weight network, reconstruction network, z_mean, z_sd, positions of every trial of I, info)."""
    torch.set_num_threads(C.THREADS)
    torch.use_deterministic_algorithms(True)
    Z, OBS = I["Z"], I["OBS"]
    fidx = np.arange(len(I["ids"]))
    zf = Z[fidx][OBS[fidx]]
    mu, sdz = zf.mean(0), np.maximum(zf.std(0), 1e-6)
    mu_t, sd_t = torch.from_numpy(mu.astype(np.float32)), torch.from_numpy(sdz.astype(np.float32))
    weight_net, recon_net = build_models(seed)
    params = list(weight_net.parameters()) + list(recon_net.parameters())
    opt = torch.optim.Adam(params, lr=C.LR)
    g = torch.Generator().manual_seed(seed)
    ga = torch.Generator().manual_seed(seed + 1000)
    Zraw = torch.from_numpy(Z[fidx].astype(np.float32))
    Ob = torch.from_numpy(OBS[fidx])
    t1 = time.time()
    for step in range(1, steps + 1):
        bi = torch.randint(len(fidx), (C.BATCH,), generator=g)
        eps = torch.randn(C.BATCH, C.Z_DIM, generator=g)
        Zw, ow, spw = warp(Zraw[bi], Ob[bi], ga, sd)
        lo, rec, kl, pen = loss(weight_net, recon_net, (Zw - mu_t) / sd_t, spw, ow.float(), eps, lam=lam)
        if not torch.isfinite(lo):
            raise FloatingPointError(f"loss not finite at step {step}")
        opt.zero_grad()
        lo.backward()
        torch.nn.utils.clip_grad_norm_(params, C.CLIP)
        opt.step()
    w = weights_np(weight_net, ((Z - mu) / sdz).astype(np.float32))
    X = np.stack([positions(grid_coordinate(w[k] * I["SP"][k], I["HOLDS"][k], I["FIXED"][k])) for k in range(len(Z))])
    info = {"last_loss": float(lo), "last_rec": float(rec), "last_kl": float(kl), "last_penalty": float(pen),
            "seconds": round(time.time() - t1, 1), "n_fit_trials": int(len(fidx)), "steps": steps, "lambda": lam,
            "sigma": sd, "seed": seed}
    return weight_net, recon_net, mu, sdz, X, info


def save(path, weight_net, recon_net, mu, sd, info) -> None:
    torch.save({"weight_net": weight_net.state_dict(), "reconstruction_net": recon_net.state_dict(), "z_mean": mu,
                "z_sd": sd, "seed": info["seed"], "lambda": info["lambda"], "sigma": info["sigma"], "steps": info["steps"]}, path)
