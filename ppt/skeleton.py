"""2D skeleton -> posture features on the temporal grid, posture speed, holds and coarse boundary points.

The functions are copied from the research code used for the paper; only the parts that do not affect PPT (diagnostics
and the other temporal coordinates computed alongside) are removed. Pure numpy / scipy; no label is read.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import find_peaks

from . import config as C


def smooth(x: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average along axis 0 with edge padding."""
    x = np.asarray(x, float)
    if w <= 1:
        return x.copy()
    pad = w // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)])
    k = np.ones(w) / w
    flat = xp.reshape(len(xp), -1)
    out = np.stack([np.convolve(flat[:, i], k, mode="valid") for i in range(flat.shape[1])], 1)
    return out.reshape(len(x), *x.shape[1:])


def fill_gaps(x: np.ndarray, ok: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """x (T, c), ok (T,) -> (filled x, observed). Gaps of <= max_gap frames are interpolated and count as observed;
    longer gaps are filled only so that arrays stay finite and are marked unobserved."""
    x = np.asarray(x, float).copy()
    T = len(x)
    obs = ok.copy()
    if ok.sum() == 0:
        return x, np.zeros(T, bool)
    idx = np.arange(T)
    good = np.flatnonzero(ok)
    for c in range(x.shape[1]):
        x[~ok, c] = np.interp(idx[~ok], good, x[good, c])          # edges: nearest value
    k = 0
    while k < T:
        if ok[k]:
            k += 1
            continue
        e = k
        while e < T and not ok[e]:
            e += 1
        if e - k <= max_gap:
            obs[k:e] = True
        k = e
    return x, obs


def part_features(kp: np.ndarray, sc: np.ndarray, fps: float) -> dict:
    """(T, 17, 2) keypoints in image pixels and (T, 17) scores -> per-part features on native frames.
    Translation: each part relative to its reference point per frame; scale: trial-median torso length; no rotation."""
    kp, sc = np.asarray(kp, float), np.asarray(sc, float)
    T = len(kp)
    max_gap = int(round(C.MAX_GAP_SECONDS * fps))
    K = np.zeros_like(kp)
    O = np.zeros((T, 17), bool)
    for j in range(17):
        K[:, j], O[:, j] = fill_gaps(kp[:, j], sc[:, j] >= C.SCORE_THRESHOLD, max_gap)
    Ks = smooth(K, C.SMOOTH_WINDOW_FRAMES)
    mid = (K[:, 11] + K[:, 12]) / 2
    torso = np.linalg.norm((K[:, 5] + K[:, 6]) / 2 - mid, axis=1)
    tok = O[:, [5, 6, 11, 12]].all(1)
    scale = float(np.median(torso[tok] if tok.sum() >= 3 else torso))
    scale = scale if scale > 1e-6 else 1.0
    parts = {}
    for name, spec in C.PARTS.items():
        js = list(spec["joints"])
        if spec["reference"] == "mid_hip":
            refs, ref_s = [11, 12], (Ks[:, 11] + Ks[:, 12]) / 2
        else:
            r = int(spec["reference"])
            refs, ref_s = [r], Ks[:, r]
        allj = sorted(set(js) | set(refs))
        q = ((Ks[:, js] - ref_s[:, None]) / scale).reshape(T, -1)
        parts[name] = {"q": q, "obs": O[:, allj].all(1)}
    return parts


def interp_rows(X: np.ndarray, t) -> np.ndarray:
    """Linear interpolation of the rows of X (n, c) at fractional indices t."""
    X = np.asarray(X, float)
    t = np.asarray(t, float)
    idx = np.arange(len(X))
    if X.ndim == 1:
        return np.interp(t, idx, X)
    return np.stack([np.interp(t, idx, X[:, c]) for c in range(X.shape[1])], -1)


def to_grid(parts: dict, L: int) -> tuple[dict, dict]:
    """Native frames -> L-point grid on t/T (frame k <-> k / (T - 1)). Returns features Q and observed masks O per part."""
    Q, O = {}, {}
    for name, p in parts.items():
        T = len(p["q"])
        f = np.linspace(0, T - 1, L)
        lo, hi = np.floor(f).astype(int), np.ceil(f).astype(int)
        Q[name] = interp_rows(p["q"], f)
        O[name] = p["obs"][lo] & p["obs"][hi]
    return Q, O


def body_matrix(Q: dict) -> np.ndarray:
    """Concatenated part features, each part divided by the square root of its dimension: Z (L, 24)."""
    return np.concatenate([Q[b] / math.sqrt(Q[b].shape[1]) for b in Q], 1)


def coarse_boundaries(Q: dict, O: dict) -> list[float]:
    """Grid points 0, the at most two most prominent extrema of the first principal-component projection of Z, L - 1."""
    Z = body_matrix(Q)
    L = len(Z)
    obs = np.all([O[b] for b in Q], 0)
    if obs.sum() < 10:
        return [0.0, float(L - 1)]
    mu = Z[obs].mean(0)
    _, sv, vt = np.linalg.svd(Z[obs] - mu, full_matrices=False)
    p = (Z - mu) @ vt[0]
    rng = float(np.percentile(p[obs], 95) - np.percentile(p[obs], 5))
    if rng < C.COARSE_FLAT_RANGE:
        return [0.0, float(L - 1)]
    cand = []
    for sign in (1, -1):
        pk, pr = find_peaks(sign * p, prominence=C.COARSE_PROMINENCE_FRAC * rng)
        cand += [(float(pr["prominences"][i]), int(pk[i]), sign) for i in range(len(pk)) if obs[pk[i]]]
    cand.sort(key=lambda c: (-c[0], c[1]))
    min_sp = C.COARSE_MIN_SPACING_FRAC * (L - 1)
    sel = []
    for prom, i, sign in cand:
        ok = i >= min_sp and (L - 1 - i) >= min_sp and all(abs(i - s) >= min_sp for s in sel)
        if ok and len(sel) < C.COARSE_MAX_INTERNAL:
            sel.append(i)
    return [0.0] + sorted(float(s) for s in sel) + [float(L - 1)]


def detect_holds(sp: np.ndarray, obs_step: np.ndarray) -> list[tuple[int, int]]:
    """Runs of observed grid steps i (step i -> i + 1) with posture speed below HOLD_SPEED_FRAC x median (median over
    observed steps), or numerically zero, long enough. obs_step[i]: all parts observed at grid points i and i + 1."""
    L = len(sp) + 1
    obs_step = np.asarray(obs_step, bool)
    if not obs_step.any():
        return []
    med = float(np.median(sp[obs_step]))
    thr = C.HOLD_SPEED_FRAC * med
    low = obs_step & ((sp < thr) | (sp <= C.HOLD_ZERO_SPEED_TOL))
    out, k = [], 0
    while k < len(sp):
        if not low[k]:
            k += 1
            continue
        e = k
        while e < len(sp) and low[e]:
            e += 1
        if e - k >= C.HOLD_MIN_DURATION_FRAC * (L - 1):
            out.append((k, e))           # grid points k .. e
        k = e
    return out


def apply_holds(t: np.ndarray, tau: np.ndarray, holds: list[tuple[int, int]], fixed: list[float]) -> np.ndarray:
    """Time-linear between the ends of each piece of a hold; a hold is split at fixed points strictly inside it,
    whose values are kept."""
    tau = tau.copy()
    for h0, h1 in holds:
        knots = [float(h0)] + sorted(float(f) for f in fixed if h0 < f < h1) + [float(h1)]
        vals = [float(np.interp(x, t, tau)) for x in knots]
        for a, b, va, vb in zip(knots[:-1], knots[1:], vals[:-1], vals[1:]):
            if not vb > va:
                continue
            sl = (t >= a) & (t <= b)
            tau[sl] = va + (vb - va) * (t[sl] - a) / (b - a)
    return tau


def prepare(kp, sc, fps: float, duration: float) -> dict | None:
    """One trial's skeleton (T, 17, 2) / (T, 17) at `fps`, covering `duration` seconds -> grid inputs of PPT:
    Z (L, 24), observed mask (L,), posture speed (L - 1,), holds and inner coarse boundary points.
    Returns None when the skeleton covers less than MIN_COVERAGE of the trial (uniform sampling is then used)."""
    T = len(sc)
    if T / (float(duration) * float(fps)) < C.MIN_COVERAGE:
        return None
    Q, O = to_grid(part_features(np.asarray(kp), np.asarray(sc), float(fps)), C.L)
    Z = body_matrix(Q)
    sp = np.linalg.norm(np.diff(Z, axis=0), axis=1)
    bounds = coarse_boundaries(Q, O)
    obs = np.all([O[b] for b in Q], 0)
    holds = detect_holds(sp, obs[:-1] & obs[1:])
    return {"Z": Z, "obs": obs, "speed": sp, "holds": holds, "fixed": [float(int(round(b))) for b in bounds[1:-1]]}
