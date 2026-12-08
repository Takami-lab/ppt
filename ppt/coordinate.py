"""Temporal coordinate on the grid and the frame positions (Section 3, Eq. (1)).

Copied from the research code used for the paper (the path-length coordinate without internal knots, the hold step and
the generalized inverse)."""
from __future__ import annotations

import numpy as np

from . import config as C
from .skeleton import apply_holds


def increments(speed: np.ndarray) -> np.ndarray:
    """d_k = s_k + epsilon * mean(s) (mean replaced by 1 if it is 0)."""
    m = speed.mean()
    return speed + C.EPS_FRAC * (m if m > 0 else 1.0)


def _clock(A: np.ndarray, kn: list[tuple[float, float]], L: int) -> tuple[np.ndarray, np.ndarray]:
    """tau piecewise in cumulative path length between knots, on grid points plus knots."""
    grid = np.arange(L, dtype=float)
    gs = np.array([k[0] for k in kn])
    us = np.array([k[1] for k in kn])
    t = np.unique(np.concatenate([grid, gs]))
    At = np.interp(t, grid, A)
    Ak = np.interp(gs, grid, A)
    tau = np.empty_like(t)
    for j in range(len(gs) - 1):
        sl = (t >= gs[j]) & (t <= gs[j + 1])
        tau[sl] = us[j] + (us[j + 1] - us[j]) * (At[sl] - Ak[j]) / (Ak[j + 1] - Ak[j])
    tau[np.searchsorted(t, gs)] = us
    return t, tau


def grid_coordinate(s: np.ndarray, holds, fixed, L: int = C.L) -> tuple[np.ndarray, np.ndarray]:
    """Coordinate (t, tau) on the grid from per-interval quantities s (posture speed for PPT w/o weights, w * s for PPT),
    with the hold step."""
    A = np.concatenate([[0.0], np.cumsum(increments(np.asarray(s, float)))])
    t, tau = _clock(A, [(0.0, 0.0), (L - 1.0, 1.0)], L)
    tau = apply_holds(t, tau, holds, fixed)
    return np.asarray(t, float), np.asarray(tau, float)


def positions(clock: tuple[np.ndarray, np.ndarray], L: int = C.L, n: int = C.N_FRAMES) -> np.ndarray:
    """x_k in t/T where the coordinate reaches u_k = (k + 0.5) / n."""
    t, tau = clock
    if not np.all(np.diff(tau) > 0):
        raise ValueError("coordinate is not strictly increasing")
    return np.interp((np.arange(n) + 0.5) / n, tau, t) / (L - 1)


def uniform_positions(n: int = C.N_FRAMES) -> np.ndarray:
    return (np.arange(n) + 0.5) / n
