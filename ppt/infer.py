"""PPT and PPT w/o weights for one trial: 2D skeleton -> 16 frame positions in t/T."""
from __future__ import annotations

import numpy as np

from . import config as C
from .coordinate import grid_coordinate, positions, uniform_positions
from .model import weights_np
from .skeleton import prepare


def ppt_positions(kp, sc, fps: float, duration: float, model=None) -> tuple[np.ndarray, bool]:
    """16 positions x_k in t/T (multiply by the trial duration for seconds) and whether uniform sampling was used.

    kp (T, 17, 2) COCO-17 keypoints in pixels, sc (T, 17) confidences, sampled at `fps` over `duration` seconds.
    model: (network, z_mean, z_sd) from ppt.model.load for PPT; None for PPT w/o weights."""
    g = prepare(kp, sc, fps, duration)
    if g is None:
        return uniform_positions(), True
    s = g["speed"]
    if model is not None:
        weight_net, mu, sd = model
        w = weights_np(weight_net, ((g["Z"][None] - mu) / sd).astype(np.float32))[0]
        s = w * s
    x = positions(grid_coordinate(s, g["holds"], g["fixed"]), C.L, C.N_FRAMES)
    return x, False
