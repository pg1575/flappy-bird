"""Turn the world into the agent's normalised observation vector.

All values are scaled to roughly [-1, 1]. The old version fed raw pixel
values (in the hundreds) plus the ever-growing score straight into the
network, which made learning unstable.
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .core import FlappyCore

FEATURE_NAMES = [
    "Bird height",
    "Bird velocity",
    "Pipe 1 distance",
    "Pipe 1 gap offset",
    "Pipe 1 gap size",
    "Pipe 2 distance",
    "Pipe 2 gap offset",
    "Pipe 2 gap size",
    "Pipe 1 gap drift",
    "Pipe speed",
]
OBS_DIM = len(FEATURE_NAMES)


def observe(core: FlappyCore) -> np.ndarray:
    y = core.bird_y
    pipes = core.upcoming_pipes(2)
    vals = [
        y / C.FLOOR_Y * 2 - 1,
        core.bird_vy / core.cfg.max_fall_speed,
    ]
    for i in range(2):
        if i < len(pipes):
            p = pipes[i]
            vals += [
                (p.x - C.BIRD_X) / C.WORLD_W,
                (p.gap_y - y) / (C.FLOOR_Y / 2),
                p.gap / 300.0,
            ]
        else:
            vals += [1.2, 0.0, core.current_gap() / 300.0]
    vals.append(pipes[0].vy if pipes else 0.0)
    # Without this the agent can't tell Hard (fast pipes) from Normal, and its timing is off.
    vals.append((core.cfg.pipe_speed - 4.2) / 0.7)
    return np.asarray(vals, dtype=np.float32)
