"""Gymnasium environment wrapping :class:`FlappyCore`.

    import gymnasium as gym
    from flappy.env import FlappyBirdEnv
    env = FlappyBirdEnv()
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(1)

Works with any Gymnasium-compatible library (e.g. Stable-Baselines3).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import GameConfig
from .core import FlappyCore
from .features import OBS_DIM, observe

REWARD_ALIVE = 0.1     # per simulated frame
REWARD_PIPE = 1.0
REWARD_DEATH = -1.0


class FlappyBirdEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(
        self,
        cfg: GameConfig | None = None,
        frame_skip: int = 2,
        max_score: int | None = 500,
        randomize_gap: tuple[float, float] | None = None,
        randomize_speed: tuple[float, float] | None = None,
        randomize_spacing: tuple[int, int] | None = None,
        moving_prob: float = 0.0,
        render_mode: str | None = None,
    ):
        """
        Args:
            cfg: game rules. Defaults to the "Normal" difficulty.
            frame_skip: frames simulated per agent decision (a flap only
                happens on the first of them).
            max_score: episode is *truncated* at this score so training
                doesn't run forever once the agent is good.
            randomize_gap / randomize_speed / randomize_spacing: if set, each
                episode samples the gap size, pipe speed (px/frame) or pipe
                spacing (frames) from this range. Training on a spread of
                worlds gives one agent that copes with every difficulty.
            moving_prob: chance that an episode uses moving pipes.
        """
        super().__init__()
        self.base_cfg = cfg or GameConfig()
        self.frame_skip = frame_skip
        self.max_score = max_score
        self.randomize_gap = randomize_gap
        self.randomize_speed = randomize_speed
        self.randomize_spacing = randomize_spacing
        self.moving_prob = moving_prob
        self.render_mode = render_mode
        self.core = FlappyCore(self.base_cfg)
        self.observation_space = spaces.Box(-3.0, 3.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)   # 0 = glide, 1 = flap
        self._renderer = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        cfg = self.base_cfg
        rng = self.np_random
        change: dict = {}
        if self.randomize_gap:
            change["gap_size"] = float(rng.uniform(*self.randomize_gap))
        if self.randomize_speed:
            change["pipe_speed"] = float(rng.uniform(*self.randomize_speed))
        if self.randomize_spacing:
            lo, hi = self.randomize_spacing
            change["pipe_spacing_frames"] = int(rng.integers(lo, hi + 1))
        if self.moving_prob and rng.random() < self.moving_prob:
            change["moving_pipes"] = True
            change["gap_size"] = max(change.get("gap_size", cfg.gap_size), 180.0)
        if change:
            cfg = cfg.with_(**change)
        self.core.cfg = cfg
        self.core.reset(seed=int(self.np_random.integers(0, 2**31 - 1)))
        return observe(self.core), self._info()

    def step(self, action: int):
        reward = 0.0
        terminated = False
        for i in range(self.frame_skip):
            info = self.core.step(flap=(i == 0 and int(action) == 1))
            reward += REWARD_ALIVE
            if info.scored:
                reward += REWARD_PIPE
            if info.died:
                reward = REWARD_DEATH
                terminated = True
                break
        truncated = bool(self.max_score is not None and self.core.score >= self.max_score)
        return observe(self.core), reward, terminated, truncated, self._info()

    def _info(self) -> dict:
        return {"score": self.core.score, "frame": self.core.frame}

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            from .ui.headless import HeadlessRenderer
            self._renderer = HeadlessRenderer()
        return self._renderer.rgb_array(self.core)
