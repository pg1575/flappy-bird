"""Pure game logic. No pygame, no clocks, no rendering.

The simulation advances one frame per ``step`` call, so it runs exactly the
same whether a human is playing at 60 FPS, a viewer is watching the AI at
10x speed, or the trainer is running headless at thousands of frames a
second. Pipes spawn on a frame counter instead of a wall-clock timer, which
was the main thing stopping the old version from training quickly.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from . import config as C
from .config import GameConfig


@dataclass
class Pipe:
    x: float                 # centre x
    gap_y: float             # centre of the opening
    gap: float               # opening height
    passed: bool = False
    phase: float = 0.0       # for moving pipes
    base_y: float = 0.0
    vy: float = 0.0          # vertical drift per frame (moving pipes)

    @property
    def top(self) -> float:      # bottom edge of the upper pipe
        return self.gap_y - self.gap / 2

    @property
    def bottom(self) -> float:   # top edge of the lower pipe
        return self.gap_y + self.gap / 2

    @property
    def left(self) -> float:
        return self.x - C.PIPE_W / 2

    @property
    def right(self) -> float:
        return self.x + C.PIPE_W / 2


@dataclass
class StepInfo:
    """What happened during one frame. The renderer uses it for effects."""

    flapped: bool = False
    scored: bool = False
    died: bool = False
    death_cause: str | None = None   # "pipe" | "floor"
    events: list[str] = field(default_factory=list)


class FlappyCore:
    """The deterministic Flappy Bird world."""

    def __init__(self, cfg: GameConfig | None = None, seed: int | None = None):
        self.cfg = cfg or GameConfig()
        self.rng = random.Random(seed)
        self.reset(seed)

    # ── lifecycle ──────────────────────────────────────────────────────
    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng.seed(seed)
        self.bird_y: float = C.WORLD_H * 0.42
        self.bird_vy: float = 0.0
        self.pipes: list[Pipe] = []
        self.score: int = 0
        self.frame: int = 0
        self.alive: bool = True
        self.last_gap_y: float = C.FLOOR_Y / 2
        self._spawn_timer: int = 0
        self._spawn_pipe(x=self.cfg.first_pipe_x)

    # ── helpers ────────────────────────────────────────────────────────
    def current_gap(self) -> float:
        cfg = self.cfg
        if not cfg.ramp:
            return cfg.gap_size
        shrink = min(1.0, self.score / 40.0)
        return cfg.gap_size - (cfg.gap_size - cfg.ramp_min_gap) * shrink

    def _spawn_pipe(self, x: float) -> None:
        cfg = self.cfg
        gap = self.current_gap()
        extra = cfg.move_amp if cfg.moving_pipes else 0.0
        lo = cfg.gap_margin + gap / 2 + extra
        hi = C.FLOOR_Y - cfg.gap_margin - gap / 2 - extra
        lo = max(lo, self.last_gap_y - cfg.max_gap_shift)
        hi = min(hi, self.last_gap_y + cfg.max_gap_shift)
        gap_y = self.rng.uniform(lo, hi)
        self.last_gap_y = gap_y
        phase = self.rng.uniform(0, math.tau) if cfg.moving_pipes else 0.0
        self.pipes.append(Pipe(x=x, gap_y=gap_y, gap=gap, phase=phase, base_y=gap_y))

    def bird_rect(self) -> tuple[float, float, float, float]:
        """Hitbox as (left, top, right, bottom)."""
        return (C.BIRD_X - C.HITBOX_W / 2, self.bird_y - C.HITBOX_H / 2,
                C.BIRD_X + C.HITBOX_W / 2, self.bird_y + C.HITBOX_H / 2)

    def upcoming_pipes(self, n: int = 2) -> list[Pipe]:
        """The next ``n`` pipes whose right edge is still ahead of the bird's tail."""
        tail = C.BIRD_X - C.HITBOX_W / 2
        ahead = [p for p in self.pipes if p.right >= tail]
        return ahead[:n]

    # ── simulation ─────────────────────────────────────────────────────
    def step(self, flap: bool) -> StepInfo:
        info = StepInfo()
        if not self.alive:
            info.died = True
            return info
        cfg = self.cfg
        self.frame += 1

        if flap:
            self.bird_vy = cfg.flap_velocity
            info.flapped = True
        self.bird_vy = min(self.bird_vy + cfg.gravity, cfg.max_fall_speed)
        self.bird_y += self.bird_vy

        # The ceiling stops the bird instead of killing it. Pipes are treated
        # as infinitely tall, so flying over them isn't possible.
        top_limit = C.HITBOX_H / 2
        if self.bird_y < top_limit:
            self.bird_y = top_limit
            self.bird_vy = max(self.bird_vy, 0.0)

        # Pipes
        for p in self.pipes:
            p.x -= cfg.pipe_speed
            if cfg.moving_pipes:
                new_y = p.base_y + cfg.move_amp * math.sin(p.phase + self.frame * cfg.move_speed)
                p.vy = new_y - p.gap_y
                p.gap_y = new_y
        self.pipes = [p for p in self.pipes if p.right > -10]

        self._spawn_timer += 1
        if self._spawn_timer >= cfg.pipe_spacing_frames:
            self._spawn_timer = 0
            self._spawn_pipe(x=C.WORLD_W + C.PIPE_W)

        # Scoring: a pipe counts once its right edge is behind the bird.
        for p in self.pipes:
            if not p.passed and p.right < C.BIRD_X - C.HITBOX_W / 2:
                p.passed = True
                self.score += 1
                info.scored = True
                info.events.append("score")

        # Collisions
        l, t, r, b = self.bird_rect()
        if b >= C.FLOOR_Y:
            self.bird_y = C.FLOOR_Y - C.HITBOX_H / 2
            self._die(info, "floor")
            return info
        for p in self.pipes:
            if r > p.left and l < p.right and (t < p.top or b > p.bottom):
                self._die(info, "pipe")
                return info
        return info

    def _die(self, info: StepInfo, cause: str) -> None:
        self.alive = False
        info.died = True
        info.death_cause = cause
        info.events.append("die")

    # ── convenience for tests / UI ─────────────────────────────────────
    def snapshot(self) -> dict:
        return {
            "bird_y": self.bird_y, "bird_vy": self.bird_vy, "score": self.score,
            "frame": self.frame, "alive": self.alive,
            "pipes": [(p.x, p.gap_y, p.gap, p.passed) for p in self.pipes],
        }
