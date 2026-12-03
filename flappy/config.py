"""Central configuration: world geometry, physics and difficulty presets.

All units are logical pixels and frames (the game is simulated at 60 FPS).
Keeping these in one place means the engine, the renderer and the RL
environment always agree on the rules of the world.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace

# ── World geometry (matches the original 2x-scaled sprites) ──────────────
WORLD_W = 576
WORLD_H = 900
FLOOR_Y = 800            # top of the ground strip
BIRD_X = 140             # fixed horizontal bird position (centre)
BIRD_W = 68              # sprite size after 2x scaling
BIRD_H = 48
HITBOX_W = 52            # slightly forgiving hitbox, feels fairer
HITBOX_H = 38
PIPE_W = 104
FPS = 60


@dataclass(frozen=True)
class GameConfig:
    """Tunable rules of the game. Frozen so a running game can't drift."""

    gravity: float = 0.42
    flap_velocity: float = -8.2
    max_fall_speed: float = 11.0
    pipe_speed: float = 4.0
    pipe_spacing_frames: int = 92      # frames between pipe spawns
    gap_size: float = 210.0            # vertical opening between pipes
    gap_margin: float = 110.0          # min distance of gap from ceiling/floor
    max_gap_shift: float = 260.0       # max jump of gap centre between pipes
    ramp: bool = False                 # shrink the gap as the score grows
    ramp_min_gap: float = 165.0
    moving_pipes: bool = False         # pipes drift up and down
    move_amp: float = 40.0
    move_speed: float = 0.025
    first_pipe_x: float = WORLD_W + 60

    def to_dict(self) -> dict:
        return asdict(self)

    def with_(self, **kw) -> "GameConfig":
        return replace(self, **kw)


DIFFICULTIES: dict[str, GameConfig] = {
    "Easy": GameConfig(gap_size=250.0, pipe_speed=3.6, max_gap_shift=200.0),
    "Normal": GameConfig(),
    "Hard": GameConfig(gap_size=180.0, pipe_speed=4.6, pipe_spacing_frames=84),
    "Insane": GameConfig(gap_size=215.0, pipe_speed=4.4, pipe_spacing_frames=88,
                         moving_pipes=True, ramp=True, ramp_min_gap=180.0),
}
DIFFICULTY_NAMES = list(DIFFICULTIES)

# Medal thresholds, like the original mobile game.
MEDALS = [(40, "platinum"), (30, "gold"), (20, "silver"), (10, "bronze")]


def medal_for(score: int) -> str | None:
    for threshold, name in MEDALS:
        if score >= threshold:
            return name
    return None
