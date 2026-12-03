"""A game instance with all the "juice": sounds, particles, shake, flash,
floating score text and the classic death fall. Every screen (Play, Watch,
Train, Versus) uses this, so they all look and feel the same.
"""
from __future__ import annotations

import math

import pygame

from .. import config as C
from ..config import GameConfig
from ..core import FlappyCore, StepInfo
from .assets import ACCENT, WHITE, Assets, text
from .digits import draw_number
from .effects import Flash, FloatingText, Particles, Shake
from .renderer import WorldRenderer, bird_angle

BIRD_RGB = {"blue": (82, 178, 230), "red": (232, 84, 64), "yellow": (250, 200, 50)}


class GameView:
    def __init__(self, assets: Assets, renderer: WorldRenderer, cfg: GameConfig,
                 seed: int | None = None, theme: str = "day", bird: str = "blue",
                 pipe: str = "green", sound: bool = True):
        self.a = assets
        self.r = renderer
        self.core = FlappyCore(cfg, seed)
        self.theme, self.bird, self.pipe = theme, bird, pipe
        self.sound = sound
        self.particles = Particles()
        self.shake = Shake()
        self.flash = Flash()
        self.floats = FloatingText()
        self.tick = 0                # drives scrolling + wing flaps
        self.idle = True             # "get ready" bobbing
        self.death_y = 0.0
        self.death_vy = 0.0
        self.death_angle = 0.0
        self.dead_frames = 0
        self._die_sound_at = -1

    # ── simulation ─────────────────────────────────────────────────────
    def step(self, flap: bool, fx: bool = True) -> StepInfo:
        self.idle = False
        info = self.core.step(flap)
        if not info.died:
            self.tick += 1
        if not fx:
            if info.died:
                self._start_death(info, quiet=True)
            return info
        if info.flapped:
            self._sfx("wing")
            self.particles.burst(C.BIRD_X - 26, self.core.bird_y + 10, (255, 255, 255), n=4,
                                 speed=2.2, size=(2, 4), life=(10, 18), gravity=0.05,
                                 angle=math.pi * 0.8, spread=1.2)
        if info.scored:
            self._sfx("point")
            self.floats.add("+1", C.BIRD_X + 20, self.core.bird_y - 62, ACCENT)
            self.particles.burst(C.BIRD_X, self.core.bird_y, ACCENT, n=10, speed=4.5,
                                 size=(2, 4), life=(18, 30), gravity=0.12)
        if info.died:
            self._start_death(info)
        return info

    def _start_death(self, info: StepInfo, quiet: bool = False) -> None:
        self.death_y = self.core.bird_y
        self.death_vy = -4.0 if info.death_cause == "pipe" else 0.0
        self.death_angle = bird_angle(self.core.bird_vy)
        self.dead_frames = 0
        if quiet:
            return
        self._sfx("hit")
        self.flash.trigger(230)
        self.shake.kick(14)
        col = BIRD_RGB.get(self.bird, WHITE)
        self.particles.burst(C.BIRD_X, self.core.bird_y, col, n=22, speed=6.5, size=(3, 7),
                             life=(30, 55), gravity=0.3)
        self.particles.burst(C.BIRD_X, self.core.bird_y, WHITE, n=10, speed=5, size=(2, 4),
                             life=(20, 35), gravity=0.2)
        self._die_sound_at = 14 if info.death_cause == "pipe" else -1

    def update_fx(self) -> None:
        """Advance effects and the death fall. Call once per rendered frame."""
        self.particles.update()
        self.shake.update()
        self.flash.update()
        self.floats.update()
        if self.idle:
            self.tick += 1
        if not self.core.alive:
            self.dead_frames += 1
            if self.dead_frames == self._die_sound_at:
                self._sfx("die")
            floor = C.FLOOR_Y - C.BIRD_H / 2 + 6
            if self.death_y < floor:
                self.death_vy = min(self.death_vy + 0.6, 14)
                self.death_y = min(floor, self.death_y + self.death_vy)
                self.death_angle = max(-90.0, self.death_angle - 7)

    @property
    def fall_done(self) -> bool:
        return (not self.core.alive and self.death_y >= C.FLOOR_Y - C.BIRD_H / 2 + 6
                and self.dead_frames > 30)

    def _sfx(self, name: str) -> None:
        if self.sound:
            self.a.play(name)

    # ── drawing ────────────────────────────────────────────────────────
    def render(self, **overlays) -> pygame.Surface:
        """Render the world (plus effects) and return the 576x900 surface."""
        override = None
        wing = None
        if self.idle:
            override = (self.core.bird_y + math.sin(self.tick * 0.12) * 9, 0.0)
        elif not self.core.alive:
            override = (self.death_y, self.death_angle)
            wing = 1
        v = self.r.draw(self.core, self.theme, self.bird, self.pipe, scroll_frame=self.tick,
                        bird_override=override, wing_frame=wing, **overlays)
        self.particles.draw(v)
        self.floats.draw(v, self.a.font(34))
        self.flash.draw(v)
        return v

    def draw(self, surf: pygame.Surface, pos: tuple[int, int], score: bool = True,
             label: str | None = None, **overlays) -> pygame.Rect:
        v = self.render(**overlays)
        if score:
            self.draw_score(v)
        if label:
            text(v, label, self.a.font(26), (C.WORLD_W // 2, 30), WHITE, anchor="center", outline=3)
        dx, dy = self.shake.offset()
        rect = pygame.Rect(pos[0], pos[1], C.WORLD_W, C.WORLD_H)
        prev_clip = surf.get_clip()
        surf.set_clip(rect)          # keep the shake inside the viewport
        if dx or dy:
            surf.fill((0, 0, 0), rect)
        surf.blit(v, (pos[0] + dx, pos[1] + dy))
        surf.set_clip(prev_clip)
        return rect

    def draw_score(self, v: pygame.Surface, y: int = 110) -> None:
        if self.idle:
            return
        draw_number(v, self.core.score, (C.WORLD_W // 2, y), cell=10)
