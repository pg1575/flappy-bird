"""Draws a :class:`FlappyCore` world into a 576x900 viewport.

The renderer only *reads* the simulation, so the same game can be drawn at
60 FPS, every 10th frame during fast-forward, or not at all while training.
"""
from __future__ import annotations

import math

import pygame

from .. import config as C
from ..core import FlappyCore
from .assets import Assets, ACCENT, ACCENT_2, WHITE


def bird_angle(vy: float) -> float:
    return max(-80.0, min(28.0, -vy * 4.0))


class WorldRenderer:
    def __init__(self, assets: Assets):
        self.a = assets
        self.view = pygame.Surface((C.WORLD_W, C.WORLD_H)).convert()
        self.overlay = pygame.Surface((C.WORLD_W, C.WORLD_H), pygame.SRCALPHA)

    def draw(
        self,
        core: FlappyCore,
        theme: str = "day",
        bird_color: str = "blue",
        pipe_color: str = "green",
        scroll_frame: int | None = None,
        bird_override: tuple[float, float] | None = None,   # (y, angle) for death fall
        wing_frame: int | None = None,
        sensors: bool = False,
        trajectories: bool = False,
        hitbox: bool = False,
        decision: int | None = None,
        bird_alpha: int = 255,
        extra_birds: list[tuple[float, float, str, int]] | None = None,
    ) -> pygame.Surface:
        v = self.view
        f = core.frame if scroll_frame is None else scroll_frame
        speed = core.cfg.pipe_speed

        # Background: slow parallax
        bg = self.a.background(theme)
        bw = bg.get_width()
        bx = -int(f * speed * 0.2) % bw
        v.blit(bg, (bx - bw, 0))
        v.blit(bg, (bx, 0))
        if bx + bw < C.WORLD_W:
            v.blit(bg, (bx + bw, 0))

        # Pipes
        up = self.a.pipe(pipe_color, flipped=True)
        down = self.a.pipe(pipe_color)
        ph = down.get_height()
        for p in core.pipes:
            left = int(p.left)
            top = int(p.top)
            bot = int(p.bottom)
            v.blit(up, (left, top - ph))
            v.blit(down, (left, bot))

        # Floor: scrolls at pipe speed
        fl = self.a.floor()
        fw = fl.get_width()
        fx = -int(f * speed) % fw
        v.blit(fl, (fx - fw, C.FLOOR_Y))
        v.blit(fl, (fx, C.FLOOR_Y))

        # AI overlays
        if sensors or trajectories or hitbox:
            ov = self.overlay
            ov.fill((0, 0, 0, 0))
            if trajectories:
                self._draw_trajectories(ov, core, decision)
            if sensors:
                self._draw_sensors(ov, core)
            if hitbox:
                l, t, r, b = core.bird_rect()
                pygame.draw.rect(ov, (255, 60, 60, 200), (l, t, r - l, b - t), 2)
                for p in core.pipes:
                    pygame.draw.rect(ov, (255, 60, 60, 140), (p.left, 0, C.PIPE_W, p.top), 2)
                    pygame.draw.rect(ov, (255, 60, 60, 140),
                                     (p.left, p.bottom, C.PIPE_W, C.FLOOR_Y - p.bottom), 2)
            v.blit(ov, (0, 0))

        # Ghost birds (e.g. other players)
        for y, ang, color, alpha in extra_birds or []:
            self._blit_bird(v, y, ang, color, (f // 6) % 3, alpha)

        # Bird
        if bird_override:
            by, ang = bird_override
        else:
            by, ang = core.bird_y, bird_angle(core.bird_vy)
        wf = wing_frame if wing_frame is not None else ((f // 6) % 3 if core.alive else 1)
        self._blit_bird(v, by, ang, bird_color, wf, bird_alpha)
        return v

    def _blit_bird(self, v, y, angle, color, frame, alpha=255):
        img = self.a.bird_frames(color)[frame]
        rot = pygame.transform.rotozoom(img, angle, 1.0)
        if alpha < 255:
            rot.set_alpha(alpha)
        v.blit(rot, rot.get_rect(center=(C.BIRD_X, int(y))))

    def _draw_sensors(self, ov, core: FlappyCore):
        bx, by = C.BIRD_X, core.bird_y
        pipes = core.upcoming_pipes(2)
        for i, p in enumerate(pipes):
            col = (*ACCENT, 230) if i == 0 else (*ACCENT_2, 150)
            # highlight the opening
            pygame.draw.rect(ov, (*col[:3], 40 if i else 60),
                             (p.left, p.top, C.PIPE_W, p.gap), border_radius=6)
            pygame.draw.rect(ov, col, (p.left, p.top, C.PIPE_W, p.gap), 2, border_radius=6)
            tgt = (int(p.x), int(p.gap_y))
            pygame.draw.line(ov, col, (bx, int(by)), tgt, 2 if i == 0 else 1)
            pygame.draw.circle(ov, col, tgt, 6 if i == 0 else 4)
        # distance to floor / ceiling ticks
        pygame.draw.line(ov, (255, 255, 255, 70), (bx, int(by)), (bx, C.FLOOR_Y), 1)

    def _draw_trajectories(self, ov, core: FlappyCore, decision: int | None):
        cfg = core.cfg
        for flap, base in ((False, (255, 255, 255)), (True, ACCENT)):
            y, vy = core.bird_y, core.bird_vy
            if flap:
                vy = cfg.flap_velocity
            chosen = decision is not None and decision == int(flap)
            pts = []
            for k in range(40):
                vy = min(vy + cfg.gravity, cfg.max_fall_speed)
                y = max(C.HITBOX_H / 2, y + vy)
                pts.append((C.BIRD_X + (k + 1) * cfg.pipe_speed, y))
            alpha = 230 if chosen else 80
            for k, (x, yy) in enumerate(pts[::3]):
                r = 4 if chosen else 3
                pygame.draw.circle(ov, (*base, max(30, alpha - k * 12)), (int(x), int(yy)), r)


def draw_medal(surf: pygame.Surface, center, medal: str | None, radius: int = 34):
    """Simple vector medal (the original sprite sheet's medals aren't in the repo)."""
    from .assets import MEDAL_COLORS, PANEL_LIGHT
    cx, cy = center
    if not medal:
        pygame.draw.circle(surf, PANEL_LIGHT, center, radius)
        pygame.draw.circle(surf, (70, 78, 100), center, radius, 3)
        return
    col = MEDAL_COLORS[medal]
    dark = tuple(int(c * 0.65) for c in col)
    pygame.draw.circle(surf, dark, (cx, cy + 3), radius)
    pygame.draw.circle(surf, col, center, radius)
    pygame.draw.circle(surf, dark, center, radius - 8, 3)
    # star
    pts = []
    for k in range(10):
        r = (radius - 14) if k % 2 == 0 else (radius - 14) * 0.45
        a = -math.pi / 2 + k * math.pi / 5
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    pygame.draw.polygon(surf, WHITE, pts)
