"""Juice: particles, screen shake, flashes and floating text."""
from __future__ import annotations

import math
import random

import pygame


class Particles:
    def __init__(self):
        self.items: list[list] = []   # [x, y, vx, vy, life, max_life, size, color, gravity]

    def burst(self, x, y, color, n=14, speed=4.0, size=(3, 6), life=(25, 45), gravity=0.25,
              spread=math.tau, angle=0.0):
        for _ in range(n):
            a = angle + random.uniform(-spread / 2, spread / 2)
            s = random.uniform(0.3, 1.0) * speed
            lf = random.randint(*life)
            self.items.append([x, y, math.cos(a) * s, math.sin(a) * s, lf, lf,
                               random.uniform(*size), color, gravity])

    def update(self):
        alive = []
        for p in self.items:
            p[0] += p[2]
            p[1] += p[3]
            p[3] += p[8]
            p[2] *= 0.98
            p[4] -= 1
            if p[4] > 0:
                alive.append(p)
        self.items = alive

    def draw(self, surf: pygame.Surface, ox: float = 0, oy: float = 0):
        for x, y, _, _, life, max_life, size, color, _ in self.items:
            k = life / max_life
            r = max(1, int(size * (0.4 + 0.6 * k)))
            pygame.draw.circle(surf, color, (int(x + ox), int(y + oy)), r)


class Shake:
    def __init__(self):
        self.mag = 0.0

    def kick(self, mag: float):
        self.mag = max(self.mag, mag)

    def update(self):
        self.mag *= 0.86
        if self.mag < 0.3:
            self.mag = 0.0

    def offset(self) -> tuple[int, int]:
        if not self.mag:
            return 0, 0
        return (int(random.uniform(-self.mag, self.mag)), int(random.uniform(-self.mag, self.mag)))


class Flash:
    def __init__(self):
        self.alpha = 0.0

    def trigger(self, alpha: float = 220):
        self.alpha = alpha

    def update(self):
        self.alpha = max(0.0, self.alpha - 18)

    def draw(self, surf: pygame.Surface, rect: pygame.Rect | None = None):
        if self.alpha <= 0:
            return
        rect = rect or surf.get_rect()
        s = pygame.Surface(rect.size)
        s.fill((255, 255, 255))
        s.set_alpha(int(self.alpha))
        surf.blit(s, rect.topleft)


class FloatingText:
    def __init__(self):
        self.items: list[list] = []   # [text, x, y, life, color]

    def add(self, msg: str, x: float, y: float, color=(255, 255, 255)):
        self.items.append([msg, x, y, 40, color])

    def update(self):
        for it in self.items:
            it[2] -= 1.2
            it[3] -= 1
        self.items = [it for it in self.items if it[3] > 0]

    def draw(self, surf, font, ox=0, oy=0):
        from .assets import text
        for msg, x, y, life, color in self.items:
            text(surf, msg, font, (x + ox, y + oy), color, anchor="center", outline=2,
                 alpha=int(255 * min(1.0, life / 20)))


def ease_out_back(t: float) -> float:
    c1, c3 = 1.70158, 2.70158
    t = max(0.0, min(1.0, t))
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2
