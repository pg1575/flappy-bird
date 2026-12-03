from __future__ import annotations

import random
from datetime import datetime
from functools import lru_cache
from typing import TYPE_CHECKING

import pygame

from ... import config as C
from ..assets import BIRD_COLORS, MUTED, PANEL, WHITE, text
from ..widgets import Widget, panel

if TYPE_CHECKING:
    from ..app import App

FLAP_KEYS = (pygame.K_SPACE, pygame.K_UP, pygame.K_w)


def is_flap(ev: pygame.event.Event) -> bool:
    return ((ev.type == pygame.KEYDOWN and ev.key in FLAP_KEYS)
            or (ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1)
            or ev.type == pygame.FINGERDOWN)


@lru_cache(maxsize=8)
def _dim_surface(size: tuple[int, int], alpha: int) -> pygame.Surface:
    s = pygame.Surface(size, pygame.SRCALPHA)
    s.fill((*PANEL, alpha))
    return s


def stat_card(surf, assets, rect, label: str, value: str, color=WHITE, sub: str | None = None,
              size: int = 26):
    rect = pygame.Rect(rect)
    panel(surf, rect, alpha=235, radius=12)
    text(surf, label.upper(), assets.font(13, pixel=False), (rect.x + 12, rect.y + 9), MUTED)
    wordy = any(ch.isalpha() for ch in value)
    f = assets.font(size) if wordy else assets.num_font(size)
    text(surf, value, f, (rect.x + 12, rect.bottom - (10 if wordy else 7)), color, anchor="bottomleft")
    if sub:
        text(surf, sub, assets.font(13, pixel=False), (rect.right - 10, rect.bottom - 12), MUTED,
             anchor="bottomright")


class Scene:
    def __init__(self, app: "App"):
        self.app = app
        self.assets = app.assets
        self.widgets: list[Widget] = []
        self.t = 0
        self.mouse = (-1, -1)
        self._toast: tuple[str, tuple, int] | None = None

    # theme helpers ------------------------------------------------------
    def pick_theme(self) -> str:
        th = self.app.settings["theme"]
        if th == "Auto":
            h = datetime.now().hour
            return "night" if (h >= 19 or h < 6) else "day"
        return th.lower()

    def pick_bird(self) -> str:
        b = self.app.settings["bird"]
        return random.choice(BIRD_COLORS) if b == "Random" else b.lower()

    def pick_pipe(self) -> str:
        return self.app.settings["pipes"].lower()

    # shared drawing -----------------------------------------------------
    def draw_backdrop(self, surf: pygame.Surface, theme: str, scroll: float = 0.0, dim: int = 0) -> None:
        """Tile the game background + ground across the whole canvas."""
        bg = self.assets.background(theme)
        bw = bg.get_width()
        x = -int(scroll * 0.2) % bw - bw
        while x < surf.get_width():
            surf.blit(bg, (x, 0))
            x += bw
        fl = self.assets.floor()
        fw = fl.get_width()
        x = -int(scroll) % fw - fw
        while x < surf.get_width():
            surf.blit(fl, (x, C.FLOOR_Y))
            x += fw
        if dim:
            surf.blit(_dim_surface(surf.get_size(), dim), (0, 0))

    def toast(self, msg: str, color=WHITE, frames: int = 150) -> None:
        self._toast = (msg, color, frames)

    def draw_toast(self, surf: pygame.Surface, center_x: int | None = None, bottom: int | None = None) -> None:
        if not self._toast:
            return
        msg, color, frames = self._toast
        f = self.assets.font(18, pixel=False)
        w = f.size(msg)[0] + 40
        r = pygame.Rect(0, 0, w, 44)
        r.midbottom = (center_x or surf.get_width() // 2, bottom or surf.get_height() - 24)
        r.clamp_ip(surf.get_rect().inflate(-16, -16))
        panel(surf, r, alpha=245, radius=22, border=color)
        text(surf, msg, f, r.center, color, anchor="center")
        frames -= 1
        self._toast = (msg, color, frames) if frames > 0 else None

    # loop -----------------------------------------------------------------
    def handle(self, ev: pygame.event.Event) -> bool:
        for w in reversed(self.widgets):
            if w.enabled and w.handle(ev):
                return True
        return False

    def update(self) -> None:
        self.t += 1
        mouse = self.app.mouse_pos()
        self.mouse = mouse
        for w in self.widgets:
            w.update(mouse)

    def draw(self, surf: pygame.Surface) -> None:
        self.draw_widgets(surf)

    def draw_widgets(self, surf: pygame.Surface) -> None:
        for w in self.widgets:
            w.draw(surf, self.assets)

    def on_exit(self) -> None:
        pass
