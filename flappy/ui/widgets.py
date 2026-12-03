"""Tiny immediate-ish UI toolkit: buttons, sliders, selectors, toggles, panels."""
from __future__ import annotations

from typing import Callable, Sequence

import pygame

from .assets import (ACCENT, GRID, INK, MUTED, PANEL, PANEL_LIGHT, WHITE, Assets, text)


def panel(surf: pygame.Surface, rect, alpha: int = 225, radius: int = 14,
          color=PANEL, border=GRID) -> None:
    rect = pygame.Rect(rect)
    s = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(s, (*color, alpha), s.get_rect(), border_radius=radius)
    if border:
        pygame.draw.rect(s, (*border, 255), s.get_rect(), 2, border_radius=radius)
    surf.blit(s, rect.topleft)


def section_title(surf, assets: Assets, msg: str, pos) -> None:
    text(surf, msg.upper(), assets.font(15, pixel=False), pos, MUTED)


class Widget:
    def __init__(self, rect):
        self.rect = pygame.Rect(rect)
        self.hover = 0.0       # animated 0..1
        self.enabled = True
        self.mouse = (-1, -1)

    def handle(self, ev: pygame.event.Event) -> bool:
        return False

    def update(self, mouse) -> None:
        self.mouse = mouse
        target = 1.0 if (self.enabled and self.rect.collidepoint(mouse)) else 0.0
        self.hover += (target - self.hover) * 0.25

    def draw(self, surf, assets: Assets) -> None:
        ...


class Button(Widget):
    def __init__(self, rect, label: str, on_click: Callable[[], None], *, primary=False,
                 icon: str | None = None, font_size: int = 26, hotkey: int | None = None,
                 sub: str | None = None):
        super().__init__(rect)
        self.label, self.on_click, self.primary = label, on_click, primary
        self.icon, self.font_size, self.hotkey, self.sub = icon, font_size, hotkey, sub
        self.active = False    # for toggle-group style buttons

    def handle(self, ev) -> bool:
        if not self.enabled:
            return False
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos):
            self.on_click()
            return True
        if self.hotkey and ev.type == pygame.KEYDOWN and ev.key == self.hotkey:
            self.on_click()
            return True
        return False

    def draw(self, surf, assets: Assets) -> None:
        lift = int(self.hover * 3)
        r = self.rect.move(0, -lift)
        if self.primary or self.active:
            base, edge, fg = ACCENT, (196, 132, 18), INK
        else:
            base, edge, fg = (250, 246, 232), (190, 176, 140), INK
        if not self.enabled:
            base, edge, fg = (120, 124, 136), (90, 94, 106), (60, 64, 76)
        # shadow + bevel, a nod to the original's chunky buttons
        pygame.draw.rect(surf, (0, 0, 0, 90), self.rect.move(0, 5), border_radius=12)
        pygame.draw.rect(surf, edge, r.move(0, 4), border_radius=12)
        pygame.draw.rect(surf, base, r, border_radius=12)
        pygame.draw.rect(surf, INK, r, 3, border_radius=12)
        if self.hover > 0.05:
            hl = pygame.Surface(r.size, pygame.SRCALPHA)
            pygame.draw.rect(hl, (255, 255, 255, int(70 * self.hover)), hl.get_rect(), border_radius=12)
            surf.blit(hl, r.topleft)
        f = assets.font(self.font_size)
        if self.sub:
            text(surf, self.label, f, (r.centerx, r.centery - 9), fg, anchor="center")
            text(surf, self.sub, assets.font(14, pixel=False), (r.centerx, r.centery + 17), (90, 92, 104),
                 anchor="center")
        else:
            text(surf, self.label, f, r.center, fg, anchor="center")


class Selector(Widget):
    """◀ value ▶ cycling selector."""

    def __init__(self, rect, label: str, options: Sequence[str], index: int,
                 on_change: Callable[[int], None]):
        super().__init__(rect)
        self.label, self.options, self.index, self.on_change = label, list(options), index, on_change
        self.left = pygame.Rect(self.rect.right - 230, self.rect.y, 40, self.rect.h)
        self.right = pygame.Rect(self.rect.right - 40, self.rect.y, 40, self.rect.h)

    def handle(self, ev) -> bool:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.left.collidepoint(ev.pos):
                self._move(-1)
                return True
            if self.right.collidepoint(ev.pos) or (self.rect.collidepoint(ev.pos)):
                self._move(1)
                return True
        return False

    def _move(self, d):
        self.index = (self.index + d) % len(self.options)
        self.on_change(self.index)

    def draw(self, surf, assets):
        f = assets.font(22, pixel=False)
        text(surf, self.label, f, (self.rect.x, self.rect.centery), WHITE, anchor="midleft")
        box = pygame.Rect(self.left.x, self.rect.y, self.right.right - self.left.x, self.rect.h)
        pygame.draw.rect(surf, PANEL_LIGHT, box, border_radius=10)
        pygame.draw.rect(surf, ACCENT if self.hover > 0.5 else GRID, box, 2, border_radius=10)
        af = assets.font(22)
        text(surf, "<", af, self.left.center, ACCENT, anchor="center")
        text(surf, ">", af, self.right.center, ACCENT, anchor="center")
        text(surf, self.options[self.index], assets.font(20), box.center, WHITE, anchor="center")


class Toggle(Widget):
    def __init__(self, rect, label: str, value: bool, on_change: Callable[[bool], None],
                 hotkey: int | None = None):
        super().__init__(rect)
        self.label, self.value, self.on_change, self.hotkey = label, value, on_change, hotkey
        self.anim = 1.0 if value else 0.0

    def handle(self, ev) -> bool:
        hit = (ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos))
        key = self.hotkey and ev.type == pygame.KEYDOWN and ev.key == self.hotkey
        if hit or key:
            self.value = not self.value
            self.on_change(self.value)
            return True
        return False

    def draw(self, surf, assets):
        self.anim += ((1.0 if self.value else 0.0) - self.anim) * 0.3
        f = assets.font(18, pixel=False)
        label = self.label
        if self.hotkey:
            label += f"  [{pygame.key.name(self.hotkey).upper()}]"
        text(surf, label, f, (self.rect.x, self.rect.centery), WHITE, anchor="midleft")
        sw = pygame.Rect(self.rect.right - 52, self.rect.centery - 13, 52, 26)
        on = tuple(int(GRID[i] + (ACCENT[i] - GRID[i]) * self.anim) for i in range(3))
        pygame.draw.rect(surf, on, sw, border_radius=13)
        knob_x = sw.x + 13 + int(26 * self.anim)
        pygame.draw.circle(surf, WHITE, (knob_x, sw.centery), 10)


class Slider(Widget):
    def __init__(self, rect, label: str, value: float, on_change: Callable[[float], None],
                 fmt: Callable[[float], str] = lambda v: f"{int(v * 100)}%"):
        super().__init__(rect)
        self.label, self.value, self.on_change, self.fmt = label, value, on_change, fmt
        self.drag = False
        self.track = pygame.Rect(self.rect.right - 230, self.rect.centery - 4, 170, 8)

    def handle(self, ev) -> bool:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.track.inflate(16, 24).collidepoint(ev.pos):
            self.drag = True
            self._set(ev.pos[0])
            return True
        if ev.type == pygame.MOUSEBUTTONUP:
            self.drag = False
        if ev.type == pygame.MOUSEMOTION and self.drag:
            self._set(ev.pos[0])
            return True
        return False

    def _set(self, x):
        self.value = max(0.0, min(1.0, (x - self.track.x) / self.track.w))
        self.on_change(self.value)

    def draw(self, surf, assets):
        f = assets.font(22, pixel=False)
        text(surf, self.label, f, (self.rect.x, self.rect.centery), WHITE, anchor="midleft")
        pygame.draw.rect(surf, GRID, self.track, border_radius=4)
        fill = self.track.copy()
        fill.w = int(self.track.w * self.value)
        pygame.draw.rect(surf, ACCENT, fill, border_radius=4)
        pygame.draw.circle(surf, WHITE, (fill.right, self.track.centery), 11)
        text(surf, self.fmt(self.value), assets.font(18, pixel=False),
             (self.rect.right, self.rect.centery), MUTED, anchor="midright")


class SegmentGroup(Widget):
    """A row of mutually exclusive small buttons (e.g. speed 1x/2x/5x)."""

    def __init__(self, rect, options: Sequence[str], index: int, on_change: Callable[[int], None],
                 hotkeys: Sequence[int] | None = None):
        super().__init__(rect)
        self.options, self.index, self.on_change = list(options), index, on_change
        self.hotkeys = list(hotkeys or [])
        n = len(options)
        w = self.rect.w / n
        self.cells = [pygame.Rect(int(self.rect.x + i * w), self.rect.y, int(w) - 4, self.rect.h)
                      for i in range(n)]

    def set(self, i):
        self.index = i
        self.on_change(i)

    def handle(self, ev) -> bool:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for i, c in enumerate(self.cells):
                if c.collidepoint(ev.pos):
                    self.set(i)
                    return True
        if ev.type == pygame.KEYDOWN and ev.key in self.hotkeys:
            self.set(self.hotkeys.index(ev.key))
            return True
        return False

    def draw(self, surf, assets):
        f = assets.font(17, pixel=False)
        mouse = self.mouse
        for i, (c, label) in enumerate(zip(self.cells, self.options)):
            sel = i == self.index
            col = ACCENT if sel else (PANEL_LIGHT if not c.collidepoint(mouse) else GRID)
            pygame.draw.rect(surf, col, c, border_radius=8)
            text(surf, label, f, c.center, INK if sel else WHITE, anchor="center")
