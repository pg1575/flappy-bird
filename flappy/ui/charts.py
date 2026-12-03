"""Lightweight line charts drawn straight into pygame (no matplotlib window)."""
from __future__ import annotations

from typing import Sequence

import pygame

from .assets import GRID, MUTED, WHITE, Assets, text
from .widgets import panel


def _downsample(vals: Sequence[float], n: int) -> list[float]:
    if len(vals) <= n:
        return list(vals)
    step = len(vals) / n
    return [vals[int(i * step)] for i in range(n)] + [vals[-1]]


class LineChart:
    def __init__(self, rect, title: str, log_y: bool = False, y_min: float | None = 0.0):
        self.rect = pygame.Rect(rect)
        self.title = title
        self.log_y = log_y
        self.y_min = y_min

    def draw(self, surf: pygame.Surface, assets: Assets,
             series: list[tuple[str, Sequence[float], tuple[int, int, int]]],
             x_label: str = "") -> None:
        panel(surf, self.rect, alpha=235, radius=12)
        f = assets.font(15, pixel=False)
        text(surf, self.title, assets.font(17, pixel=False), (self.rect.x + 14, self.rect.y + 10), WHITE)
        # legend
        lx = self.rect.right - 14
        for name, vals, col in reversed(series):
            latest = f"{vals[-1]:.3g}" if len(vals) else "-"
            r = text(surf, f"{name} {latest}", f, (lx, self.rect.y + 12), col, anchor="topright")
            lx = r.x - 16
        plot = pygame.Rect(self.rect.x + 46, self.rect.y + 38, self.rect.w - 62, self.rect.h - 60)
        all_vals = [v for _, vals, _ in series for v in vals]
        if not all_vals:
            text(surf, "waiting for data…", f, plot.center, MUTED, anchor="center")
            return
        if max(len(v) for _, v, _ in series) == 1:      # a single point: draw it as a dot
            for _name, vals, col in series:
                if vals:
                    pygame.draw.circle(surf, col, plot.center, 6)
                    text(surf, f"{vals[0]:.3g}", assets.font(16, pixel=False, bold=True),
                         (plot.centerx, plot.centery - 14), col, anchor="midbottom")
            return
        lo = min(all_vals) if self.y_min is None else min(self.y_min, min(all_vals))
        hi = max(all_vals)
        if hi - lo < 1e-9:
            hi = lo + 1
        # grid
        for k in range(5):
            y = plot.bottom - plot.h * k / 4
            pygame.draw.line(surf, GRID, (plot.x, y), (plot.right, y), 1)
            val = lo + (hi - lo) * k / 4
            label = f"{val:.0f}" if hi - lo >= 10 else f"{val:.2g}"
            text(surf, label, f, (plot.x - 6, y), MUTED, anchor="midright")
        n_max = max(len(v) for _, v, _ in series)
        for _name, vals, col in series:
            if len(vals) < 2:
                continue
            pts_v = _downsample(vals, plot.w)
            n = len(pts_v)
            span = (len(vals) - 1) / max(1, n_max - 1)
            pts = []
            for i, v in enumerate(pts_v):
                x = plot.x + plot.w * span * i / max(1, n - 1)
                y = plot.bottom - plot.h * (v - lo) / (hi - lo)
                pts.append((x, y))
            pygame.draw.aalines(surf, col, False, pts)
            if len(pts) > 1:
                pygame.draw.lines(surf, col, False, pts, 2)
        if x_label:
            text(surf, x_label, f, (plot.right, plot.bottom + 4), MUTED, anchor="topright")
