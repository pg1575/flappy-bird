"""Off-screen rendering (for ``env.render()``, GIF making and tests)."""
from __future__ import annotations

import os

import numpy as np
import pygame


class HeadlessRenderer:
    def __init__(self, theme: str = "day", bird: str = "yellow", pipe: str = "green"):
        if not pygame.display.get_init() or pygame.display.get_surface() is None:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            pygame.display.init()
            pygame.display.set_mode((1, 1))
        from .assets import Assets
        from .renderer import WorldRenderer
        self.assets = Assets()
        self.renderer = WorldRenderer(self.assets)
        self.theme, self.bird, self.pipe = theme, bird, pipe

    def surface(self, core, **overlays) -> pygame.Surface:
        return self.renderer.draw(core, self.theme, self.bird, self.pipe, **overlays)

    def rgb_array(self, core, **overlays) -> np.ndarray:
        surf = self.surface(core, **overlays)
        return np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2)).copy()
