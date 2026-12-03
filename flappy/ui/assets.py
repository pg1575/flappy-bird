"""Asset loading: sprites, fonts and sounds (with graceful fallbacks)."""
from __future__ import annotations

from pathlib import Path

import pygame

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
SOUNDS = ROOT / "sound"
FONT_PATH = ROOT / "04B_19.TTF"     # exact case matters on Linux/macOS

BIRD_COLORS = ["blue", "red", "yellow"]
PIPE_COLORS = ["green", "red"]
THEMES = ["day", "night"]

# UI palette
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
INK = (31, 35, 48)
PANEL = (24, 28, 40)
PANEL_LIGHT = (38, 44, 62)
ACCENT = (255, 196, 46)      # flappy yellow
ACCENT_2 = (92, 208, 255)    # sky blue
GOOD = (102, 222, 128)
BAD = (255, 96, 96)
MUTED = (150, 158, 180)
GRID = (60, 66, 88)
MEDAL_COLORS = {
    "bronze": (205, 127, 50),
    "silver": (200, 205, 215),
    "gold": (255, 205, 60),
    "platinum": (170, 235, 255),
}


class _SilentSound:
    def play(self, *a, **k):
        return None

    def set_volume(self, *a, **k):
        return None


class Assets:
    """Loaded once after the display exists (``convert`` needs a display)."""

    def __init__(self):
        self.volume = 0.6
        self.muted = False
        self._sounds: dict[str, object] = {}
        self._cache: dict = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 1, 512)
            self.audio_ok = True
        except pygame.error:
            self.audio_ok = False

    # ── images ─────────────────────────────────────────────────────────
    def _cached(self, key, make):
        val = self._cache.get(key)
        if val is None:
            val = self._cache[key] = make()
        return val

    def image(self, name: str, scale: int = 2, alpha: bool = True) -> pygame.Surface:
        def make():
            surf = pygame.image.load(str(ASSETS / name))
            surf = surf.convert_alpha() if alpha else surf.convert()
            if scale != 1:
                surf = pygame.transform.scale(surf, (surf.get_width() * scale, surf.get_height() * scale))
            return surf
        return self._cached(("img", name, scale, alpha), make)

    def background(self, theme: str) -> pygame.Surface:
        return self.image(f"background-{theme}.png", alpha=False)

    def floor(self) -> pygame.Surface:
        return self.image("base.png", alpha=False)

    def pipe(self, color: str, flipped: bool = False) -> pygame.Surface:
        surf = self.image(f"pipe-{color}.png")
        if not flipped:
            return surf
        return self._cached(("pipe_flip", color), lambda: pygame.transform.flip(surf, False, True))

    def bird_frames(self, color: str) -> tuple[pygame.Surface, ...]:
        return self._cached(("bird", color), lambda: tuple(
            self.image(f"{color}bird-{f}flap.png") for f in ("down", "mid", "up")))

    # ── text ───────────────────────────────────────────────────────────
    def font(self, size: int, pixel: bool = True, bold: bool = False) -> pygame.font.Font:
        def make():
            if pixel and FONT_PATH.exists():
                return pygame.font.Font(str(FONT_PATH), size)
            return pygame.font.SysFont("dejavusans,arial,helvetica", size, bold=bold)
        return self._cached(("font", size, pixel, bold and not pixel), make)

    def num_font(self, size: int) -> pygame.font.Font:
        """Bold sans for numbers in panels (the pixel font's digits are hard to read small)."""
        return self.font(size, pixel=False, bold=True)

    # ── audio ──────────────────────────────────────────────────────────
    def play(self, name: str) -> None:
        if self.muted or not self.audio_ok:
            return
        snd = self._sounds.get(name)
        if snd is None:
            try:
                snd = pygame.mixer.Sound(str(SOUNDS / f"sfx_{name}.wav"))
            except (pygame.error, FileNotFoundError):
                snd = _SilentSound()
            self._sounds[name] = snd
        snd.set_volume(self.volume)
        snd.play()


def text(surface: pygame.Surface, msg: str, font: pygame.font.Font, pos, color=WHITE,
         anchor: str = "topleft", outline: int = 0, outline_color=INK, shadow: bool = False,
         alpha: int = 255) -> pygame.Rect:
    """Draw text with optional outline/shadow. Returns the drawn rect."""
    img = font.render(msg, True, color)
    rect = img.get_rect(**{anchor: pos})
    if outline:
        o = font.render(msg, True, outline_color)
        for dx in range(-outline, outline + 1):
            for dy in range(-outline, outline + 1):
                if dx or dy:
                    surface.blit(o, rect.move(dx, dy))
    elif shadow:
        s = font.render(msg, True, (0, 0, 0))
        s.set_alpha(110)
        surface.blit(s, rect.move(2, 3))
    if alpha < 255:
        img.set_alpha(alpha)
    surface.blit(img, rect)
    return rect


def wrap(msg: str, font: pygame.font.Font, width: int) -> list[str]:
    """Greedy word-wrap for panels."""
    lines: list[str] = []
    for para in msg.split("\n"):
        cur = ""
        for word in para.split():
            trial = f"{cur} {word}".strip()
            if font.size(trial)[0] <= width:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = word
        lines.append(cur)
    return lines
