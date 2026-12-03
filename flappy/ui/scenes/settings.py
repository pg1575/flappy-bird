from __future__ import annotations

import math

import pygame

from ...config import DIFFICULTIES, DIFFICULTY_NAMES
from ..assets import ACCENT, BAD, INK, MUTED, WHITE, text
from ..widgets import Button, Selector, Slider, Toggle, panel
from .base import Scene

THEMES = ["Auto", "Day", "Night"]
BIRDS = ["Random", "Blue", "Red", "Yellow"]
PIPES = ["Green", "Red"]
LEVELS = ["Rookie", "Pro", "Perfect"]

DIFF_INFO = {
    "Easy": "Wide gaps, slower pipes.",
    "Normal": "The classic feel.",
    "Hard": "Tighter gaps, faster pipes.",
    "Insane": "Moving pipes, and gaps that shrink as you score.",
}


class SettingsScene(Scene):
    def __init__(self, app):
        super().__init__(app)
        s = app.settings
        self.box = pygame.Rect(158, 60, 860, 780)
        x, w = self.box.x + 40, 500
        y0, gap = self.box.y + 110, 62

        def sel(i, label, opts, key):
            cur = s.get(key)
            idx = opts.index(cur) if cur in opts else 0
            return Selector((x, y0 + i * gap, w, 46), label, opts, idx, lambda j: self._set(key, opts[j]))

        self.widgets = [
            sel(0, "Difficulty", DIFFICULTY_NAMES, "difficulty"),
            sel(1, "Theme", THEMES, "theme"),
            sel(2, "Bird", BIRDS, "bird"),
            sel(3, "Pipes", PIPES, "pipes"),
            sel(4, "AI level (vs mode)", LEVELS, "ai_level"),
            Slider((x, y0 + 5 * gap, w, 46), "Volume", s["volume"], self._volume),
            Toggle((x, y0 + 6 * gap, w, 46), "Sound", not s["muted"], self._sound),
            Toggle((x, y0 + 7 * gap, w, 46), "Show FPS", s["show_fps"], lambda v: self._set("show_fps", v)),
            Toggle((x, y0 + 8 * gap, w, 46), "Fullscreen  (F11)", app.fullscreen, self._fullscreen),
        ]
        self.btn_reset = Button((self.box.x + 40, self.box.bottom - 86, 300, 58), "RESET SCORES",
                                self._reset_scores, font_size=20)
        self.btn_back = Button((self.box.right - 340, self.box.bottom - 86, 300, 58), "BACK",
                               lambda: app.goto("menu"), primary=True, hotkey=pygame.K_ESCAPE)
        self.widgets += [self.btn_reset, self.btn_back]
        self.confirm_t = 0

    def _set(self, key, value):
        self.app.settings[key] = value
        self.app.save_settings()

    def _volume(self, v):
        self.app.assets.volume = v
        self._set("volume", round(v, 2))

    def _sound(self, on):
        self.app.assets.muted = not on
        self._set("muted", not on)
        if on:
            self.assets.play("point")

    def _fullscreen(self, on):
        self.app.set_fullscreen(on)

    def _reset_scores(self):
        if self.confirm_t > 0:
            self.app.settings["highscores"] = {}
            self.app.settings["versus"] = {"you": 0, "ai": 0}
            self.app.settings["games_played"] = 0
            self.app.save_settings()
            self.confirm_t = 0
            self.btn_reset.label = "RESET SCORES"
            self.toast("Scores and records reset", BAD)
        else:
            self.confirm_t = 180
            self.btn_reset.label = "CLICK TO CONFIRM"

    def update(self):
        super().update()
        if self.confirm_t > 0:
            self.confirm_t -= 1
            if self.confirm_t == 0:
                self.btn_reset.label = "RESET SCORES"

    def draw(self, surf):
        th = self.app.settings["theme"]
        theme = self.pick_theme() if th == "Auto" else th.lower()
        self.draw_backdrop(surf, theme, scroll=self.t * 2, dim=150)
        a = self.assets
        panel(surf, self.box, alpha=240, radius=18)
        text(surf, "SETTINGS", a.font(44), (self.box.x + 40, self.box.y + 30), WHITE)
        text(surf, "Saved automatically", a.font(15, pixel=False), (self.box.x + 44, self.box.y + 80), MUTED)
        self._draw_preview(surf, theme)
        self.draw_widgets(surf)
        self.draw_toast(surf)

    def _draw_preview(self, surf, theme):
        a = self.assets
        s = self.app.settings
        pr = pygame.Rect(self.box.right - 290, self.box.y + 110, 250, 390)
        bg = pygame.transform.smoothscale(a.background(theme), (pr.w, int(pr.w * 512 / 288)))
        clip = surf.get_clip()
        surf.set_clip(pr)
        surf.blit(bg, pr.topleft)
        pipe_name = s["pipes"].lower()
        pipe = pygame.transform.smoothscale(a.pipe(pipe_name), (52, 320))
        pipe_up = pygame.transform.flip(pipe, False, True)
        gap_y = pr.y + 190
        surf.blit(pipe_up, (pr.x + 160, gap_y - 70 - 320))
        surf.blit(pipe, (pr.x + 160, gap_y + 70))
        fl = pygame.transform.smoothscale(a.floor(), (336, 112))
        surf.blit(fl, (pr.x - (self.t * 2) % 48, pr.bottom - 60))
        bird = s["bird"].lower()
        if bird == "random":
            bird = ["blue", "red", "yellow"][(self.t // 60) % 3]
        img = a.bird_frames(bird)[(self.t // 6) % 3]
        surf.blit(img, img.get_rect(center=(pr.x + 70, gap_y + int(8 * math.sin(self.t * 0.07)))))
        surf.set_clip(clip)
        pygame.draw.rect(surf, INK, pr, 4, border_radius=4)
        text(surf, "PREVIEW", a.font(13, pixel=False), (pr.x, pr.bottom + 10), MUTED)
        d = s["difficulty"]
        cfg = DIFFICULTIES[d]
        y = pr.bottom + 40
        text(surf, d.upper(), a.font(22), (pr.x, y), ACCENT)
        f = a.font(15, pixel=False)
        text(surf, DIFF_INFO[d], f, (pr.x, y + 32), WHITE)
        text(surf, f"gap {cfg.gap_size:.0f}px · speed {cfg.pipe_speed:g}px/frame", f, (pr.x, y + 56), MUTED)
