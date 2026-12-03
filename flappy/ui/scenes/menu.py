from __future__ import annotations

import math

import pygame

from ...config import DIFFICULTIES, DIFFICULTY_NAMES, medal_for
from ...features import observe
from ..assets import ACCENT, BAD, INK, MUTED, WHITE, text
from ..gameview import GameView
from ..renderer import draw_medal
from ..widgets import Button, panel
from .base import Scene

THUMB = (216, 338)


class MenuScene(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.theme = self.pick_theme()
        self.bird = self.pick_bird()
        cx, w, h = 588, 340, 62
        y0, gap = 290, 76
        items = [
            ("PLAY", "Space to flap", lambda: app.goto("play"), pygame.K_RETURN, True),
            ("WATCH AI", "See the trained agent think", lambda: app.goto("watch"), pygame.K_a, False),
            ("TRAIN AI", "Watch it learn from scratch", lambda: app.goto("train"), pygame.K_t, False),
            ("HUMAN vs AI", "Race the agent, same pipes", lambda: app.goto("versus"), pygame.K_v, False),
            ("SETTINGS", "Difficulty, themes, sound", lambda: app.goto("settings"), pygame.K_s, False),
            ("QUIT", None, app.quit, pygame.K_ESCAPE, False),
        ]
        for i, (label, sub, fn, key, primary) in enumerate(items):
            self.widgets.append(Button((cx - w // 2, y0 + i * gap, w, h), label, fn, primary=primary,
                                       hotkey=key, sub=sub))
        # live AI preview
        self.agent = app.load_agent()
        self.demo: GameView | None = None
        self._restart_demo()

    def _restart_demo(self):
        if not self.agent:
            return
        self.demo = GameView(self.assets, self.app.renderer, DIFFICULTIES["Normal"],
                             theme=self.theme, bird=self.pick_bird(), pipe=self.pick_pipe(), sound=False)
        self.demo.idle = False
        self.demo_dead_t = 0

    def handle(self, ev) -> bool:
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
            self.app.goto("play")
            return True
        return super().handle(ev)

    def update(self):
        super().update()
        d = self.demo
        if d:
            if d.core.alive:
                c = d.core
                flap = False
                if c.frame % 2 == 0:
                    flap = self.agent.act(observe(c), explore=False) == 1
                d.step(flap, fx=True)
                if c.score >= 60:            # keep the preview varied
                    self._restart_demo()
            else:
                self.demo_dead_t += 1
                if self.demo_dead_t > 50:
                    self._restart_demo()
            if self.demo:
                self.demo.update_fx()

    def draw(self, surf):
        self.draw_backdrop(surf, self.theme, scroll=self.t * 2.5)
        a = self.assets
        # title
        bob = math.sin(self.t * 0.05) * 6
        text(surf, "FLAPPY BIRD", a.font(80), (588, 112 + bob), WHITE, anchor="center", outline=5)
        text(surf, "RL EDITION", a.font(30), (588, 178 + bob), ACCENT, anchor="center", outline=3)
        frames = a.bird_frames(self.bird)
        img = frames[(self.t // 6) % 3]
        img = pygame.transform.rotozoom(img, math.sin(self.t * 0.08) * 8, 1.25)
        surf.blit(img, img.get_rect(center=(588, 236 + math.sin(self.t * 0.1) * 8)))

        self._draw_bests(surf, pygame.Rect(40, 290, 300, 442))
        self._draw_live(surf, pygame.Rect(836, 290, 300, 442))
        self.draw_widgets(surf)
        text(surf, "SPACE / CLICK flap   ·   F11 fullscreen   ·   M mute   ·   F3 fps",
             a.font(17, pixel=False), (588, 852), WHITE, anchor="center", outline=2)

    def _draw_bests(self, surf, r):
        a = self.assets
        panel(surf, r, alpha=215)
        text(surf, "YOUR BEST", a.font(24), (r.x + 20, r.y + 18), ACCENT)
        y = r.y + 70
        cur = self.app.settings["difficulty"]
        for name in DIFFICULTY_NAMES:
            score = self.app.high_score(name)
            col = WHITE if name == cur else MUTED
            text(surf, name, a.font(20, pixel=False), (r.x + 24, y), col, anchor="midleft")
            text(surf, str(score), a.num_font(22), (r.right - 74, y), col, anchor="midright")
            draw_medal(surf, (r.right - 40, int(y)), medal_for(score), radius=16)
            y += 50
        vs = self.app.settings.get("versus", {"you": 0, "ai": 0})
        y += 16
        pygame.draw.line(surf, (60, 66, 88), (r.x + 20, y - 18), (r.right - 20, y - 18), 2)
        text(surf, "Human vs AI record", a.font(16, pixel=False), (r.x + 24, y), MUTED, anchor="midleft")
        text(surf, f"You {vs.get('you', 0)}  –  {vs.get('ai', 0)} AI", a.num_font(22), (r.x + 24, y + 34),
             WHITE, anchor="midleft")
        text(surf, f"Games played: {self.app.settings.get('games_played', 0)}", a.font(16, pixel=False),
             (r.x + 24, y + 72), MUTED, anchor="midleft")

    def _draw_live(self, surf, r):
        a = self.assets
        panel(surf, r, alpha=215)
        text(surf, "AI LIVE", a.font(24), (r.x + 20, r.y + 18), ACCENT)
        if self.demo:
            if (self.t // 30) % 2 == 0:
                pygame.draw.circle(surf, BAD, (r.right - 30, r.y + 31), 7)
            text(surf, "LIVE", a.font(14, pixel=False), (r.right - 44, r.y + 31), WHITE, anchor="midright")
            v = self.demo.render()
            self.demo.draw_score(v, y=90)
            thumb = pygame.transform.smoothscale(v, THUMB)
            tr = thumb.get_rect(midtop=(r.centerx, r.y + 56))
            surf.blit(thumb, tr)
            pygame.draw.rect(surf, INK, tr, 3, border_radius=4)
            meta = self.agent.meta
            ev = meta.get("eval_mean")
            info = f"avg {ev:.0f} pipes" if isinstance(ev, (int, float)) else "trained model"
            steps = meta.get("steps")
            if steps:
                info += f"  ·  {steps / 1000:.0f}k steps"
            text(surf, info, a.font(15, pixel=False), (r.centerx, r.bottom - 24), MUTED, anchor="center")
        else:
            msg = ["No trained model yet.", "", "Open TRAIN AI to watch", "one learn, or run", "python train.py"]
            for i, line in enumerate(msg):
                text(surf, line, a.font(18, pixel=False), (r.centerx, r.y + 140 + i * 30),
                     WHITE if i == 0 else MUTED, anchor="center")
            text(surf, "No model", a.font(14, pixel=False), (r.right - 20, r.y + 31), BAD, anchor="midright")
