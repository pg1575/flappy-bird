from __future__ import annotations

import random

import pygame

from ... import config as C
from ...features import observe
from ..assets import ACCENT, BAD, BIRD_COLORS, GOOD, INK, MUTED, WHITE, text
from ..digits import draw_number
from ..effects import ease_out_back
from ..gameview import GameView
from ..widgets import Button, Selector, panel
from .base import Scene, is_flap

# Chance per decision that the AI "fumbles" (does the opposite of what it
# wanted). Calibrated with tools/evaluate.py --noise on Normal: Rookie averages
# about 9 pipes, Pro about 30, and Perfect clears 1000 every time.
AI_LEVELS = {"Rookie": 0.008, "Pro": 0.0025, "Perfect": 0.0}
LEVEL_NAMES = list(AI_LEVELS)
RIGHT_X = C.WORLD_W + 24
COUNTDOWN = 180


class VersusScene(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.agent = app.load_agent()
        if not self.agent:
            self.widgets = [
                Button((588 - 150, 520, 300, 62), "TRAIN AI", lambda: app.goto("train"), primary=True),
                Button((588 - 150, 600, 300, 62), "MENU", lambda: app.goto("menu")),
            ]
            self.theme = self.pick_theme()
            return
        level = app.settings.get("ai_level", "Pro")
        self.level_idx = LEVEL_NAMES.index(level) if level in LEVEL_NAMES else 1
        self.panel_rect = pygame.Rect(588 - 290, 220, 580, 440)
        pr = self.panel_rect
        self.level_sel = Selector((pr.x + 50, pr.y + 276, pr.w - 100, 46), "AI level", LEVEL_NAMES,
                                  self.level_idx, self._set_level)
        self.btn_rematch = Button((pr.x + 50, pr.bottom - 92, 230, 62), "REMATCH", self.new_round,
                                  primary=True)
        self.btn_menu = Button((pr.right - 280, pr.bottom - 92, 230, 62), "MENU", lambda: app.goto("menu"))
        self.new_round()

    @property
    def level(self) -> str:
        return LEVEL_NAMES[self.level_idx]

    def _set_level(self, i):
        self.level_idx = i
        self.app.settings["ai_level"] = LEVEL_NAMES[i]
        self.app.save_settings()

    def new_round(self):
        seed = random.randrange(1 << 30)
        self.theme = self.pick_theme()
        pipe = self.pick_pipe()
        you_bird = self.pick_bird()
        ai_bird = random.choice([b for b in BIRD_COLORS if b != you_bird])
        cfg = self.app.game_cfg
        self.you = GameView(self.assets, self.app.renderer, cfg, seed=seed, theme=self.theme,
                            bird=you_bird, pipe=pipe, sound=True)
        self.ai = GameView(self.assets, self.app.renderer, cfg, seed=seed, theme=self.theme,
                           bird=ai_bird, pipe=pipe, sound=False)
        self.state = "countdown"
        self.count_t = 0
        self.over_t = 0
        self.flap_queued = False
        self.you_dead_at: int | None = None
        self.ai_dead_at: int | None = None
        self.result: str | None = None
        self.widgets = []

    # ── input ──────────────────────────────────────────────────────────
    def handle(self, ev) -> bool:
        if super().handle(ev):
            return True
        if not self.agent:
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                self.app.goto("menu")
            return True
        key = ev.key if ev.type == pygame.KEYDOWN else None
        if key == pygame.K_ESCAPE:
            self.app.goto("menu")
            return True
        if self.state == "countdown":
            if key == pygame.K_l:
                self._set_level((self.level_idx + 1) % len(LEVEL_NAMES))
            return True
        if self.state == "racing":
            if is_flap(ev):
                self.flap_queued = True
            return True
        if self.state == "over":
            if key in (pygame.K_SPACE, pygame.K_RETURN) and self.over_t > 30:
                self.new_round()
            return True
        return False

    # ── update ─────────────────────────────────────────────────────────
    def update(self):
        super().update()
        if not self.agent:
            return
        you, ai = self.you, self.ai
        if self.state == "countdown":
            self.count_t += 1
            if self.count_t in (1, 60, 120):
                self.assets.play("point")
            if self.count_t >= COUNTDOWN:
                self.state = "racing"
                you.idle = ai.idle = False
                self.assets.play("swooshing")
        elif self.state == "racing":
            if you.core.alive:
                info = you.step(self.flap_queued)
                if info.died:
                    self.you_dead_at = you.core.frame
            self.flap_queued = False
            if ai.core.alive:
                c = ai.core
                flap = False
                if c.frame % 2 == 0:
                    a = self.agent.act(observe(c), explore=False)
                    if random.random() < AI_LEVELS[self.level]:
                        a = 1 - a
                    flap = a == 1
                info = ai.step(flap)
                if info.died:
                    self.ai_dead_at = c.frame
                    if you.core.alive:
                        self.toast("The AI crashed! You're winning, keep going", GOOD)
            if not you.core.alive and you.fall_done:
                self._finish()
        else:
            self.over_t += 1
        you.update_fx()
        ai.update_fx()

    def _finish(self):
        if self.ai_dead_at is not None and self.ai_dead_at < self.you_dead_at:
            self.result = "you"
        elif self.ai_dead_at is not None and self.ai_dead_at == self.you_dead_at:
            self.result = "draw"
        else:
            self.result = "ai"
        rec = self.app.settings.setdefault("versus", {"you": 0, "ai": 0})
        if self.result in ("you", "ai"):
            rec[self.result] = rec.get(self.result, 0) + 1
        self.app.save_settings()
        self.state = "over"
        self.over_t = 0
        self.widgets = [self.level_sel, self.btn_rematch, self.btn_menu]
        self.assets.play("swooshing")

    # ── draw ───────────────────────────────────────────────────────────
    def draw(self, surf):
        a = self.assets
        surf.fill(INK)
        if not self.agent:
            self.draw_backdrop(surf, self.theme, dim=200)
            text(surf, "HUMAN vs AI", a.font(48), (588, 300), WHITE, anchor="center", outline=3)
            text(surf, "You need a trained model to race against.", a.font(20, pixel=False), (588, 380),
                 MUTED, anchor="center")
            self.draw_widgets(surf)
            return
        you, ai = self.you, self.ai
        racing_or_over = self.state != "countdown"
        you.draw(surf, (0, 0), score=racing_or_over, label="YOU")
        ai.draw(surf, (RIGHT_X, 0), score=racing_or_over, label=f"AI - {self.level.upper()}")
        if not ai.core.alive and self.state == "racing":
            dim = pygame.Surface((C.WORLD_W, C.WORLD_H), pygame.SRCALPHA)
            dim.fill((10, 12, 20, 150))
            surf.blit(dim, (RIGHT_X, 0))
            text(surf, "CRASHED", a.font(48), (RIGHT_X + 288, 330), BAD, anchor="center", outline=3)
            n = ai.core.score
            text(surf, f"at {n} pipe{'' if n == 1 else 's'}", a.num_font(24), (RIGHT_X + 288, 380), WHITE,
                 anchor="center", outline=2)
        # divider + VS badge
        pygame.draw.rect(surf, INK, (C.WORLD_W, 0, 24, C.WORLD_H))
        pygame.draw.line(surf, ACCENT, (C.WORLD_W + 12, 0), (C.WORLD_W + 12, C.WORLD_H), 2)
        pygame.draw.circle(surf, INK, (588, 450), 40)
        pygame.draw.circle(surf, ACCENT, (588, 450), 36)
        text(surf, "VS", a.font(30), (588, 452), INK, anchor="center")

        if self.state == "countdown":
            n = 3 - self.count_t // 60
            k = (self.count_t % 60) / 60
            draw_number(surf, max(1, n), (288, 330), cell=int(22 - 8 * k))
            text(surf, "GET READY", a.font(28), (288, 430), ACCENT, anchor="center", outline=3)
            text(surf, "SPACE / CLICK to flap", a.font(18, pixel=False), (288, 474), WHITE, anchor="center",
                 outline=2)
            text(surf, "L to change AI level", a.font(18, pixel=False), (RIGHT_X + 288, 474), WHITE,
                 anchor="center", outline=2)
            text(surf, "Same pipes. Last bird flying wins.", a.font(20, pixel=False), (588, 760), WHITE,
                 anchor="center", outline=2)
        elif self.state == "racing" and self.you.core.frame < 40:
            text(surf, "GO!", a.font(90), (288, 330), GOOD, anchor="center", outline=5)
        elif self.state == "over":
            self._draw_result(surf)
        self.draw_widgets(surf)
        self.draw_toast(surf)

    def _draw_result(self, surf):
        a = self.assets
        k = ease_out_back(min(1.0, self.over_t / 28))
        pr = self.panel_rect
        dim = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        dim.fill((8, 10, 18, int(150 * min(1.0, self.over_t / 15))))
        surf.blit(dim, (0, 0))
        r = pr.move(0, int((1 - k) * 600))
        panel(surf, r, alpha=252, radius=18, border=ACCENT)
        title, col = {"you": ("YOU WIN!", GOOD), "ai": ("AI WINS", BAD), "draw": ("DRAW", ACCENT)}[self.result]
        text(surf, title, a.font(64), (r.centerx, r.y + 64), col, anchor="center", outline=4)
        ys, ai_s = self.you.core.score, self.ai.core.score
        text(surf, "YOU", a.font(22), (r.centerx - 120, r.y + 130), MUTED, anchor="center")
        draw_number(surf, ys, (r.centerx - 120, r.y + 182), cell=8)
        text(surf, "AI", a.font(22), (r.centerx + 120, r.y + 130), MUTED, anchor="center")
        draw_number(surf, ai_s, (r.centerx + 120, r.y + 182), cell=8)
        if self.ai.core.alive:
            text(surf, "(AI still flying)", a.font(14, pixel=False), (r.centerx + 120, r.y + 222), MUTED,
                 anchor="center")
        rec = self.app.settings.get("versus", {})
        text(surf, f"All-time record:  You {rec.get('you', 0)}  -  {rec.get('ai', 0)} AI",
             a.font(17, pixel=False), (r.centerx, r.y + 250), MUTED, anchor="center")
        # keep widgets aligned with the sliding panel
        dy = r.y - pr.y
        self.level_sel.rect.y = pr.y + 276 + dy
        self.level_sel.left.y = self.level_sel.right.y = self.level_sel.rect.y
        self.btn_rematch.rect.y = self.btn_menu.rect.y = pr.bottom - 92 + dy
