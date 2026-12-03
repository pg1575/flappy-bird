from __future__ import annotations

import random

import pygame

from ... import config as C
from ...config import DIFFICULTY_NAMES, MEDALS, medal_for
from ..assets import ACCENT, GOOD, INK, MUTED, WHITE, text, wrap
from ..digits import draw_number
from ..effects import ease_out_back
from ..gameview import GameView
from ..renderer import draw_medal
from ..widgets import Button, panel
from .base import Scene, is_flap, stat_card

VX = 300   # viewport x on the canvas

TIPS = [
    "Tap in a steady rhythm. Panicked double-taps are what usually kill you.",
    "Aim for the lower half of each gap: a flap lifts you about 80 px.",
    "Watch the AI (main menu) to see the timing it learned.",
    "On Insane the pipes drift up and down. Look at the next gap early.",
    "Press D on the Get Ready screen to change the difficulty.",
    "Medals: bronze 10, silver 20, gold 30, platinum 40.",
]


class PlayScene(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.session: list[int] = []
        self.tip = random.choice(TIPS)
        self.btn_retry = Button((VX + 98, 640, 180, 60), "RETRY", self.new_round, primary=True)
        self.btn_menu = Button((VX + 298, 640, 180, 60), "MENU", lambda: app.goto("menu"))
        self.btn_resume = Button((VX + 168, 380, 240, 60), "RESUME", self._resume, primary=True)
        self.btn_restart = Button((VX + 168, 456, 240, 60), "RESTART", self.new_round)
        self.btn_quit = Button((VX + 168, 532, 240, 60), "MENU", lambda: app.goto("menu"))
        self.new_round()

    # ── state ──────────────────────────────────────────────────────────
    def new_round(self):
        self.view = GameView(self.assets, self.app.renderer, self.app.game_cfg,
                             theme=self.pick_theme(), bird=self.pick_bird(), pipe=self.pick_pipe())
        self.state = "ready"
        self.flap_queued = False
        self.over_t = 0
        self.new_best = False
        self.shown_score = 0
        self.assets.play("swooshing") if self.session else None
        self._set_widgets()

    def _set_widgets(self):
        self.widgets = {
            "over": [self.btn_retry, self.btn_menu],
            "paused": [self.btn_resume, self.btn_restart, self.btn_quit],
        }.get(self.state, [])

    def _resume(self):
        self.state = "playing"
        self._set_widgets()

    # ── input ──────────────────────────────────────────────────────────
    def handle(self, ev) -> bool:
        st = self.state
        if super().handle(ev):
            return True
        key = ev.key if ev.type == pygame.KEYDOWN else None
        if st == "ready":
            if key == pygame.K_ESCAPE:
                self.app.goto("menu")
            elif key == pygame.K_d:
                self.app.cycle_difficulty()
                self.new_round()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and ev.pos[0] < VX:
                if pygame.Rect(20, 20, 260, 96).collidepoint(ev.pos):
                    self.app.cycle_difficulty()
                    self.new_round()
            elif is_flap(ev):
                self.state = "playing"
                self.flap_queued = True
            return True
        if st == "playing":
            if key in (pygame.K_p, pygame.K_ESCAPE):
                self.state = "paused"
                self._set_widgets()
            elif is_flap(ev):
                self.flap_queued = True
            return True
        if st == "paused":
            if key in (pygame.K_p, pygame.K_ESCAPE, pygame.K_SPACE):
                self._resume()
            return True
        if st == "over":
            if key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_UP) and self.over_t > 25:
                self.new_round()
            elif key == pygame.K_ESCAPE:
                self.app.goto("menu")
            return True
        return False

    # ── update ─────────────────────────────────────────────────────────
    def update(self):
        super().update()
        v = self.view
        if self.state == "playing":
            info = v.step(self.flap_queued)
            self.flap_queued = False
            if info.died:
                self.state = "dead"
                self.session.append(v.core.score)
                self.new_best = self.app.submit_score(v.core.score)
        if self.state != "paused":
            v.update_fx()
        if self.state == "dead" and v.fall_done:
            self.state = "over"
            self.over_t = 0
            self._set_widgets()
            self.assets.play("swooshing")
        if self.state == "over":
            self.over_t += 1
            score = v.core.score
            if self.over_t > 30 and self.shown_score < score and self.over_t % 2 == 0:
                self.shown_score = min(score, self.shown_score + max(1, score // 25))
            # buttons slide in
            off = int((1 - ease_out_back(min(1.0, (self.over_t - 20) / 30))) * 260)
            self.btn_retry.rect.y = 640 + off
            self.btn_menu.rect.y = 640 + off

    # ── draw ───────────────────────────────────────────────────────────
    def draw(self, surf):
        v = self.view
        self.draw_backdrop(surf, v.theme, scroll=v.tick * v.core.cfg.pipe_speed, dim=170)
        show_score = self.state in ("playing", "paused", "dead")
        rect = v.draw(surf, (VX, 0), score=show_score)
        pygame.draw.rect(surf, INK, rect.inflate(6, 6), 3)
        a = self.assets
        if self.state == "ready":
            msg = a.image("message.png")
            surf.blit(msg, msg.get_rect(center=(VX + 288, 410)))
            text(surf, "SPACE  /  CLICK  /  UP  to flap", a.font(20, pixel=False), (VX + 288, 728), WHITE,
                 anchor="center", outline=2)
            text(surf, f"{self.app.settings['difficulty'].upper()}", a.font(24), (VX + 288, 60), ACCENT,
                 anchor="center", outline=3)
        elif self.state == "paused":
            dim = pygame.Surface(rect.size, pygame.SRCALPHA)
            dim.fill((10, 12, 20, 160))
            surf.blit(dim, rect.topleft)
            text(surf, "PAUSED", a.font(64), (VX + 288, 290), WHITE, anchor="center", outline=4)
        elif self.state == "over":
            self._draw_scoreboard(surf)
        self._draw_left(surf)
        self._draw_right(surf)
        self.draw_widgets(surf)

    def _draw_scoreboard(self, surf):
        a = self.assets
        t = self.over_t
        go = a.image("gameover.png")
        k = ease_out_back(min(1.0, t / 25))
        surf.blit(go, go.get_rect(center=(VX + 288, int(-60 + 260 * k))))
        k2 = ease_out_back(min(1.0, max(0.0, (t - 10) / 30)))
        board = pygame.Rect(0, 0, 440, 250)
        board.center = (VX + 288, int(1100 - (1100 - 450) * k2))
        pygame.draw.rect(surf, (222, 216, 149), board, border_radius=14)
        pygame.draw.rect(surf, (84, 56, 71), board, 4, border_radius=14)
        inner = board.inflate(-20, -20)
        pygame.draw.rect(surf, (210, 200, 128), inner, 2, border_radius=10)
        score = self.view.core.score
        medal = medal_for(score)
        text(surf, "MEDAL", a.font(20), (board.x + 92, board.y + 40), (226, 118, 64), anchor="center")
        draw_medal(surf, (board.x + 92, board.y + 130), medal if self.shown_score >= score else None, 50)
        text(surf, "SCORE", a.font(20), (board.right - 40, board.y + 40), (226, 118, 64), anchor="midright")
        draw_number(surf, self.shown_score, (board.right - 36, board.y + 90), cell=6, anchor="midright")
        text(surf, "BEST", a.font(20), (board.right - 40, board.y + 140), (226, 118, 64), anchor="midright")
        draw_number(surf, self.app.high_score(), (board.right - 36, board.y + 192), cell=6, anchor="midright")
        if self.new_best and self.shown_score >= score and (t // 15) % 2 == 0:
            badge = pygame.Rect(0, 0, 76, 30)
            badge.midright = (board.right - 160, board.y + 192)
            pygame.draw.rect(surf, (232, 84, 64), badge, border_radius=8)
            text(surf, "NEW", a.font(18), badge.center, WHITE, anchor="center")

    def _draw_left(self, surf):
        a = self.assets
        ready = self.state == "ready"
        stat_card(surf, a, (20, 20, 260, 96), "Difficulty", self.app.settings["difficulty"],
                  ACCENT, sub="D / click to change" if ready else None)
        r = pygame.Rect(20, 132, 260, 266)
        panel(surf, r)
        text(surf, "PERSONAL BESTS", a.font(13, pixel=False), (r.x + 12, r.y + 10), MUTED)
        y = r.y + 54
        for name in DIFFICULTY_NAMES:
            sc = self.app.high_score(name)
            col = WHITE if name == self.app.settings["difficulty"] else MUTED
            text(surf, name, a.font(19, pixel=False), (r.x + 18, y), col, anchor="midleft")
            text(surf, str(sc), a.num_font(20), (r.right - 62, y), col, anchor="midright")
            draw_medal(surf, (r.right - 32, int(y)), medal_for(sc), radius=14)
            y += 54
        r = pygame.Rect(20, 414, 260, 220)
        panel(surf, r)
        text(surf, "MEDALS", a.font(13, pixel=False), (r.x + 12, r.y + 10), MUTED)
        y = r.y + 58
        for threshold, name in reversed(MEDALS):
            draw_medal(surf, (r.x + 34, int(y)), name, radius=16)
            text(surf, f"{name.title()}", a.font(19, pixel=False), (r.x + 64, y), WHITE, anchor="midleft")
            text(surf, f"{threshold}+", a.num_font(18), (r.right - 18, y), MUTED, anchor="midright")
            y += 44

    def _draw_right(self, surf):
        a = self.assets
        x = VX + C.WORLD_W + 20
        r = pygame.Rect(x, 20, 260, 236)
        panel(surf, r)
        text(surf, "CONTROLS", a.font(13, pixel=False), (r.x + 12, r.y + 10), MUTED)
        rows = [("SPACE / CLICK", "Flap"), ("P", "Pause"), ("ESC", "Menu"), ("M", "Mute"),
                ("F11", "Fullscreen")]
        y = r.y + 52
        for k, label in rows:
            kw = a.font(15, pixel=False).size(k)[0] + 16
            kr = pygame.Rect(r.x + 16, y - 14, kw, 28)
            pygame.draw.rect(surf, (60, 66, 88), kr, border_radius=6)
            text(surf, k, a.font(15, pixel=False), kr.center, WHITE, anchor="center")
            text(surf, label, a.font(17, pixel=False), (r.right - 16, y), MUTED, anchor="midright")
            y += 38
        games = len(self.session)
        avg = sum(self.session) / games if games else 0
        r = pygame.Rect(x, 272, 260, 160)
        panel(surf, r)
        text(surf, "THIS SESSION", a.font(13, pixel=False), (r.x + 12, r.y + 10), MUTED)
        for i, (label, val) in enumerate((("Games", str(games)), ("Average", f"{avg:.1f}"),
                                          ("Best", str(max(self.session, default=0))))):
            yy = r.y + 52 + i * 36
            text(surf, label, a.font(18, pixel=False), (r.x + 18, yy), WHITE, anchor="midleft")
            text(surf, val, a.num_font(20), (r.right - 18, yy), GOOD if label == "Best" else WHITE,
                 anchor="midright")
        r = pygame.Rect(x, 448, 260, 186)
        panel(surf, r)
        text(surf, "TIP", a.font(13, pixel=False), (r.x + 12, r.y + 10), MUTED)
        f = a.font(17, pixel=False)
        for i, line in enumerate(wrap(self.tip, f, r.w - 32)):
            text(surf, line, f, (r.x + 16, r.y + 40 + i * 26), WHITE)
