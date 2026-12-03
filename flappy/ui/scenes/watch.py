from __future__ import annotations

import time

import pygame

from ... import config as C
from ...features import observe
from ..assets import ACCENT, BAD, MUTED, WHITE, text
from ..brain import BrainPanel, BrainState
from ..gameview import GameView
from ..widgets import Button, SegmentGroup, Toggle, panel
from .base import Scene, stat_card

SPEEDS = [("1x", 1), ("2x", 2), ("5x", 5), ("20x", 20), ("MAX", 0)]
PX = 592            # right panel x
PW = 1164 - PX      # right panel width


class WatchScene(Scene):
    """Watch the trained agent play, with its "brain" visualised live."""

    def __init__(self, app, model: str | None = None):
        super().__init__(app)
        self.files = app.model_files()
        self.model_idx = 0
        if model:
            names = [f.name for f in self.files]
            if model in names:
                self.model_idx = names.index(model)
        self.speed_idx = 0
        self.paused = False
        self.sensors, self.paths, self.hitbox = True, True, False
        self.diff_rect = pygame.Rect(0, 0, 0, 0)

        self.model_btn = Button((PX + PW - 190, 14, 190, 52), "model", self._next_model,
                                font_size=18, hotkey=pygame.K_l, sub="L to switch model")
        self.speed = SegmentGroup((PX + 76, 790, 340, 36), [s for s, _ in SPEEDS], 0, self._set_speed,
                                  hotkeys=[pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5])
        self.pause_btn = Button((PX + PW - 136, 788, 124, 40), "PAUSE", self._toggle_pause, font_size=18,
                                hotkey=pygame.K_p)
        tw = (PW - 24) // 3
        self.toggles = [
            Toggle((PX + 14, 840, tw - 14, 40), "Sensors", True, lambda v: setattr(self, "sensors", v),
                   hotkey=pygame.K_s),
            Toggle((PX + 14 + tw, 840, tw - 14, 40), "Paths", True, lambda v: setattr(self, "paths", v),
                   hotkey=pygame.K_t),
            Toggle((PX + 14 + 2 * tw, 840, tw - 14, 40), "Hitbox", False,
                   lambda v: setattr(self, "hitbox", v), hotkey=pygame.K_h),
        ]
        self.no_model_btns = [
            Button((PX + PW // 2 - 150, 520, 300, 62), "TRAIN AI", lambda: app.goto("train"), primary=True),
            Button((PX + PW // 2 - 150, 600, 300, 62), "MENU", lambda: app.goto("menu")),
        ]
        self.theme = self.pick_theme()
        self._load_model()

    # ── model / round management ───────────────────────────────────────
    def _load_model(self):
        self.agent = None
        if self.files:
            self.path = self.files[self.model_idx]
            self.agent = self.app.load_agent(self.path)
        if self.agent:
            self.brain = BrainPanel(self.agent)
            self.model_btn.label = self.path.name
            self.widgets = [self.model_btn, self.speed, self.pause_btn, *self.toggles]
        else:
            self.widgets = list(self.no_model_btns)
        self.scores: list[int] = []
        self.best = 0
        self.new_round()

    def _next_model(self):
        if len(self.files) > 1:
            self.model_idx = (self.model_idx + 1) % len(self.files)
            self._load_model()
            self.toast(f"Loaded {self.path.name}", ACCENT)
        else:
            self.toast("Only one model in models/ (train another one to compare)", MUTED)

    def new_round(self):
        self.view = GameView(self.assets, self.app.renderer, self.app.game_cfg, theme=self.theme,
                             bird=self.pick_bird(), pipe=self.pick_pipe(), sound=True)
        self.view.idle = False
        self.bstate = BrainState()
        self.dead_t = 0
        if self.agent:
            self.bstate.update(self.agent, observe(self.view.core))

    def _set_speed(self, i):
        self.speed_idx = i

    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.label = "PLAY" if self.paused else "PAUSE"

    # ── loop ───────────────────────────────────────────────────────────
    def handle(self, ev) -> bool:
        if super().handle(ev):
            return True
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                self.app.goto("menu")
            elif ev.key == pygame.K_SPACE and self.agent:
                self._toggle_pause()
            elif ev.key in (pygame.K_PERIOD, pygame.K_RIGHT) and self.paused and self.agent:
                for _ in range(2):
                    if self.view.core.alive:
                        self._sim_frame(fx=True, brain=True)
            elif ev.key == pygame.K_d and self.agent:
                self._change_difficulty()
            return True
        if (ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.agent
                and self.diff_rect.collidepoint(ev.pos)):
            self._change_difficulty()
            return True
        return False

    def _change_difficulty(self):
        d = self.app.cycle_difficulty()
        self.scores, self.best = [], 0
        self.new_round()
        self.toast(f"Difficulty: {d}", ACCENT)

    def _sim_frame(self, fx: bool, brain: bool):
        c = self.view.core
        flap = False
        if c.frame % 2 == 0:            # the agent decides every 2 frames (as in training)
            obs = observe(c)
            a = self.bstate.update(self.agent, obs) if brain else self.agent.act(obs, explore=False)
            flap = a == 1
        info = self.view.step(flap, fx=fx)
        if info.died:
            self.scores.append(c.score)
            self.best = max(self.best, c.score)

    def update(self):
        super().update()
        if not self.agent:
            return
        v = self.view
        n = SPEEDS[self.speed_idx][1]
        v.sound = n == 1
        if not self.paused:
            if v.core.alive:
                start = time.perf_counter()
                i = 0
                while v.core.alive:
                    self._sim_frame(fx=n in (1, 2), brain=n in (1, 2))
                    i += 1
                    if n and i >= n:
                        break
                    if not n and time.perf_counter() - start > 0.012:
                        break
                if n > 2 or n == 0:
                    if v.core.alive:
                        self.bstate.update(self.agent, observe(v.core))
            else:
                self.dead_t += 1
                if self.dead_t > (50 if n in (1, 2) else 4):
                    self.new_round()
            v.update_fx()

    # ── draw ───────────────────────────────────────────────────────────
    def draw(self, surf):
        self.draw_backdrop(surf, self.theme, dim=225)
        a = self.assets
        if not self.agent:
            self.view.draw(surf, (0, 0), score=False)
            text(surf, "WATCH AI", a.font(40), (PX + PW // 2, 300), WHITE, anchor="center", outline=3)
            for i, line in enumerate(["No trained model found in models/.", "",
                                      "Train one here in the game (TRAIN AI)", "or run:  python train.py"]):
                text(surf, line, a.font(19, pixel=False), (PX + PW // 2, 370 + i * 30),
                     WHITE if i == 0 else MUTED, anchor="center")
            self.draw_widgets(surf)
            return
        v = self.view
        v.draw(surf, (0, 0), score=True, sensors=self.sensors, trajectories=self.paths,
               hitbox=self.hitbox, decision=self.bstate.action if v.core.alive else None)
        label = SPEEDS[self.speed_idx][0]
        if label != "1x":
            text(surf, f">> {label}", a.font(22), (16, 16), ACCENT, outline=2)
        if self.paused:
            text(surf, "PAUSED", a.font(44), (C.WORLD_W // 2, 300), WHITE, anchor="center", outline=4)
            text(surf, "press  .  to step one decision", a.font(18, pixel=False), (C.WORLD_W // 2, 346),
                 WHITE, anchor="center", outline=2)

        # header
        text(surf, "WATCH AI", a.font(34), (PX + 4, 14), WHITE)
        meta = self.agent.meta
        bits = ["Dueling Double DQN"]
        if isinstance(meta.get("eval_mean"), (int, float)):
            bits.append(f"test avg {meta['eval_mean']:.0f}")
        if meta.get("steps"):
            bits.append(f"{meta['steps'] / 1000:.0f}k steps")
        text(surf, "  ·  ".join(bits), a.font(14, pixel=False), (PX + 6, 54), MUTED)

        # stats
        recent = self.scores[-20:]
        avg = sum(recent) / len(recent) if recent else 0.0
        cards = [("Score", str(v.core.score), ACCENT, 106), ("Best", str(self.best), WHITE, 106),
                 ("Runs", str(len(self.scores)), WHITE, 96), ("Avg (20)", f"{avg:.1f}", WHITE, 114)]
        x = PX
        for label, val, col, w in cards:
            stat_card(surf, a, (x, 76, w, 70), label, val, col)
            x += w + 6
        self.diff_rect = pygame.Rect(x, 76, PX + PW - x, 70)
        stat_card(surf, a, self.diff_rect, "Difficulty (D)", self.app.settings["difficulty"], ACCENT, size=20)

        self.brain.draw_network(surf, pygame.Rect(PX, 156, PW, 260), self.bstate, a)
        self.brain.draw_inputs(surf, pygame.Rect(PX, 426, PW, 210), self.bstate, a)
        self.brain.draw_decision(surf, pygame.Rect(PX, 646, PW, 120), self.bstate, a)
        panel(surf, pygame.Rect(PX, 776, PW, 112), alpha=235, radius=12)
        text(surf, "SPEED", a.font(15, pixel=False), (PX + 14, 808), MUTED, anchor="midleft")
        if not v.core.alive and self.dead_t < 50:
            text(surf, "CRASHED", a.font(40), (C.WORLD_W // 2, 300), BAD, anchor="center", outline=3)
        self.draw_widgets(surf)
        self.draw_toast(surf, center_x=C.WORLD_W // 2, bottom=780)
