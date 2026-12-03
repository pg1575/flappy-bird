from __future__ import annotations

import time

import numpy as np
import pygame

from ... import config as C
from ...ai.agent import DQNAgent, DQNConfig
from ...ai.trainer import Trainer
from ...env import FlappyBirdEnv
from ...features import OBS_DIM
from ..app import MODELS_DIR
from ..assets import ACCENT, ACCENT_2, BAD, GOOD, MUTED, WHITE, text
from ..charts import LineChart
from ..digits import draw_number
from ..widgets import Button, SegmentGroup, panel
from .base import Scene, stat_card

PX = 592
PW = 1164 - PX
MODES = ["Watch", "Fast", "Turbo"]
SAVE_NAME = "ingame.pt"


class TrainScene(Scene):
    """Train a brand-new agent live and watch it go from flapping randomly to mastering the game."""

    def __init__(self, app):
        super().__init__(app)
        self.theme = self.pick_theme()
        self.bird = self.pick_bird()
        self.pipe = self.pick_pipe()
        self.mode = 0
        self.paused = False
        self.mode_seg = SegmentGroup((PX + PW - 300, 18, 300, 40), MODES, 0, self._set_mode,
                                     hotkeys=[pygame.K_1, pygame.K_2, pygame.K_3])
        bw = (PW - 18) // 4
        y = 812
        self.btns = [
            Button((PX, y, bw, 56), "SAVE", self._save, font_size=18, sub="models/ingame.pt"),
            Button((PX + (bw + 6), y, bw, 56), "EVALUATE", self._start_eval, font_size=18, sub="5 test runs"),
            Button((PX + 2 * (bw + 6), y, bw, 56), "RESET", self._reset, font_size=18, sub="fresh agent"),
            Button((PX + 3 * (bw + 6), y, bw, 56), "WATCH IT", self._watch, font_size=18, primary=True,
                   sub="play saved model"),
        ]
        self.widgets = [self.mode_seg, *self.btns]
        self.chart_score = LineChart((PX, 160, PW, 236), "Score per episode")
        self.chart_loss = LineChart((PX, 406, PW // 2 - 4, 170), "Loss (Huber)")
        self.chart_eval = LineChart((PX + PW // 2 + 4, 406, PW // 2 - 4, 170), "Test score (greedy)")
        self._reset(quiet=True)

    # ── actions ────────────────────────────────────────────────────────
    def _reset(self, quiet: bool = False):
        cfg = DQNConfig(learning_starts=2_000, eps_decay_steps=60_000, buffer_size=100_000)
        agent = DQNAgent(OBS_DIM, 2, cfg)
        self.trainer = Trainer(agent, save_path=None, eval_every=0)
        self.eval_job = None
        self.eval_scores: list[float] = []
        self.sps = 0.0
        self._sps_hist: list[tuple[float, int]] = []
        self.started = time.time()
        if not quiet:
            self.toast("Started a fresh agent: it knows nothing yet", ACCENT)

    def _set_mode(self, i):
        self.mode = i

    def _save(self):
        tr = self.trainer
        path = MODELS_DIR / SAVE_NAME
        tr.agent.save(path, steps=tr.agent.steps, episodes=tr.stats.episodes,
                      eval_mean=self.eval_scores[-1] if self.eval_scores else None, source="in-game")
        self.app.forget_agent(path)
        self.toast(f"Saved models/{SAVE_NAME}  (open WATCH AI to see it)", GOOD)

    def _watch(self):
        self._save()
        self.app.goto("watch", model=SAVE_NAME)

    def _start_eval(self):
        if self.eval_job is None:
            self.eval_job = self._eval_gen()
            self.toast("Evaluating: 5 runs with exploration off…", ACCENT_2, frames=120)

    def _eval_gen(self, episodes: int = 5, max_score: int = 200):
        env = FlappyBirdEnv(max_score=max_score)
        agent = self.trainer.agent
        scores = []
        for ep in range(episodes):
            obs, _ = env.reset(seed=10_000 + ep)
            done = False
            while not done:
                obs, _, term, trunc, info = env.step(agent.act(obs, explore=False))
                done = term or trunc
                yield None
            scores.append(info["score"])
        return scores

    # ── loop ───────────────────────────────────────────────────────────
    def handle(self, ev) -> bool:
        if super().handle(ev):
            return True
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                self.app.goto("menu")
            elif ev.key in (pygame.K_SPACE, pygame.K_p):
                self.paused = not self.paused
            return True
        return False

    def update(self):
        super().update()
        if self.eval_job is not None:
            t0 = time.perf_counter()
            try:
                while time.perf_counter() - t0 < 0.03:
                    next(self.eval_job)
            except StopIteration as e:
                scores = e.value
                mean = float(np.mean(scores))
                self.eval_scores.append(mean)
                self.eval_job = None
                self.toast(f"Test runs: {', '.join(map(str, scores))}   (avg {mean:.1f})", GOOD, frames=240)
            return
        if self.paused:
            return
        tr = self.trainer
        t0 = time.perf_counter()
        if self.mode == 0:
            tr.run(1)
        else:
            budget = 0.014 if self.mode == 1 else 0.045
            while time.perf_counter() - t0 < budget:
                tr.run(4)
        now = time.time()
        self._sps_hist.append((now, tr.stats.steps))
        while len(self._sps_hist) > 2 and now - self._sps_hist[0][0] > 2.0:
            self._sps_hist.pop(0)
        if len(self._sps_hist) > 1:
            (t_a, s_a), (t_b, s_b) = self._sps_hist[0], self._sps_hist[-1]
            self.sps = (s_b - s_a) / max(1e-6, t_b - t_a)

    # ── draw ───────────────────────────────────────────────────────────
    def draw(self, surf):
        a = self.assets
        tr = self.trainer
        st = tr.stats
        self.draw_backdrop(surf, self.theme, dim=225)
        core = tr.core
        v = self.app.renderer.draw(core, self.theme, self.bird, self.pipe, sensors=self.mode == 0)
        surf.blit(v, (0, 0))
        if self.mode == 2:
            dim = pygame.Surface((C.WORLD_W, C.WORLD_H), pygame.SRCALPHA)
            dim.fill((14, 16, 26, 200))
            surf.blit(dim, (0, 0))
            text(surf, "TURBO", a.font(56), (C.WORLD_W // 2, 330), ACCENT, anchor="center", outline=4)
            text(surf, "drawing paused so it can train faster", a.font(18, pixel=False),
                 (C.WORLD_W // 2, 382), WHITE, anchor="center")
            spin = "|/-\\"[(self.t // 6) % 4]
            text(surf, spin, a.font(40), (C.WORLD_W // 2, 440), WHITE, anchor="center")
        else:
            draw_number(surf, core.score, (C.WORLD_W // 2, 110), cell=10)
        text(surf, f"EPISODE {st.episodes + 1}", a.font(22), (16, 16), WHITE, outline=2)
        phase = self._phase()
        text(surf, phase, a.font(16, pixel=False), (16, 46), ACCENT, outline=2)
        if self.paused:
            text(surf, "PAUSED", a.font(44), (C.WORLD_W // 2, 260), WHITE, anchor="center", outline=4)

        # header
        text(surf, "TRAIN AI", a.font(34), (PX + 4, 14), WHITE)
        text(surf, "Double + Dueling DQN, learning live", a.font(14, pixel=False), (PX + 6, 54), MUTED)

        mean = st.mean_scores[-1] if st.mean_scores else 0.0
        cards = [("Steps", f"{st.steps:,}", WHITE, 118), ("Episodes", f"{st.episodes:,}", WHITE, 110),
                 ("Steps/s", f"{self.sps:,.0f}", WHITE, 104), ("Best", str(st.best_score), GOOD, 98)]
        x = PX
        for label, val, col, w in cards:
            stat_card(surf, a, (x, 78, w, 70), label, val, col, size=22)
            x += w + 6
        stat_card(surf, a, (x, 78, PX + PW - x, 70), "Exploration", f"{tr.agent.epsilon * 100:.0f}%", ACCENT_2, size=22)

        self.chart_score.draw(surf, a, [("score", st.scores, (130, 150, 190)),
                                        ("avg100", st.mean_scores, ACCENT)], x_label="episodes")
        self.chart_loss.draw(surf, a, [("loss", st.losses, BAD)])
        self.chart_eval.draw(surf, a, [("avg", self.eval_scores, GOOD)])
        self._draw_explainer(surf, pygame.Rect(PX, 586, PW, 216), mean)
        self.draw_widgets(surf)
        self.draw_toast(surf, center_x=C.WORLD_W // 2, bottom=780)

    def _phase(self) -> str:
        ag = self.trainer.agent
        if len(ag.buffer) < ag.cfg.learning_starts:
            return "Phase 1: random flapping to fill its memory"
        if ag.epsilon > 0.02:
            return f"Phase 2: learning (random moves {ag.epsilon * 100:.0f}% of the time)"
        return "Phase 3: exploration off, refining its best play"

    def _draw_explainer(self, surf, r, mean):
        a = self.assets
        ag = self.trainer.agent
        c = ag.cfg
        panel(surf, r, alpha=235, radius=12)
        text(surf, "HOW IT LEARNS (LIVE)", a.font(13, pixel=False), (r.x + 12, r.y + 10), MUTED)
        until_sync = c.target_update - (ag.steps % c.target_update)
        rows = [
            ("Exploration", f"{ag.epsilon * 100:.0f}% of moves are random, decaying to 0"),
            ("Replay memory", f"{len(ag.buffer):,} / {c.buffer_size:,} past experiences"),
            ("Learning", f"batch {c.batch_size} · lr {c.lr:g} · γ {c.gamma} · {c.n_step}-step returns"),
            ("Target network", f"synced every {c.target_update:,} steps (next in {until_sync:,})"),
            ("Rewards", "+0.1 per frame alive · +1 per pipe · -1 on crash"),
            ("Progress", f"avg of last 100 episodes: {mean:.1f} pipes"),
        ]
        f1, f2 = a.font(15, pixel=False), a.font(15, pixel=False)
        for i, (k, val) in enumerate(rows):
            y = r.y + 40 + i * 28
            text(surf, k, f1, (r.x + 14, y), ACCENT_2)
            text(surf, val, f2, (r.x + 150, y), WHITE)
