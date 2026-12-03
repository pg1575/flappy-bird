"""The "AI brain" visualiser.

Shows, live, what the agent sees (inputs), which inputs are driving the
current decision (gradient saliency), a sampled view of the network lighting
up, and the Q-values it is choosing between.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pygame
import torch

from ..ai.agent import DQNAgent
from ..features import FEATURE_NAMES
from .assets import ACCENT, ACCENT_2, BAD, GOOD, GRID, MUTED, PANEL_LIGHT, WHITE, Assets, text
from .widgets import panel, section_title

N_SHOW = 12   # hidden neurons shown per layer


class BrainState:
    """Everything the panel needs for one decision, computed once per agent step."""

    def __init__(self):
        self.obs = None
        self.q = np.zeros(2)
        self.action = 0
        self.acts: list[np.ndarray] = []
        self.saliency = None
        self.history: deque[int] = deque(maxlen=150)

    def update(self, agent: DQNAgent, obs: np.ndarray) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
        q = agent.q(x)[0]
        (q[1] - q[0]).backward()
        self.saliency = (x.grad[0] * x[0]).detach().numpy()   # gradient x input
        self.q = q.detach().numpy()
        self.action = int(np.argmax(self.q))
        self.acts = [a[0].numpy() for a in agent.q.activations(x.detach())]
        self.obs = obs
        self.history.append(self.action)
        agent.q.zero_grad(set_to_none=True)
        return self.action


class BrainPanel:
    def __init__(self, agent: DQNAgent):
        self.agent = agent
        lin = [m for m in agent.q.body if isinstance(m, torch.nn.Linear)]
        self.W = [m.weight.detach().numpy() for m in lin]
        # pick the most "important" neurons per hidden layer to display
        self.show: list[np.ndarray] = []
        for li in range(len(self.W)):
            out_strength = (np.abs(self.W[li + 1]).sum(0) if li + 1 < len(self.W)
                            else np.abs(agent.q.adv[0].weight.detach().numpy()).sum(0))
            idx = np.sort(np.argsort(-out_strength)[:N_SHOW])
            self.show.append(idx)

    # ── drawing ────────────────────────────────────────────────────────
    def draw_network(self, surf, rect: pygame.Rect, st: BrainState, assets: Assets):
        panel(surf, rect, alpha=235, radius=12)
        section_title(surf, assets, "Neural network (live)", (rect.x + 14, rect.y + 10))
        if st.obs is None:
            return
        inner = pygame.Rect(rect.x + 26, rect.y + 44, rect.w - 26 - 92, rect.h - 44 - 34)
        layers_n = [len(st.obs)] + [len(s) for s in self.show] + [2]
        cols = len(layers_n)
        xs = [inner.x + inner.w * i / (cols - 1) for i in range(cols)]

        def ys(n):
            gap = inner.h / max(n, 1)
            return [inner.y + gap * (k + 0.5) for k in range(n)]

        pos = [list(zip([xs[i]] * n, ys(n))) for i, n in enumerate(layers_n)]
        # activations to display, normalised per layer
        vals = [np.clip(np.abs(st.obs), 0, 1)]
        for li, idx in enumerate(self.show):
            a = st.acts[li][idx] if li < len(st.acts) else np.zeros(len(idx))
            vals.append(a / (a.max() + 1e-6))
        qv = st.q - st.q.min()
        vals.append(qv / (qv.max() + 1e-6))

        edge = pygame.Surface(rect.size, pygame.SRCALPHA)
        ox, oy = rect.topleft
        # input -> h1, h1 -> h2
        for li in range(len(self.show)):
            W = self.W[li]
            rows = self.show[li]
            cols_idx = np.arange(W.shape[1]) if li == 0 else self.show[li - 1]
            sub = W[np.ix_(rows, cols_idx)]
            scale = np.abs(sub).max() + 1e-6
            src_v = vals[li]
            for j in range(len(rows)):
                for k in range(len(cols_idx)):
                    w = sub[j, k] / scale
                    strength = abs(w) * (0.25 + 0.75 * src_v[k])
                    if strength < 0.18:
                        continue
                    col = (*GOOD, int(200 * strength)) if w > 0 else (*BAD, int(200 * strength))
                    (x1, y1), (x2, y2) = pos[li][k], pos[li + 1][j]
                    pygame.draw.line(edge, col, (x1 - ox, y1 - oy), (x2 - ox, y2 - oy), 1 + int(strength * 2))
        # last hidden -> outputs (activation-weighted)
        last = vals[-2]
        for k, (x1, y1) in enumerate(pos[-2]):
            for j, (x2, y2) in enumerate(pos[-1]):
                a = last[k]
                if a < 0.15:
                    continue
                col = (*(ACCENT if j == st.action else MUTED), int(160 * a))
                pygame.draw.line(edge, col, (x1 - ox, y1 - oy), (x2 - ox, y2 - oy), 1)
        surf.blit(edge, rect.topleft)

        for li, layer in enumerate(pos):
            for k, (x, y) in enumerate(layer):
                v = float(vals[li][k])
                if li == len(pos) - 1:
                    chosen = k == st.action
                    r = 15
                    pygame.draw.circle(surf, ACCENT if chosen else PANEL_LIGHT, (x, y), r)
                    pygame.draw.circle(surf, WHITE if chosen else GRID, (x, y), r, 2)
                    text(surf, "FLAP" if k else "GLIDE", assets.font(15, pixel=False, bold=chosen),
                         (x + 22, y), ACCENT if chosen else MUTED, anchor="midleft")
                    continue
                r = 7 if li else 8
                c = tuple(int(PANEL_LIGHT[i] + (ACCENT_2[i] - PANEL_LIGHT[i]) * v) for i in range(3))
                pygame.draw.circle(surf, c, (x, y), r)
                pygame.draw.circle(surf, GRID, (x, y), r, 1)
        f = assets.font(13, pixel=False)
        labels = ["inputs", "hidden 1", "hidden 2", "Q-values"]
        for i, lab in enumerate(labels[:cols]):
            text(surf, lab, f, (xs[i], rect.bottom - 16), MUTED, anchor="center")

    def draw_inputs(self, surf, rect: pygame.Rect, st: BrainState, assets: Assets):
        panel(surf, rect, alpha=235, radius=12)
        section_title(surf, assets, "What the AI sees", (rect.x + 14, rect.y + 10))
        text(surf, "value      influence on FLAP", assets.font(13, pixel=False),
             (rect.right - 14, rect.y + 12), MUTED, anchor="topright")
        if st.obs is None:
            return
        f = assets.font(15, pixel=False)
        row_h = (rect.h - 44) / len(FEATURE_NAMES)
        sal = st.saliency if st.saliency is not None else np.zeros(len(st.obs))
        smax = np.abs(sal).max() + 1e-6
        for i, name in enumerate(FEATURE_NAMES):
            y = rect.y + 34 + row_h * i + row_h / 2
            text(surf, name, f, (rect.x + 14, y), WHITE, anchor="midleft")
            # value bar centred at 0
            bar = pygame.Rect(rect.x + 190, y - 6, 140, 12)
            pygame.draw.rect(surf, PANEL_LIGHT, bar, border_radius=6)
            v = float(np.clip(st.obs[i], -1.5, 1.5)) / 1.5
            w = int(abs(v) * bar.w / 2)
            fill = pygame.Rect(bar.centerx - (w if v < 0 else 0), bar.y, w, bar.h)
            pygame.draw.rect(surf, ACCENT_2, fill, border_radius=6)
            pygame.draw.line(surf, GRID, (bar.centerx, bar.y - 2), (bar.centerx, bar.bottom + 2))
            # saliency bar
            sbar = pygame.Rect(rect.right - 160, y - 6, 140, 12)
            pygame.draw.rect(surf, PANEL_LIGHT, sbar, border_radius=6)
            s = float(sal[i] / smax)
            sw = int(abs(s) * sbar.w / 2)
            sfill = pygame.Rect(sbar.centerx - (sw if s < 0 else 0), sbar.y, sw, sbar.h)
            pygame.draw.rect(surf, GOOD if s > 0 else BAD, sfill, border_radius=6)
            pygame.draw.line(surf, GRID, (sbar.centerx, sbar.y - 2), (sbar.centerx, sbar.bottom + 2))

    def draw_decision(self, surf, rect: pygame.Rect, st: BrainState, assets: Assets):
        panel(surf, rect, alpha=235, radius=12)
        section_title(surf, assets, "Decision", (rect.x + 14, rect.y + 10))
        q = st.q
        f = assets.font(15, pixel=False)
        gap = float(q[1] - q[0])
        verdict = "FLAP" if st.action else "GLIDE"
        text(surf, verdict, assets.font(30), (rect.x + 14, rect.y + 34), ACCENT if st.action else WHITE)
        # How strongly does it prefer one action? (difference in expected future reward)
        strength = float(np.tanh(abs(gap) / 0.6))
        word = "certain" if strength > 0.8 else "confident" if strength > 0.45 else "leaning" if strength > 0.15 else "50/50"
        text(surf, f"{word}  (ΔQ {gap:+.2f})", f, (rect.x + 14, rect.y + 72), MUTED)
        # diverging preference bar: GLIDE <──|──> FLAP
        bar = pygame.Rect(rect.x + 220, rect.y + 44, rect.w - 300, 18)
        pygame.draw.rect(surf, PANEL_LIGHT, bar, border_radius=9)
        half = bar.w / 2
        w = int(half * strength)
        if gap >= 0:
            fill = pygame.Rect(bar.centerx, bar.y, w, bar.h)
        else:
            fill = pygame.Rect(bar.centerx - w, bar.y, w, bar.h)
        pygame.draw.rect(surf, ACCENT if gap >= 0 else ACCENT_2, fill, border_radius=9)
        pygame.draw.line(surf, WHITE, (bar.centerx, bar.y - 4), (bar.centerx, bar.bottom + 4), 2)
        text(surf, "GLIDE", f, (bar.x - 8, bar.centery), MUTED, anchor="midright")
        text(surf, "FLAP", f, (bar.right + 8, bar.centery), MUTED, anchor="midleft")
        text(surf, f"Q(glide) {q[0]:+.2f}", assets.font(13, pixel=False), (bar.x, bar.bottom + 6), MUTED)
        text(surf, f"Q(flap) {q[1]:+.2f}", assets.font(13, pixel=False), (bar.right, bar.bottom + 6), MUTED,
             anchor="topright")
        # timeline of recent decisions
        tl = pygame.Rect(rect.x + 14, rect.bottom - 22, rect.w - 28, 10)
        pygame.draw.rect(surf, PANEL_LIGHT, tl, border_radius=4)
        n = st.history.maxlen or 150
        for i, a in enumerate(st.history):
            if a:
                x = tl.x + tl.w * (i + n - len(st.history)) / n
                pygame.draw.rect(surf, ACCENT, (x, tl.y, max(2, tl.w / n), tl.h))
        text(surf, "recent flaps (newest on the right)", assets.font(12, pixel=False),
             (rect.right - 14, rect.y + 12), MUTED, anchor="topright")
