"""Dueling Q-network.

Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)

Splitting "how good is this state" (V) from "how much better is each action"
(A) helps in Flappy Bird, where in most states both actions are about equally
good and only a few frames really matter.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DuelingQNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int = 2, hidden: tuple[int, ...] = (128, 128)):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = tuple(hidden)
        layers: list[nn.Module] = []
        prev = obs_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.body = nn.Sequential(*layers)
        self.value = nn.Sequential(nn.Linear(prev, 64), nn.ReLU(), nn.Linear(64, 1))
        self.adv = nn.Sequential(nn.Linear(prev, 64), nn.ReLU(), nn.Linear(64, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        v = self.value(h)
        a = self.adv(h)
        return v + a - a.mean(dim=-1, keepdim=True)

    @torch.no_grad()
    def activations(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Hidden-layer activations, for the brain visualiser."""
        acts = []
        h = x
        for layer in self.body:
            h = layer(h)
            if isinstance(layer, nn.ReLU):
                acts.append(h)
        return acts
