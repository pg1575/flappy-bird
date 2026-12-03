"""Double + Dueling DQN agent with n-step returns and a target network.

Also uses *Prioritized Experience Replay* (PER): transitions the network
predicts badly (crashes, mostly) get replayed more often. Without it, a good
agent's memory fills up with "flying fine" and it forgets what danger looks
like, which is the classic DQN collapse.

Fixes over the original agent:
* rewards are per-step (the old env returned a running total)
* a separate *target network* gives stable learning targets
* *Double DQN*: the online net picks the next action, the target net scores it
* Huber loss, gradient clipping, a sensible learning rate (1e-3 → 1e-4)
* a vectorised numpy replay buffer instead of a Python loop per sample
* epsilon decays smoothly; exploration flaps rarely so random play
  doesn't just pin the bird to the ceiling
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .network import DuelingQNet


@dataclass
class DQNConfig:
    hidden: tuple[int, ...] = (128, 128)
    lr: float = 2.5e-4
    gamma: float = 0.99
    n_step: int = 3
    batch_size: int = 256
    buffer_size: int = 300_000
    learning_starts: int = 5_000
    train_every: int = 2
    target_update: int = 2_500          # hard update period (agent steps)
    eps_start: float = 1.0
    eps_end: float = 0.0
    eps_decay_steps: int = 100_000
    explore_flap_prob: float = 0.12     # P(flap) when acting randomly
    grad_clip: float = 10.0
    double: bool = True
    per: bool = True                    # prioritized experience replay
    per_alpha: float = 0.6              # how strongly to prioritise (0 = uniform)
    per_beta0: float = 0.4              # importance-sampling correction, annealed to 1
    per_beta_steps: int = 500_000
    per_eps: float = 1e-3


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.disc = np.zeros(capacity, np.float32)   # gamma^k for the n-step tail
        self.idx = 0
        self.size = 0

    def add(self, o, a, r, o2, d, disc):
        i = self.idx
        self.obs[i], self.act[i], self.rew[i] = o, a, r
        self.next_obs[i], self.done[i], self.disc[i] = o2, d, disc
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int):
        j = np.random.randint(0, self.size, size=n)
        return (self.obs[j], self.act[j], self.rew[j], self.next_obs[j], self.done[j], self.disc[j])

    def __len__(self):
        return self.size


class SumTree:
    """Binary sum-tree over priorities with vectorised batch search/update."""

    def __init__(self, capacity: int):
        cap = 1
        while cap < capacity:
            cap *= 2
        self.cap = cap
        self.tree = np.zeros(2 * cap, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def set_one(self, i: int, p: float) -> None:
        pos = i + self.cap
        delta = p - self.tree[pos]
        while pos >= 1:
            self.tree[pos] += delta
            pos //= 2

    def set_many(self, idx: np.ndarray, p: np.ndarray) -> None:
        pos = idx + self.cap
        self.tree[pos] = p
        pos = np.unique(pos // 2)
        while True:
            self.tree[pos] = self.tree[2 * pos] + self.tree[2 * pos + 1]
            if pos[0] == 1:
                break
            pos = np.unique(pos // 2)

    def find(self, values: np.ndarray) -> np.ndarray:
        """Leaf index for each prefix-sum value (all leaves are at the same depth)."""
        idx = np.ones(len(values), dtype=np.int64)
        v = values.astype(np.float64).copy()
        while idx[0] < self.cap:
            left = 2 * idx
            lv = self.tree[left]
            right = v > lv
            v = np.where(right, v - lv, v)
            idx = np.where(right, left + 1, left)
        return idx - self.cap


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, capacity: int, obs_dim: int, alpha: float = 0.6, eps: float = 1e-3):
        super().__init__(capacity, obs_dim)
        self.tree = SumTree(capacity)
        self.alpha, self.eps = alpha, eps
        self.max_prio = 1.0

    def add(self, o, a, r, o2, d, disc):
        i = self.idx
        super().add(o, a, r, o2, d, disc)
        self.tree.set_one(i, self.max_prio ** self.alpha)   # new data is seen at least once

    def sample(self, n: int, beta: float = 0.4):
        total = self.tree.total
        seg = total / n
        vals = (np.arange(n) + np.random.rand(n)) * seg       # stratified sampling
        j = self.tree.find(np.minimum(vals, total * (1 - 1e-12)))
        j = np.minimum(j, self.size - 1)
        p = self.tree.tree[j + self.tree.cap] / total
        w = (self.size * np.maximum(p, 1e-12)) ** (-beta)
        w = (w / w.max()).astype(np.float32)
        return (self.obs[j], self.act[j], self.rew[j], self.next_obs[j], self.done[j], self.disc[j], j, w)

    def update_priorities(self, idx: np.ndarray, td: np.ndarray) -> None:
        prio = np.abs(td) + self.eps
        self.max_prio = max(self.max_prio, float(prio.max()))
        self.tree.set_many(idx, prio ** self.alpha)


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int = 2, cfg: DQNConfig | None = None,
                 device: str = "cpu"):
        self.cfg = cfg or DQNConfig()
        self.obs_dim, self.n_actions = obs_dim, n_actions
        self.device = torch.device(device)
        self.q = DuelingQNet(obs_dim, n_actions, self.cfg.hidden).to(self.device)
        self.q_target = DuelingQNet(obs_dim, n_actions, self.cfg.hidden).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.cfg.lr)
        c = self.cfg
        self.buffer = (PrioritizedReplayBuffer(c.buffer_size, obs_dim, c.per_alpha, c.per_eps) if c.per
                       else ReplayBuffer(c.buffer_size, obs_dim))
        self._nstep: deque = deque()
        self.steps = 0
        self.updates = 0
        self.last_loss: float | None = None
        self.meta: dict = {}

    # ── acting ─────────────────────────────────────────────────────────
    @property
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.steps / max(1, c.eps_decay_steps))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.q(t)[0].cpu().numpy()

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore and random.random() < self.epsilon:
            return int(random.random() < self.cfg.explore_flap_prob)
        return int(np.argmax(self.q_values(obs)))

    # ── learning ───────────────────────────────────────────────────────
    def observe(self, o, a, r, o2, terminated: bool, episode_end: bool) -> None:
        """Feed one transition. Handles n-step aggregation internally."""
        self.steps += 1
        self._nstep.append((o, a, r, o2, terminated))
        if len(self._nstep) >= self.cfg.n_step:
            self._flush_one()
        if episode_end:
            while self._nstep:
                self._flush_one()
        if (len(self.buffer) >= self.cfg.learning_starts
                and self.steps % self.cfg.train_every == 0):
            self.learn()
        if self.steps % self.cfg.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())

    def _flush_one(self) -> None:
        g, ret, disc = self.cfg.gamma, 0.0, 1.0
        o, a = self._nstep[0][0], self._nstep[0][1]
        o2, done = self._nstep[0][3], self._nstep[0][4]
        for (_, _, r, nxt, d) in self._nstep:
            ret += disc * r
            disc *= g
            o2, done = nxt, d
            if d:
                break
        self.buffer.add(o, a, ret, o2, float(done), disc)
        self._nstep.popleft()

    @property
    def beta(self) -> float:
        c = self.cfg
        return min(1.0, c.per_beta0 + (1.0 - c.per_beta0) * self.steps / max(1, c.per_beta_steps))

    def learn(self) -> float:
        per = isinstance(self.buffer, PrioritizedReplayBuffer)
        if per:
            o, a, r, o2, d, disc, idx, w = self.buffer.sample(self.cfg.batch_size, self.beta)
        else:
            o, a, r, o2, d, disc = self.buffer.sample(self.cfg.batch_size)
            idx, w = None, None
        dev = self.device
        o = torch.as_tensor(o, device=dev)
        a = torch.as_tensor(a, device=dev)
        r = torch.as_tensor(r, device=dev)
        o2 = torch.as_tensor(o2, device=dev)
        d = torch.as_tensor(d, device=dev)
        disc = torch.as_tensor(disc, device=dev)

        q = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.cfg.double:
                a2 = self.q(o2).argmax(1, keepdim=True)
                q2 = self.q_target(o2).gather(1, a2).squeeze(1)
            else:
                q2 = self.q_target(o2).max(1).values
            target = r + disc * (1.0 - d) * q2
        elementwise = F.smooth_l1_loss(q, target, reduction="none")
        if per:
            loss = (torch.as_tensor(w, device=dev) * elementwise).mean()
            self.buffer.update_priorities(idx, (q - target).detach().cpu().numpy())
        else:
            loss = elementwise.mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.grad_clip)
        self.opt.step()
        self.updates += 1
        self.last_loss = float(loss.item())
        return self.last_loss

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr

    # ── persistence ────────────────────────────────────────────────────
    def save(self, path: str | Path, **meta) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.meta.update(meta)
        cfg = asdict(self.cfg)
        torch.save({
            "state_dict": self.q.state_dict(),
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "cfg": cfg,
            "meta": self.meta,
        }, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "DQNAgent":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        known = {f.name for f in fields(DQNConfig)}
        cfg_d = {k: v for k, v in dict(ckpt["cfg"]).items() if k in known}   # tolerate old/new configs
        cfg_d["hidden"] = tuple(cfg_d.get("hidden", (128, 128)))
        cfg_d["buffer_size"] = min(cfg_d.get("buffer_size", 1000), 50_000)   # small buffer for inference
        agent = cls(ckpt["obs_dim"], ckpt["n_actions"], DQNConfig(**cfg_d), device)
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.q_target.load_state_dict(ckpt["state_dict"])
        agent.meta = ckpt.get("meta", {})
        agent.steps = int(agent.meta.get("steps", 0))
        return agent
