"""A step-able training loop.

The same Trainer drives both the headless CLI (``python train.py``) and the
in-game Train screen, which calls :meth:`run` for a small number of steps each
frame so the UI stays responsive while it learns.
"""
from __future__ import annotations

import csv
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import DIFFICULTIES, GameConfig
from ..env import FlappyBirdEnv
from ..features import OBS_DIM
from .agent import DQNAgent, DQNConfig


@dataclass
class TrainStats:
    episodes: int = 0
    steps: int = 0
    scores: list[int] = field(default_factory=list)
    mean_scores: list[float] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    epsilons: list[float] = field(default_factory=list)
    evals: list[tuple[int, float]] = field(default_factory=list)   # (step, mean score)
    best_score: int = 0
    best_eval: float = -1.0


def evaluate(agent: DQNAgent, cfg: GameConfig | None = None, episodes: int = 10,
             seed: int = 10_000, max_score: int = 1000, noise: float = 0.0) -> list[int]:
    """Greedy evaluation on fixed seeds, so runs are comparable.

    All episodes run in lock-step with one batched forward pass per step,
    which is several times faster than playing them one after another.
    ``noise`` is the chance of a random action per decision (used to
    calibrate the Human-vs-AI difficulty levels).
    """
    import torch
    envs = [FlappyBirdEnv(cfg, max_score=max_score) for _ in range(episodes)]
    obs = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(envs)])
    done = np.zeros(episodes, dtype=bool)
    scores = [0] * episodes
    rng = np.random.default_rng(seed)
    while not done.all():
        with torch.no_grad():
            acts = agent.q(torch.as_tensor(obs, dtype=torch.float32)).argmax(1).numpy()
        for i, env in enumerate(envs):
            if done[i]:
                continue
            a = int(acts[i])
            if noise and rng.random() < noise:
                a = 1 - a
            o, _, term, trunc, info = env.step(a)
            obs[i] = o
            if term or trunc:
                done[i] = True
                scores[i] = info["score"]
    return scores


class Trainer:
    def __init__(
        self,
        agent: DQNAgent | None = None,
        cfg: GameConfig | None = None,
        dqn_cfg: DQNConfig | None = None,
        randomize_gap: tuple[float, float] | None = (170.0, 255.0),
        randomize_speed: tuple[float, float] | None = (3.5, 4.9),
        randomize_spacing: tuple[int, int] | None = (80, 96),
        moving_prob: float = 0.3,
        train_max_score: int = 200,
        save_path: str | Path | None = "models/best.pt",
        log_csv: str | Path | None = None,
        eval_every: int = 25_000,
        eval_episodes: int = 6,
        eval_max_score: int = 500,
        eval_difficulties: tuple[str, ...] = ("Normal", "Hard", "Insane"),
        seed: int = 0,
        snapshot_dir: str | Path | None = None,
    ):
        self.env = FlappyBirdEnv(cfg, max_score=train_max_score, randomize_gap=randomize_gap,
                                 randomize_speed=randomize_speed, randomize_spacing=randomize_spacing,
                                 moving_prob=moving_prob)
        self.agent = agent or DQNAgent(OBS_DIM, 2, dqn_cfg)
        self.save_path = Path(save_path) if save_path else None
        self.eval_every = eval_every
        self.eval_episodes = eval_episodes
        self.eval_max_score = eval_max_score
        self.eval_difficulties = eval_difficulties
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.cfg = cfg
        self.stats = TrainStats()
        self.recent = deque(maxlen=100)
        self.obs, _ = self.env.reset(seed=seed)
        self.ep_return = 0.0
        self.started = time.time()
        self._csv = None
        if log_csv:
            p = Path(log_csv)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._csv_f = open(p, "w", newline="")
            self._csv = csv.writer(self._csv_f)
            self._csv.writerow(["episode", "step", "score", "mean100", "epsilon", "loss"])
            ep = p.with_name(p.stem + "_eval.csv")
            self._eval_f = open(ep, "w", newline="")
            self._eval_csv = csv.writer(self._eval_f)
            self._eval_csv.writerow(["step", "mean", "min", "max", *[f"mean_{d}" for d in eval_difficulties],
                                     "scores"])
        self.tb = None

    def attach_tensorboard(self, logdir: str) -> bool:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except Exception:
            return False
        self.tb = SummaryWriter(logdir)
        return True

    @property
    def core(self):
        return self.env.core

    def run(self, n_steps: int) -> list[int]:
        """Advance training by ``n_steps`` agent steps. Returns finished episode scores."""
        finished = []
        agent, env = self.agent, self.env
        for _ in range(n_steps):
            a = agent.act(self.obs, explore=True)
            obs2, r, term, trunc, info = env.step(a)
            agent.observe(self.obs, a, r, obs2, term, term or trunc)
            self.obs = obs2
            self.ep_return += r
            self.stats.steps += 1
            if term or trunc:
                finished.append(self._end_episode(info["score"]))
            if self.eval_every and self.stats.steps % self.eval_every == 0:
                self.run_eval()
        return finished

    def _end_episode(self, score: int) -> int:
        st = self.stats
        st.episodes += 1
        st.scores.append(score)
        self.recent.append(score)
        mean = float(np.mean(self.recent))
        st.mean_scores.append(mean)
        st.epsilons.append(self.agent.epsilon)
        loss = self.agent.last_loss
        if loss is not None:
            st.losses.append(loss)
        st.best_score = max(st.best_score, score)
        if self._csv:
            self._csv.writerow([st.episodes, st.steps, score, f"{mean:.3f}",
                                f"{self.agent.epsilon:.4f}", f"{loss or 0:.5f}"])
        if self.tb:
            self.tb.add_scalar("train/score", score, st.steps)
            self.tb.add_scalar("train/mean100", mean, st.steps)
            self.tb.add_scalar("train/epsilon", self.agent.epsilon, st.steps)
            if loss is not None:
                self.tb.add_scalar("train/loss", loss, st.steps)
        self.obs, _ = self.env.reset()
        self.ep_return = 0.0
        return score

    def run_eval(self) -> float:
        """Greedy test games on every evaluation difficulty; the score is the mean of their means."""
        per_diff: dict[str, float] = {}
        scores: list[int] = []
        for name in self.eval_difficulties:
            sc = evaluate(self.agent, DIFFICULTIES[name], self.eval_episodes, max_score=self.eval_max_score)
            per_diff[name] = float(np.mean(sc))
            scores += sc
        mean = float(np.mean(list(per_diff.values())))
        self.last_eval = per_diff
        st = self.stats
        st.evals.append((st.steps, mean))
        if self._csv:
            self._eval_csv.writerow([st.steps, f"{mean:.2f}", min(scores), max(scores),
                                     *[f"{per_diff[d]:.1f}" for d in self.eval_difficulties],
                                     " ".join(map(str, scores))])
            self._eval_f.flush()
            self._csv_f.flush()
        if self.tb:
            self.tb.add_scalar("eval/mean_score", mean, st.steps)
        if self.snapshot_dir:
            self.agent.save(self.snapshot_dir / f"step_{st.steps:07d}.pt", steps=self.agent.steps,
                            episodes=st.episodes, eval_mean=mean, eval_by_difficulty=per_diff)
        if mean > st.best_eval:
            st.best_eval = mean
            if self.save_path:
                self.agent.save(self.save_path, steps=self.agent.steps, episodes=st.episodes,
                                eval_mean=mean, eval_by_difficulty=per_diff)
        return mean

    def close(self) -> None:
        if self._csv:
            self._csv_f.close()
            self._eval_f.close()
        if self.tb:
            self.tb.close()
