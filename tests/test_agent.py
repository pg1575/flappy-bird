"""Agent tests: replay buffers, n-step returns, learning, save/load."""
import numpy as np
import pytest
import torch

from flappy.ai.agent import DQNAgent, DQNConfig, PrioritizedReplayBuffer, SumTree
from flappy.ai.network import DuelingQNet
from flappy.ai.trainer import Trainer, evaluate
from flappy.features import OBS_DIM


def test_sumtree_matches_brute_force():
    rng = np.random.default_rng(0)
    t = SumTree(1000)
    p = rng.random(1000)
    for i, v in enumerate(p):
        t.set_one(i, v)
    idx = rng.choice(1000, 300, replace=False)
    p[idx] = rng.random(300)
    t.set_many(idx, p[idx])
    assert t.total == pytest.approx(p.sum())
    vals = rng.random(5000) * p.sum()
    assert np.array_equal(t.find(vals), np.searchsorted(np.cumsum(p), vals, side="left"))


def test_per_samples_high_priority_more_often():
    buf = PrioritizedReplayBuffer(1000, 2, alpha=1.0)
    for _ in range(1000):
        buf.add(np.zeros(2), 0, 0.0, np.zeros(2), 0.0, 1.0)
    pri = np.full(1000, 0.01)
    pri[7] = 50.0
    buf.update_priorities(np.arange(1000), pri)
    counts = np.zeros(1000)
    for _ in range(50):
        *_, j, w = buf.sample(64, beta=0.5)
        np.add.at(counts, j, 1)
        assert w.max() == pytest.approx(1.0)
    assert counts[7] > counts.sum() * 0.5


def test_nstep_returns():
    cfg = DQNConfig(n_step=3, gamma=0.5, learning_starts=10**9, per=False, buffer_size=100)
    ag = DQNAgent(2, 2, cfg)
    o = np.zeros(2, np.float32)
    rewards = [1.0, 2.0, 4.0, 8.0]
    for i, r in enumerate(rewards):
        last = i == len(rewards) - 1
        ag.observe(o + i, 0, r, o + i + 1, terminated=last, episode_end=last)
    b = ag.buffer
    assert len(b) == 4
    # first transition: 1 + .5*2 + .25*4 = 3, bootstraps from state 3 with gamma^3
    assert b.rew[0] == pytest.approx(3.0)
    assert b.disc[0] == pytest.approx(0.125)
    assert b.done[0] == 0.0
    assert np.array_equal(b.next_obs[0], o + 3)
    # last transition is terminal
    assert b.rew[3] == pytest.approx(8.0) and b.done[3] == 1.0


def test_dueling_head_is_mean_centred():
    net = DuelingQNet(OBS_DIM, 2)
    x = torch.randn(16, OBS_DIM)
    q = net(x)
    v = net.value(net.body(x))
    assert torch.allclose(q.mean(1, keepdim=True), v, atol=1e-5)


@pytest.mark.parametrize("per", [True, False])
def test_learning_reduces_loss_on_a_bandit(per):
    """One-step bandit: action 1 pays +1, action 0 pays -1. The agent must learn to prefer action 1."""
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = DQNConfig(n_step=1, gamma=0.0, learning_starts=64, batch_size=64, train_every=1, per=per,
                    buffer_size=2000, lr=3e-3)
    ag = DQNAgent(OBS_DIM, 2, cfg)
    rng = np.random.default_rng(0)
    for _ in range(600):
        o = rng.normal(size=OBS_DIM).astype(np.float32)
        a = int(rng.integers(0, 2))
        ag.observe(o, a, 1.0 if a == 1 else -1.0, o, terminated=True, episode_end=True)
    test = rng.normal(size=(50, OBS_DIM)).astype(np.float32)
    acts = [ag.act(o, explore=False) for o in test]
    assert np.mean(acts) > 0.95
    assert ag.last_loss < 0.2


def test_save_load_roundtrip(tmp_path):
    ag = DQNAgent(OBS_DIM, 2, DQNConfig(buffer_size=100))
    path = tmp_path / "m.pt"
    ag.save(path, steps=123, eval_mean=4.5)
    ag2 = DQNAgent.load(path)
    x = np.random.randn(OBS_DIM).astype(np.float32)
    assert np.allclose(ag.q_values(x), ag2.q_values(x))
    assert ag2.meta["eval_mean"] == 4.5 and ag2.steps == 123


def test_trainer_runs_and_evaluates(tmp_path):
    cfg = DQNConfig(learning_starts=200, buffer_size=5000, batch_size=32)
    tr = Trainer(dqn_cfg=cfg, save_path=tmp_path / "best.pt", log_csv=tmp_path / "log.csv", eval_every=0)
    tr.run(1500)
    assert tr.stats.episodes > 0
    mean = tr.run_eval()
    assert mean >= 0 and (tmp_path / "best.pt").exists()
    tr.close()
    assert (tmp_path / "log.csv").read_text().count("\n") > 1


def test_batched_evaluate_is_deterministic():
    ag = DQNAgent(OBS_DIM, 2, DQNConfig(buffer_size=100))
    assert evaluate(ag, episodes=3, max_score=5) == evaluate(ag, episodes=3, max_score=5)
