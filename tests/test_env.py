"""Gymnasium environment tests."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from flappy.env import REWARD_ALIVE, REWARD_DEATH, REWARD_PIPE, FlappyBirdEnv
from flappy.features import FEATURE_NAMES, OBS_DIM


def test_passes_gymnasium_checker():
    check_env(FlappyBirdEnv(), skip_render_check=True)


def test_observation_shape_and_range():
    env = FlappyBirdEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) == (len(FEATURE_NAMES),)
    assert obs.dtype == np.float32
    rng = np.random.default_rng(0)
    for _ in range(2000):
        obs, r, term, trunc, info = env.step(int(rng.random() < 0.15))
        assert env.observation_space.contains(obs)
        if term or trunc:
            obs, _ = env.reset()


def test_alive_reward_and_death_penalty():
    env = FlappyBirdEnv(frame_skip=2)
    env.reset(seed=0)
    obs, r, term, trunc, info = env.step(0)
    assert r == pytest.approx(2 * REWARD_ALIVE)
    total_steps = 0
    while not term:
        obs, r, term, trunc, info = env.step(0)   # never flap: falls to the floor
        total_steps += 1
        assert total_steps < 200
    assert r == REWARD_DEATH


def test_pipe_reward():
    env = FlappyBirdEnv(frame_skip=1)
    env.reset(seed=1)
    core = env.core
    got_pipe_reward = False
    for _ in range(3000):
        p = core.upcoming_pipes(1)[0]
        a = int(core.bird_y + core.bird_vy * 3 > p.bottom - 32)
        before = core.score
        _, r, term, trunc, _ = env.step(a)
        assert not term
        if core.score > before:
            assert r == pytest.approx(REWARD_ALIVE + REWARD_PIPE)
            got_pipe_reward = True
            break
    assert got_pipe_reward


def test_truncates_at_max_score():
    env = FlappyBirdEnv(frame_skip=1, max_score=2)
    env.reset(seed=1)
    core = env.core
    for _ in range(5000):
        p = core.upcoming_pipes(1)[0]
        _, _, term, trunc, info = env.step(int(core.bird_y + core.bird_vy * 3 > p.bottom - 32))
        assert not term
        if trunc:
            assert info["score"] == 2
            return
    pytest.fail("never truncated")


def test_seeded_resets_are_reproducible():
    env = FlappyBirdEnv()
    a, _ = env.reset(seed=123)
    b, _ = env.reset(seed=123)
    assert np.array_equal(a, b)


def test_randomized_gap_and_moving_pipes():
    env = FlappyBirdEnv(randomize_gap=(170, 260), moving_prob=1.0)
    gaps = set()
    for s in range(10):
        env.reset(seed=s)
        assert env.core.cfg.moving_pipes
        gaps.add(round(env.core.cfg.gap_size))
    assert len(gaps) > 3
