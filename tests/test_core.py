"""Game-logic tests: physics, scoring, collisions, determinism."""
import pytest

from flappy import config as C
from flappy.config import DIFFICULTIES, GameConfig, medal_for
from flappy.core import FlappyCore, Pipe


def test_same_seed_same_world():
    a, b = FlappyCore(seed=42), FlappyCore(seed=42)
    for i in range(600):
        flap = i % 17 == 0
        a.step(flap)
        b.step(flap)
    assert a.snapshot() == b.snapshot()


def test_different_seeds_differ():
    a, b = FlappyCore(seed=1), FlappyCore(seed=2)
    assert a.pipes[0].gap_y != b.pipes[0].gap_y


def test_flap_sets_upward_velocity_and_gravity_pulls_down():
    c = FlappyCore(seed=0)
    y0 = c.bird_y
    info = c.step(flap=True)
    assert info.flapped
    assert c.bird_vy == pytest.approx(c.cfg.flap_velocity + c.cfg.gravity)
    assert c.bird_y < y0
    for _ in range(40):
        c.step(False)
    assert c.bird_vy > 0     # falling again


def test_fall_speed_is_capped():
    c = FlappyCore(GameConfig(), seed=0)
    c.pipes.clear()
    for _ in range(25):
        c.step(False)
        assert c.bird_vy <= c.cfg.max_fall_speed


def test_floor_kills():
    c = FlappyCore(seed=0)
    c.pipes.clear()
    c._spawn_timer = -10_000          # no new pipes
    died = None
    for _ in range(200):
        info = c.step(False)
        if info.died:
            died = info
            break
    assert died is not None and died.death_cause == "floor"
    assert not c.alive


def test_ceiling_clamps_instead_of_killing():
    c = FlappyCore(seed=0)
    c.pipes.clear()
    c._spawn_timer = -10_000
    for _ in range(80):
        c.step(True)
        assert c.alive
        assert c.bird_y >= C.HITBOX_H / 2


def test_pipe_collision_kills():
    c = FlappyCore(seed=0)
    c.pipes = [Pipe(x=C.BIRD_X + 10, gap_y=150.0, gap=150.0)]   # bird sits far below the gap
    c.bird_y = 500.0
    info = c.step(False)
    assert info.died and info.death_cause == "pipe"


def test_flying_through_the_gap_scores_exactly_once():
    c = FlappyCore(seed=0)
    c._spawn_timer = -10_000
    p = Pipe(x=C.BIRD_X + 150, gap_y=400.0, gap=400.0)
    c.pipes = [p]
    c.bird_y, c.bird_vy = 400.0, 0.0
    scored = 0
    for _ in range(150):
        # simple controller to hover around the gap centre
        info = c.step(c.bird_y > 410 and c.bird_vy >= 0)
        assert c.alive
        scored += info.scored
    assert scored == 1 and c.score == 1 and p.passed


@pytest.mark.parametrize("name", list(DIFFICULTIES))
def test_gaps_stay_on_screen(name):
    cfg = DIFFICULTIES[name]
    c = FlappyCore(cfg, seed=7)
    for _ in range(300):
        c._spawn_pipe(x=0)
    for p in c.pipes:
        assert p.top >= cfg.gap_margin - 1e-6
        assert p.bottom <= C.FLOOR_Y - cfg.gap_margin + 1e-6


@pytest.mark.parametrize("name", list(DIFFICULTIES))
def test_every_difficulty_is_beatable(name):
    """A simple scripted pilot clears plenty of pipes on every difficulty, so no level is impossible."""
    scores = []
    for seed in range(3):
        c = FlappyCore(DIFFICULTIES[name], seed=seed)
        while c.alive and c.score < 50:
            p = c.upcoming_pipes(1)[0]
            c.step(c.bird_y + c.bird_vy * 3 > p.bottom - 32)
        scores.append(c.score)
    assert max(scores) >= 50


def test_moving_pipes_move():
    c = FlappyCore(DIFFICULTIES["Insane"], seed=3)
    y0 = c.pipes[0].gap_y
    for _ in range(30):
        c.step(c.frame % 12 == 0)
    assert c.pipes[0].gap_y != y0
    assert c.pipes[0].vy != 0


def test_ramp_shrinks_gap():
    cfg = GameConfig(ramp=True, gap_size=220, ramp_min_gap=170)
    c = FlappyCore(cfg, seed=0)
    assert c.current_gap() == 220
    c.score = 40
    assert c.current_gap() == pytest.approx(170)


def test_medals():
    assert medal_for(0) is None
    assert medal_for(10) == "bronze"
    assert medal_for(25) == "silver"
    assert medal_for(30) == "gold"
    assert medal_for(99) == "platinum"
