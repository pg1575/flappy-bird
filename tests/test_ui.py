"""Headless UI tests: every screen runs, and the main flows work end to end."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from flappy.ui import app as app_module

HAS_MODEL = any(app_module.MODELS_DIR.glob("*.pt"))


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="", scancode=0)


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "SAVE_FILE", tmp_path / "save.json")
    a = app_module.App(start="menu", headless=True)
    yield a


def run(app, n, events=None):
    for i in range(n):
        app.frame((events or {}).get(i, []))


@pytest.mark.parametrize("scene", ["menu", "play", "watch", "train", "versus", "settings"])
def test_every_scene_runs(app, scene):
    app.goto(scene)
    run(app, 40)
    assert app.canvas.get_size() == (app_module.CANVAS_W, app_module.CANVAS_H)


def test_play_flow_records_score(app):
    app.goto("play")
    sc = app.scene
    assert sc.state == "ready"
    run(app, 1, {0: [key(pygame.K_SPACE)]})
    assert sc.state == "playing"
    for _ in range(600):
        app.frame([])
        if sc.state == "over":
            break
    assert sc.state == "over"
    assert app.settings["games_played"] == 1
    assert app_module.SAVE_FILE.exists()
    # retry
    run(app, 40)
    run(app, 1, {0: [key(pygame.K_SPACE)]})
    assert app.scene.state == "ready"


def test_pause_freezes_the_game(app):
    app.goto("play")
    run(app, 1, {0: [key(pygame.K_SPACE)]})
    run(app, 1, {0: [key(pygame.K_p)]})
    assert app.scene.state == "paused"
    frame = app.scene.view.core.frame
    run(app, 30)
    assert app.scene.view.core.frame == frame


def test_difficulty_hotkey(app):
    app.goto("play")
    before = app.settings["difficulty"]
    run(app, 1, {0: [key(pygame.K_d)]})
    assert app.settings["difficulty"] != before


@pytest.mark.skipif(not HAS_MODEL, reason="no trained model in models/")
def test_watch_ai_scores(app):
    app.goto("watch")
    app.scene.speed.set(4)      # MAX speed
    run(app, 60)
    assert app.scene.best > 0 or app.scene.view.core.score > 0


@pytest.mark.skipif(not HAS_MODEL, reason="no trained model in models/")
def test_versus_flow(app):
    app.goto("versus")
    sc = app.scene
    assert sc.state == "countdown"
    for _ in range(1200):
        app.frame([])          # the human never flaps
        if sc.state == "over":
            break
    assert sc.state == "over"
    assert sc.result in ("ai", "draw", "you")
    rec = app.settings["versus"]
    assert rec["you"] + rec["ai"] >= (0 if sc.result == "draw" else 1)


def test_train_scene_learns_steps(app):
    app.goto("train")
    app.scene.mode_seg.set(1)
    run(app, 20)
    assert app.scene.trainer.stats.steps > 20


def test_settings_persist(app, tmp_path):
    app.goto("settings")
    diff_sel = app.scene.widgets[0]
    diff_sel._move(1)
    assert app.settings["difficulty"] == "Hard"
    assert '"Hard"' in app_module.SAVE_FILE.read_text()


def test_canvas_mapping(app):
    app._view = pygame.Rect(100, 50, app_module.CANVAS_W // 2, app_module.CANVAS_H // 2)
    assert app.to_canvas((100 + app_module.CANVAS_W // 4, 50 + app_module.CANVAS_H // 4)) == (
        app_module.CANVAS_W // 2, app_module.CANVAS_H // 2)


def test_bitmap_digits():
    from flappy.ui.digits import render_number
    pygame.display.init()
    s = render_number("42", 4, outline=2, shade=False)
    assert s.get_size() == (2 * 5 * 4 + 4 + 4, 7 * 4 + 4)


def test_env_rgb_render():
    from flappy.env import FlappyBirdEnv
    env = FlappyBirdEnv(render_mode="rgb_array")
    env.reset(seed=0)
    img = env.render()
    assert img.shape == (900, 576, 3) and img.dtype == np.uint8
