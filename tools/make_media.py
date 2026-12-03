"""Regenerate the README media: screenshots, the demo GIF and training curves.

    python tools/make_media.py all
    python tools/make_media.py screens | train | gif | curves

Everything is rendered headlessly from the real game, so the images always
match the code.
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ["FLAPPY_SAVE"] = str(Path(tempfile.gettempdir()) / "flappy_media_save.json")
DOCS = ROOT / "docs"


def key(k):
    import pygame
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="", scancode=0)


def pilot_flap(core) -> bool:
    """A decent scripted human, so screenshots look like real play."""
    p = core.upcoming_pipes(1)[0]
    return core.bird_y + core.bird_vy * 3 > p.bottom - 34


def make_app(start="menu"):
    import random
    random.seed(3)
    from flappy.ui.app import App
    app = App(start=start, headless=True)
    app.settings.update({"theme": "Day", "bird": "Yellow", "highscores": {"Easy": 64, "Normal": 37, "Hard": 21,
                         "Insane": 9}, "versus": {"you": 3, "ai": 11}, "games_played": 58})
    return app


def save(app, name):
    import pygame
    DOCS.mkdir(exist_ok=True)
    path = DOCS / f"{name}.png"
    pygame.image.save(app.canvas, str(path))
    print("wrote", path.relative_to(ROOT))


def screens():
    import pygame
    app = make_app()
    for _ in range(150):
        app.frame([])
    save(app, "menu")

    app.goto("play")
    for _ in range(20):
        app.frame([])
    app.frame([key(pygame.K_SPACE)])
    for _ in range(1400):
        c = app.scene.view.core
        app.frame([key(pygame.K_SPACE)] if (c.frame % 2 == 0 and pilot_flap(c)) else [])
        if c.score >= 12 and c.upcoming_pipes(1)[0].x < 330:
            break
    save(app, "play")

    app.goto("watch")
    for _ in range(330):
        app.frame([])
    save(app, "watch")

    app.goto("versus")
    for _ in range(200):
        app.frame([])
    for _ in range(900):
        c = app.scene.you.core
        app.frame([key(pygame.K_SPACE)] if (c.frame % 2 == 0 and pilot_flap(c)) else [])
        if c.score >= 6 and c.upcoming_pipes(1)[0].x < 330:
            break
    save(app, "versus")

    app.goto("settings")
    for _ in range(60):
        app.frame([])
    save(app, "settings")


def train_screen():
    """A real in-game training run: Turbo for a while, then a frame in Watch mode."""
    app = make_app("train")
    sc = app.scene
    sc.mode_seg.set(2)
    target = int(os.environ.get("MEDIA_TRAIN_STEPS", 90_000))
    while sc.trainer.stats.steps < target:
        app.frame([])
    sc._start_eval()
    while sc.eval_job is not None:
        app.frame([])
    sc.mode_seg.set(0)
    for _ in range(90):
        app.frame([])
    save(app, "train")


def gif(seconds: float = 7.0, fps: int = 20, width: int = 640):
    import pygame
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed to build the GIF")
    app = make_app("watch")
    for _ in range(30):
        app.frame([])
    tmp = Path(tempfile.mkdtemp())
    step = 60 // fps
    n = int(seconds * 60)
    for i in range(n):
        app.frame([])
        if i % step == 0:
            pygame.image.save(app.canvas, str(tmp / f"f{i // step:04d}.png"))
    out = DOCS / "watch_ai.gif"
    vf = (f"scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];"
          f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "f%04d.png"),
                    "-vf", vf, "-loop", "0", str(out)], check=True)
    shutil.rmtree(tmp)
    print("wrote", out.relative_to(ROOT), f"({out.stat().st_size / 1e6:.1f} MB)")


def curves(runs=(("final_s0", "seed 0"), ("final_s1", "seed 1")),
           test_label="mean of Normal, Hard and Insane (capped at 500)", out_name="training_curves.png"):
    import matplotlib
    import numpy as np
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=120)
    colors = ["#f5a623", "#4a90d9", "#7ed321", "#d0021b"]
    found = False
    for (name, label), col in zip(runs, colors):
        log = ROOT / "runs" / f"{name}.csv"
        ev = ROOT / "runs" / f"{name}_eval.csv"
        if not log.exists():
            continue
        found = True
        steps, score = [], []
        with open(log) as f:
            for row in csv.DictReader(f):
                steps.append(int(row["step"]) / 1000)
                score.append(float(row["score"]))
        steps, score = np.asarray(steps), np.asarray(score)
        ax1.scatter(steps, score, s=4, color=col, alpha=0.18, linewidths=0)
        k = 25
        if len(score) >= k:
            roll = np.convolve(score, np.ones(k) / k, mode="valid")
            ax1.plot(steps[k - 1:], roll, color=col, label=label, lw=1.8)
        if ev.exists():
            es, em, lo, hi = [], [], [], []
            with open(ev) as f:
                for row in csv.DictReader(f):
                    es.append(int(row["step"]) / 1000)
                    em.append(float(row["mean"]))
                    lo.append(float(row["min"]))
                    hi.append(float(row["max"]))
            ax2.plot(es, em, "o-", color=col, label=label, lw=1.8, ms=4)
            ax2.fill_between(es, lo, hi, color=col, alpha=0.12)
    if not found:
        print("no runs/*.csv logs found; train first")
        return
    ax1.set(title="Training episodes (dots) and 25-episode average\n(random worlds, capped at 200)",
            xlabel="training steps (thousands)", ylabel="pipes passed")
    ax2.set(title=f"Test: greedy play on fixed seeds\n{test_label}", xlabel="training steps (thousands)",
            ylabel="pipes passed")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.tight_layout()
    out = DOCS / out_name
    fig.savefig(out)
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    import torch
    torch.set_num_threads(1)
    if what in ("screens", "all"):
        screens()
    if what in ("train", "all"):
        train_screen()
    if what in ("gif", "all"):
        gif()
    if what in ("curves", "all"):
        curves()
