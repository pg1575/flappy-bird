# Flappy Bird RL

[![CI](https://github.com/pg1575/flappy-bird/actions/workflows/ci.yml/badge.svg)](https://github.com/pg1575/flappy-bird/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DQN-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

A Flappy Bird game with a **Deep Q-Network agent that learns to play it**. You can play it yourself, watch the AI think in real time, train a new agent from scratch inside the game, and race it on identical pipes.

![The trained agent playing, with its neural network visualised live](docs/watch_ai.gif)

## Features

| | |
|---|---|
| **Play** | The classic game, polished: menus, medals, day/night themes, three bird colours, four difficulties (including moving pipes), particles, screen shake, saved high scores |
| **Watch AI** | A live "brain" panel showing the network's activations, the 10 inputs it sees, **which inputs are driving each decision** (gradient saliency), its Q-values and a timeline of recent flaps. Overlays show its sensors and the two paths it is choosing between. Speeds from 1x to MAX, plus frame-by-frame stepping |
| **Train AI** | Start from a blank agent and watch it learn: live charts (score, loss, test score), exploration rate, replay memory, a plain-English "how it learns" panel and a Turbo mode. Save the result and watch it play |
| **Human vs AI** | Split screen with the **same pipes** on both sides. Three AI levels (Rookie / Pro / Perfect) and a saved win/loss record |
| **Under the hood** | A frame-based engine split from rendering (the engine alone simulates about 1M frames/s), a Gymnasium environment, Double + Dueling DQN with n-step returns and Prioritized Replay, a training CLI with CSV/TensorBoard logs, 51 tests and CI |

| Menu | Play |
|---|---|
| ![Menu](docs/menu.png) | ![Play](docs/play.png) |
| **Train AI** (real in-game training run) | **Human vs AI** |
| ![Train](docs/train.png) | ![Versus](docs/versus.png) |

## Quick start

```bash
git clone https://github.com/pg1575/flappy-bird.git
cd flappy-bird
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU PyTorch is plenty
pip install -r requirements.txt
python main.py
```

Jump straight to a screen with `python main.py --mode watch` (or `play`, `train`, `versus`, `settings`).
The window scales to fit any screen, and **F11** toggles fullscreen.

### Controls

| Key | Action |
|---|---|
| `Space` / click / `↑` | Flap |
| `P` / `Esc` | Pause / back |
| `D` | Change difficulty (on the Get Ready screen and in Watch AI) |
| `1`–`5` | Watch AI speed (1x, 2x, 5x, 20x, MAX) · Train AI mode (Watch, Fast, Turbo) |
| `S` `T` `H` | Watch AI overlays: sensors, predicted paths, hitboxes |
| `.` | Step one decision while Watch AI is paused |
| `L` | Switch model (Watch AI) or AI level (Human vs AI countdown) |
| `M` · `F11` · `F3` | Mute · fullscreen · FPS counter |

## Train your own agent

```bash
python train.py --snapshots runs/snap               # 300k steps (~10 min on a laptop CPU)
python train.py --tensorboard runs/tb             # also log to TensorBoard
python train.py --no-per --save models/uniform.pt # ablation: uniform replay
python train.py --no-double --save models/dqn.pt  # ablation: plain DQN targets
```

Training runs headless, so it's limited only by your CPU. Every 20k steps the agent plays test games on fixed seeds (Normal, Hard and Insane) with exploration turned off. The best checkpoint goes to `models/best.pt`, and `--snapshots` keeps all of them. DQN tends to peak and then get worse if you keep training (see [Experiments](#experiments)), so the last step is picking the most robust snapshot on **held-out** seeds:

```bash
python tools/evaluate.py runs/snap/*.pt --top 6 --select models/best.pt
```

Logs go to `runs/*.csv`, and `python tools/make_media.py curves` plots them.

Any `.pt` file in `models/` shows up in **Watch AI** (press `L` to switch).

## How it works

```mermaid
flowchart LR
    E[Game engine<br/>frame-based, headless] -- 10 normalised inputs --> A[Agent<br/>ε-greedy]
    A -- flap / glide --> E
    E -- reward --> R[(Prioritized<br/>replay memory)]
    A -- transition --> R
    R -- batch of 256 --> U[Double DQN update<br/>3-step returns, Huber loss]
    U --> Q[Online Dueling Q-network]
    Q -. copied every 2.5k steps .-> T[Target network]
    T --> U
    Q --> A
```

**The engine** (`flappy/core.py`) is a deterministic simulation with no pygame in it. Pipes spawn on a frame counter, not a wall-clock timer, so the same code runs at 60 FPS for a human and at around a million frames per second for training.

**What the agent sees** (`flappy/features.py`): 10 numbers, all scaled to roughly [-1, 1]:

| Input | Meaning |
|---|---|
| Bird height, bird velocity | Where the bird is and where it's going |
| Pipe 1 distance, gap offset, gap size | The next opening, relative to the bird |
| Pipe 2 distance, gap offset, gap size | The one after it, so it can plan ahead |
| Pipe 1 gap drift | How fast the opening is moving (Insane mode) |
| Pipe speed | How fast the world scrolls; without it the agent's timing is off on Hard |

**Rewards:** +0.1 per frame alive, +1 per pipe passed, −1 for crashing.

**The learning algorithm** (`flappy/ai/`):
- **Double DQN.** The online network picks the next action and the target network scores it, which removes Q-learning's tendency to over-estimate.
- **Dueling network.** It learns *how good the situation is* separately from *how much better flapping is than gliding*. Most of the time the two actions are nearly equal, and this split helps it learn the moments that matter.
- **3-step returns.** Rewards propagate back faster than with 1-step targets.
- **Prioritized Experience Replay.** Surprising transitions (mostly crashes) are replayed more often. It uses a vectorised sum-tree, so sampling a batch stays O(log n).
- **Target network, Huber loss, gradient clipping and learning-rate decay** for stable training.
- **Exploration:** ε decays from 100% to a 1% floor over 100k steps. Random moves flap only 12% of the time, so random play doesn't pin the bird to the ceiling.
- **Domain randomisation:** every training episode draws a new world: gap 170–255 px, pipe speed 3.5–4.9 px/frame, spacing 80–96 frames, and moving pipes 30% of the time. One agent then handles all four difficulties.

## Results

![Training curves](docs/training_curves.png)

### Experiments

The first three runs (9 inputs, randomised gaps only) taught three lessons that shaped the final recipe:

![Experiments](docs/experiments_v1_features.png)

1. **DQN peaks, then forgets.** Every run reached the 1000-pipe test cap by 75k–175k steps and then got *worse* with more training. Uniform replay (B) collapsed from 1000 to 14. Once the agent rarely crashes, its memory fills with easy flying and it forgets what danger looks like. Hence the snapshots, selection on held-out seeds, and a shorter default run.
2. **Prioritized replay delays the collapse.** PER (A) keeps replaying the rare crashes, and it degraded much more slowly than uniform replay (B), though it learned more slowly at the start.
3. **Perfect on Normal isn't the same as good everywhere.** The best 9-input agent cleared 30/30 held-out Normal games at the cap, yet averaged only 113–460 on Hard and 22–51 on Insane. The faster pipes on Hard broke its timing because it couldn't *see* the speed. Adding pipe speed as an input and randomising speed, spacing and moving pipes during training fixed it.

**Final model** (`models/best.pt`): seed 1 at 200k training steps, chosen from the snapshots of two seeds on held-out seeds. Tested on 20 unseen seeds per difficulty, capped at 1000 pipes:

| Difficulty | Mean | Median | Worst | Games reaching 1000 |
|---|---|---|---|---|
| Easy | 1000 | 1000 | 1000 | 100% |
| Normal | 1000 | 1000 | 1000 | 100% |
| Hard | 848 | 1000 | 137 | 75% |
| Insane | 37 | 40 | 7 | 0% |

Insane (moving pipes, plus gaps that shrink as you score) is still hard for it, and it's the next target (see the roadmap). The Human vs AI levels were calibrated the same way (`--noise`): *Rookie* fumbles 0.8% of its decisions and averages about 9 pipes, *Pro* fumbles 0.25% and averages about 30, and *Perfect* never fumbles.

## What changed from v1

The original college version lives in [`legacy/`](legacy/). Rewriting it surfaced several bugs that stopped the old agent from learning:

| v1 problem | v2 fix |
|---|---|
| `self.reward` was never reset between steps, so every step returned the *running total* for the game and the agent couldn't tell good actions from bad ones | Per-step rewards |
| The score went up by 0.01 every frame, so the "+20 for passing a pipe" bonus fired on a timer and the gap-passing check almost never ran | A pipe scores once, when the bird actually clears it |
| Pipes spawned on a 1.2 s real-time timer, so training was stuck at real-time speed and needed a window open | Frame-based engine split from rendering; training runs headless and fast |
| No target network, learning rate 0.01, raw pixel inputs and the ever-growing score in the state | Target network, Double + Dueling DQN, lr 1e-4 → 2e-5, normalised inputs |
| The exploration rate dropped to about 0.5% after 200 games through hard-to-follow logic | Smooth ε decay over 100k steps |
| Two different floor heights (800 and 900) in the death checks | One config file shared by the engine, renderer and environment |
| `04B_19.ttf` vs `04B_19.TTF`: crashed on Linux and macOS | Correct filename |
| Training plots needed IPython and a separate matplotlib window | Live charts inside the game, plus CSV/TensorBoard logs |

## Project structure

```
flappy/
  config.py        world size, physics, difficulty presets, medals
  core.py          the game engine (pure Python, deterministic, no pygame)
  features.py      the 10 inputs the agent sees
  env.py           Gymnasium environment
  ai/
    network.py     Dueling Q-network
    agent.py       Double DQN, n-step returns, prioritized replay (sum-tree)
    trainer.py     step-able training loop + batched evaluation
  ui/
    app.py         window, scaling, settings, scene switching
    gameview.py    a game plus effects (particles, shake, flash, death fall)
    renderer.py    draws the world and the AI overlays
    brain.py       the live neural-network visualiser
    charts.py, widgets.py, digits.py, effects.py, assets.py
    scenes/        menu, play, watch, train, versus, settings
train.py           headless training CLI
main.py            launch the game
tools/
  evaluate.py      held-out evaluation, snapshot selection, AI-level calibration
  make_media.py    regenerate screenshots, GIF and training curves
tests/             51 tests (engine, env, agent, every UI screen)
legacy/            the original v1 code and model
```

## Tests

```bash
pytest
```

The tests cover physics, scoring and collisions; Gymnasium API compliance (`check_env`); n-step returns; the sum-tree against brute force; that the agent learns a simple bandit with and without PER; save/load; batched evaluation; and every UI screen running headless (play, pause, game over, versus, settings saving, canvas scaling). CI runs them on Python 3.10 and 3.12.

## Roadmap

- **Master Insane mode:** a curriculum over moving-pipe speed and gap shrinking, or a recurrent/frame-stacked network that tracks how the gap is moving
- **Web version:** export the network to ONNX and run it in the browser, so anyone can watch it from a link
- **More algorithms:** compare against PPO (Stable-Baselines3 plugs straight into the Gymnasium environment) and NEAT
- **Learning from pixels:** a CNN on raw frames instead of hand-picked features

## Credits

- Sprites and sound effects are from the original *Flappy Bird* by Dong Nguyen (.GEARS), as used in countless educational clones. They are not covered by this project's license.
- Font: *04B_19* by Yuji Oshimoto.

## License

The code is MIT licensed.
