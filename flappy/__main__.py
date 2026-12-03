"""Launch the game: ``python -m flappy`` (or ``python main.py``).

    python -m flappy               # main menu
    python -m flappy --mode watch  # jump straight to: play | watch | train | versus | settings
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description="Flappy Bird RL")
    ap.add_argument("--mode", default="menu", choices=["menu", "play", "watch", "train", "versus", "settings"])
    args = ap.parse_args()
    from .ui.app import App
    App(start=args.mode).run()


if __name__ == "__main__":
    main()
