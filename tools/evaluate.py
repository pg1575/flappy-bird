"""Evaluate checkpoints on held-out seeds and print Markdown tables.

    python tools/evaluate.py models/best.pt
    python tools/evaluate.py models/*.pt --episodes 30 --max-score 1000
    python tools/evaluate.py models/best.pt --noise 0 0.01 0.03   # calibrate "fumble" rates

Test seeds start at 50,000, well away from the seeds used to pick checkpoints
during training (10,000+), so these numbers are honest held-out results.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flappy.ai.agent import DQNAgent  # noqa: E402
from flappy.ai.trainer import evaluate  # noqa: E402
from flappy.config import DIFFICULTIES  # noqa: E402

TEST_SEED = 50_000


def summarize(scores: list[int], cap: int) -> str:
    s = np.asarray(scores)
    return (f"{s.mean():.0f} | {np.median(s):.0f} | {s.min()} | "
            f"{(s >= cap).mean() * 100:.0f}%")


def main() -> None:
    import torch
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-score", type=int, default=1000)
    ap.add_argument("--difficulties", nargs="*", default=list(DIFFICULTIES))
    ap.add_argument("--noise", type=float, nargs="*", default=None,
                    help="also test with random 'fumbles' at these rates (Normal difficulty)")
    args = ap.parse_args()

    for path in args.models:
        agent = DQNAgent.load(path)
        print(f"\n### {path}  (trained {agent.meta.get('steps', '?')} steps)\n")
        print("| Difficulty | Mean | Median | Worst | Reached cap |")
        print("|---|---|---|---|---|")
        for name in args.difficulties:
            t = time.time()
            scores = evaluate(agent, DIFFICULTIES[name], args.episodes, seed=TEST_SEED,
                              max_score=args.max_score)
            print(f"| {name} | {summarize(scores, args.max_score)} |   <!-- {time.time() - t:.0f}s -->")
        if args.noise:
            print("\n| Fumble rate | Mean | Median | Worst | Reached cap |")
            print("|---|---|---|---|---|")
            for nz in args.noise:
                scores = evaluate(agent, DIFFICULTIES["Normal"], args.episodes, seed=TEST_SEED,
                                  max_score=args.max_score, noise=nz)
                print(f"| {nz:.3f} | {summarize(scores, args.max_score)} |")


if __name__ == "__main__":
    main()
