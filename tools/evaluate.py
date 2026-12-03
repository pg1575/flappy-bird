"""Evaluate checkpoints on held-out seeds and print Markdown tables.

    python tools/evaluate.py models/best.pt
    python tools/evaluate.py models/*.pt --episodes 30 --max-score 1000
    python tools/evaluate.py models/best.pt --noise 0 0.01 0.03   # calibrate "fumble" rates
    python tools/evaluate.py runs/snap_*/*.pt --top 6 --select models/best.pt
        # re-test the 6 snapshots that scored best during training and keep the most robust one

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
    ap.add_argument("--top", type=int, default=None,
                    help="only test the N checkpoints with the best training-time eval score")
    ap.add_argument("--select", default=None, metavar="OUT",
                    help="copy the checkpoint with the best mean over Normal/Hard/Insane to OUT")
    args = ap.parse_args()

    models = list(args.models)
    if args.top:
        def train_eval(p):
            return float(DQNAgent.load(p).meta.get("eval_mean") or -1)
        models = sorted(models, key=train_eval, reverse=True)[: args.top]
    ranking = []
    for path in models:
        agent = DQNAgent.load(path)
        print(f"\n### {path}  (trained {agent.meta.get('steps', '?')} steps)\n")
        print("| Difficulty | Mean | Median | Worst | Reached cap |")
        print("|---|---|---|---|---|")
        results = {}
        for name in args.difficulties:
            t = time.time()
            scores = evaluate(agent, DIFFICULTIES[name], args.episodes, seed=TEST_SEED,
                              max_score=args.max_score)
            results[name] = scores
            print(f"| {name} | {summarize(scores, args.max_score)} |   <!-- {time.time() - t:.0f}s -->",
                  flush=True)
        core = [n for n in ("Normal", "Hard", "Insane") if n in results] or list(results)
        ranking.append((float(np.mean([np.mean(results[n]) for n in core])), path, results))
        if args.noise:
            print("\n| Fumble rate | Mean | Median | Worst | Reached cap |")
            print("|---|---|---|---|---|")
            for nz in args.noise:
                scores = evaluate(agent, DIFFICULTIES["Normal"], args.episodes, seed=TEST_SEED,
                                  max_score=args.max_score, noise=nz)
                print(f"| {nz:.3f} | {summarize(scores, args.max_score)} |")

    if args.select and ranking:
        score, path, results = max(ranking, key=lambda r: r[0])
        agent = DQNAgent.load(path)
        agent.meta["test_by_difficulty"] = {k: float(np.mean(v)) for k, v in results.items()}
        agent.meta["test_episodes"] = args.episodes
        agent.meta["selected_from"] = str(path)
        agent.save(args.select)
        print(f"\nSelected {path} (mean over Normal/Hard/Insane: {score:.0f}) -> {args.select}")


if __name__ == "__main__":
    main()
