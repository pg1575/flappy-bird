"""Headless training from the command line.

    python train.py                       # default: 300k steps, saves models/best.pt
    python train.py --steps 1500000 --tensorboard runs/dqn
    python train.py --no-per --save models/no_per.pt       # ablation: uniform replay
    python train.py --no-double --save models/vanilla.pt   # ablation: plain DQN target

Training runs without a window, so it's limited only by your CPU.
Open the game (python main.py → Watch AI) to see the saved model play.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from flappy.ai.agent import DQNAgent, DQNConfig
from flappy.ai.trainer import Trainer, evaluate
from flappy.config import DIFFICULTIES
from flappy.features import OBS_DIM


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=300_000,
                    help="DQN peaks early and can degrade if trained far longer; the best checkpoint is kept")
    ap.add_argument("--save", default="models/best.pt")
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    ap.add_argument("--log", default="runs/train_log.csv")
    ap.add_argument("--tensorboard", default=None, metavar="LOGDIR")
    ap.add_argument("--eval-every", type=int, default=20_000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-end", type=float, default=2e-5, help="learning rate decays linearly to this")
    ap.add_argument("--no-per", action="store_true", help="uniform replay instead of prioritized (ablation)")
    ap.add_argument("--eps-end", type=float, default=0.01, help="final exploration rate")
    ap.add_argument("--snapshots", default=None, metavar="DIR",
                    help="also save a checkpoint at every evaluation (for picking the final model later)")
    ap.add_argument("--threads", type=int, default=1, help="torch threads (1 is fastest for this small net)")
    ap.add_argument("--n-step", type=int, default=3)
    ap.add_argument("--no-double", action="store_true", help="disable Double DQN (ablation)")
    ap.add_argument("--fixed-gap", action="store_true", help="train only on Normal (no domain randomisation)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import random
    random.seed(args.seed)
    torch.set_num_threads(args.threads)

    dqn_cfg = DQNConfig(lr=args.lr, n_step=args.n_step, double=not args.no_double, per=not args.no_per,
                        per_beta_steps=args.steps, eps_end=args.eps_end)
    agent = DQNAgent.load(args.resume) if args.resume else DQNAgent(OBS_DIM, 2, dqn_cfg)
    trainer = Trainer(agent, dqn_cfg=dqn_cfg, save_path=args.save, log_csv=args.log,
                      eval_every=args.eval_every, seed=args.seed, snapshot_dir=args.snapshots,
                      **({"randomize_gap": None, "randomize_speed": None, "randomize_spacing": None,
                          "moving_prob": 0.0} if args.fixed_gap else {}))
    if args.tensorboard:
        ok = trainer.attach_tensorboard(args.tensorboard)
        print("TensorBoard:", args.tensorboard if ok else "not installed (pip install tensorboard)")

    t0 = time.time()
    chunk = 5_000
    done = 0
    try:
        while done < args.steps:
            n = min(chunk, args.steps - done)
            trainer.run(n)
            done += n
            # Linear learning-rate decay gives a steadier final policy.
            agent.set_lr(args.lr + (args.lr_end - args.lr) * done / args.steps)
            st = trainer.stats
            mean = st.mean_scores[-1] if st.mean_scores else 0
            ev = f"{st.evals[-1][1]:.1f}" if st.evals else "-"
            if st.evals and getattr(trainer, "last_eval", None):
                ev += " (" + "/".join(f"{v:.0f}" for v in trainer.last_eval.values()) + ")"
            sps = done / (time.time() - t0)
            print(f"step {done:>8,} | ep {st.episodes:>5} | mean100 {mean:6.1f} | "
                  f"best {st.best_score:4d} | eval N/H/I {ev:>18} | eps {agent.epsilon:.3f} | "
                  f"{sps:,.0f} steps/s", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted. Running a final evaluation…")
    trainer.run_eval()
    trainer.close()

    print("\nFinal evaluation on every difficulty (best checkpoint):")
    best = DQNAgent.load(args.save)
    for name, cfg in DIFFICULTIES.items():
        scores = evaluate(best, cfg, episodes=20, max_score=1000)
        print(f"  {name:<7} mean {np.mean(scores):7.1f}   min {min(scores):4d}   max {max(scores):4d}")
    print(f"\nSaved best model to {args.save}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
