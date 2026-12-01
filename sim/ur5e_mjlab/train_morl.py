"""Fixed-weight multi-head MORL training (README §27, step 2).

Trains one policy against a fixed preference vector `w` over the three
objectives `(success, energy, smooth)`. The actor is 24-D (no λ yet); the
critic has three heads. Start from a BC actor so λ=(1,0,0) is well behaved.

Run from `sim/ur5e_mjlab/`:

    uv run --with mjlab python train_morl.py --fixed-lambda 1 0 0 \
        --bc-checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0.pt \
        --iterations 100 --num-envs 8 --device cpu

    uv run --with mjlab python train_morl.py --fixed-lambda 0.6 0.2 0.2 \
        --bc-checkpoint ... --iterations 100 --num-envs 2048 --device cuda:0
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from morl import (
  MoVecEnvWrapper,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument(
    "--fixed-lambda",
    nargs=3,
    type=float,
    default=[1.0 / 3.0] * 3,
    metavar=("W_SUCCESS", "W_ENERGY", "W_SMOOTH"),
    help="Fixed preference vector; normalised to sum to 1.",
  )
  ap.add_argument("--iterations", type=int, default=100)
  ap.add_argument("--num-envs", type=int, default=8)
  ap.add_argument("--steps-per-env", type=int, default=24)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--init-std", type=float, default=0.05)
  ap.add_argument("--entropy-coef", type=float, default=0.0)
  ap.add_argument("--learning-rate", type=float, default=3e-4)
  ap.add_argument("--num-learning-epochs", type=int, default=5)
  ap.add_argument("--num-mini-batches", type=int, default=4)
  ap.add_argument(
    "--bc-checkpoint",
    type=Path,
    default=None,
    help="Optional BC checkpoint; loads the actor only (24-D input).",
  )
  ap.add_argument("--experiment-name", default="ur5e_morl")
  ap.add_argument("--run-name", default=None)
  ap.add_argument(
    "--log-root", type=Path, default=Path.home() / "log" / "rsl_rl"
  )
  args = ap.parse_args()

  weights = torch.tensor(args.fixed_lambda, dtype=torch.float32)
  if (weights < 0).any() or weights.sum() <= 0:
    raise SystemExit("--fixed-lambda must be non-negative and sum to > 0")
  weights = weights / weights.sum()
  run_name = args.run_name or "w_" + "_".join(f"{w:.3f}" for w in weights.tolist())

  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(args.num_envs), device=args.device
  )
  env.seed(args.seed)
  vec = MoVecEnvWrapper(env)

  runner_cfg = make_morl_runner_cfg(
    seed=args.seed,
    steps_per_env=args.steps_per_env,
    iterations=args.iterations,
    init_std=args.init_std,
    entropy_coef=args.entropy_coef,
    learning_rate=args.learning_rate,
    num_learning_epochs=args.num_learning_epochs,
    num_mini_batches=args.num_mini_batches,
    experiment_name=args.experiment_name,
    run_name=run_name,
  )
  log_dir = (
    args.log_root
    / args.experiment_name
    / datetime.now().strftime("%Y%m%d_%H%M%S")
    / run_name
  )
  runner = make_morl_runner(
    vec, runner_cfg, log_dir, args.device, reward_weights=weights.tolist()
  )

  if args.bc_checkpoint is not None:
    runner.load(
      str(args.bc_checkpoint),
      load_cfg={"actor": True},
      strict=True,
      map_location=args.device,
    )
    print(f"Loaded actor from {args.bc_checkpoint}")

  print(f"Objectives:      {runner.env.reward_component_names}")
  print(f"Env weights:     {[env.reward_manager.get_term_cfg(n).weight for n in env.reward_manager.active_terms]}")
  print(f"Fixed lambda:    {weights.tolist()}")
  print(f"Log dir:         {log_dir}")
  print(f"Device:          {args.device}  envs: {args.num_envs}")

  runner.learn(args.iterations)
  env.close()


if __name__ == "__main__":
  main()
