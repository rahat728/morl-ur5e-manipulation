"""Single-objective PPO learnability gate for the UR5e reaching env.

Trains PPO on ONE reward term at a time (success / energy / smooth) to check
that each objective is independently learnable before moving on to the
multi-head critic. This uses mjlab's stock rsl_rl PPO -- the vendored
GCR-PPO version is for the later multi-objective stage.

Run from sim/ur5e_mjlab/:

    uv run --with mjlab python train_single_objective.py --objective success \
        --iterations 100 --device cpu
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from single_objective_setup import (
  OBJECTIVES,
  make_env_cfg,
  make_runner,
  make_runner_cfg,
)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--objective", choices=OBJECTIVES, default="success")
  ap.add_argument("--iterations", type=int, default=100)
  ap.add_argument("--num-envs", type=int, default=8)
  ap.add_argument("--steps-per-env", type=int, default=24)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--init-std", type=float, default=0.3)
  ap.add_argument("--entropy-coef", type=float, default=0.001)
  ap.add_argument("--learning-rate", type=float, default=3e-4)
  ap.add_argument("--num-learning-epochs", type=int, default=5)
  ap.add_argument("--num-mini-batches", type=int, default=4)
  ap.add_argument("--std-fine", type=float, default=0.1)
  ap.add_argument("--distance-weight", type=float, default=0.1)
  ap.add_argument("--self-collision-weight", type=float, default=0.5)
  ap.add_argument(
    "--action-rate-limit",
    type=float,
    default=None,
    metavar="RAD_S",
    help="Cap the applied joint-target speed in rad/s (None = unlimited).",
  )
  ap.add_argument(
    "--success-mode",
    choices=("ever", "final", "dwell"),
    default="final",
    help="Episode success criterion: ever/ final/ dwell (default: final).",
  )
  ap.add_argument("--success-dwell-steps", type=int, default=20)
  ap.add_argument(
    "--fixed-target",
    action="store_true",
    help="Train on one fixed target at (0.4, 0.0, 0.3) before randomizing.",
  )
  ap.add_argument("--resume", type=Path, default=None)
  args = ap.parse_args()

  cfg = make_env_cfg(
    args.objective,
    args.num_envs,
    fixed_target=args.fixed_target,
    std_fine=args.std_fine,
    distance_weight=args.distance_weight,
    self_collision_weight=args.self_collision_weight,
    action_rate_limit_rad_s=args.action_rate_limit,
    success_mode=args.success_mode,
    success_dwell_steps=args.success_dwell_steps,
  )

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env.seed(args.seed)
  env = RslRlVecEnvWrapper(env)

  agent = make_runner_cfg(
    args.objective,
    seed=args.seed,
    steps_per_env=args.steps_per_env,
    iterations=args.iterations,
    init_std=args.init_std,
    entropy_coef=args.entropy_coef,
    learning_rate=args.learning_rate,
    num_learning_epochs=args.num_learning_epochs,
    num_mini_batches=args.num_mini_batches,
  )

  log_dir = (
    Path(__file__).parents[3]
    / "log"
    / "rsl_rl"
    / agent.experiment_name
    / datetime.now().strftime("%Y%m%d_%H%M%S")
  )
  log_dir.mkdir(parents=True, exist_ok=True)
  print(f"Logging to {log_dir}", flush=True)

  runner = make_runner(env, agent, log_dir, args.device)
  if args.resume is not None:
    print(f"Resuming from {args.resume}", flush=True)
    runner.load(str(args.resume))
  # --iterations is the TARGET total iteration count, not extra iterations.
  remaining = max(0, args.iterations - runner.current_learning_iteration)
  runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
  env.close()


if __name__ == "__main__":
  main()
