"""Multi-head MORL training: fixed weights or preference conditioning.

Three modes over the objectives `(success, energy, smooth)`:

- `--preference-mode none` (default): step-2 baseline. 24-D actor, constant
  reward weights from `--fixed-lambda`.
- `--preference-mode fixed`: 27-D actor conditioned on a pinned λ.
- `--preference-mode sample`: 27-D actor, λ sampled per episode from
  Dirichlet(α) with ~10% vertex/edge samples.

For the conditioned modes, convert the BC checkpoint first:

    uv run --with mjlab python convert_bc_checkpoint.py \
        --input .../ur5e_bc/random_target_large/model_0.pt \
        --output .../ur5e_bc/random_target_large/model_0_lambda.pt

Run from `sim/ur5e_mjlab/`:

    uv run --with mjlab python train_morl.py --fixed-lambda 1 0 0 \
        --bc-checkpoint .../model_0.pt --iterations 100 --num-envs 8 --device cpu

    uv run --with mjlab python train_morl.py --preference-mode sample \
        --bc-checkpoint .../model_0_lambda.pt --iterations 100 \
        --num-envs 2048 --device cuda:0

Add `--pcgrad` to project conflicting per-head actor gradients (docs/RECORD.md §27.4);
`--pcgrad-full` removes the task/penalty priority mask.

For stability on narrow BC basins, `--residual-max-delta RAD` rebuilds the
actor as a bounded residual `π = π_BC + Δ` (base frozen, `|Δ| <= RAD`), and
`--critic-warmup-iterations N` trains only the value heads for the first `N`
updates.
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
from reaching_env_cfg import PREFERENCE_COMMAND_NAME


def _actor_input_dim(path: Path) -> int:
  checkpoint = torch.load(path, map_location="cpu", weights_only=False)
  actor = checkpoint["actor_state_dict"]
  key = "mlp.0.weight" if "mlp.0.weight" in actor else None
  if key is None:
    raise KeyError(f"{path} has no 'mlp.0.weight' in actor_state_dict")
  return int(actor[key].shape[1])


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument(
    "--fixed-lambda",
    nargs=3,
    type=float,
    default=[1.0 / 3.0] * 3,
    metavar=("W_SUCCESS", "W_ENERGY", "W_SMOOTH"),
    help="Fixed preference vector; normalised to sum to 1. Used as the reward"
    " weighting in --preference-mode none, and as the pinned λ otherwise.",
  )
  ap.add_argument(
    "--preference-mode",
    choices=("none", "fixed", "sample"),
    default="none",
    help="none: 24-D actor, constant reward weights (step 2). fixed: 27-D actor"
    " conditioned on a pinned λ. sample: 27-D actor with per-episode Dirichlet λ.",
  )
  ap.add_argument("--preference-power", type=float, default=1.0)
  ap.add_argument("--preference-alpha", type=float, default=0.5)
  ap.add_argument("--preference-special-prob", type=float, default=0.10)
  ap.add_argument(
    "--pcgrad",
    action="store_true",
    help="Project per-head actor gradients and sum (docs/RECORD.md §27.4).",
  )
  ap.add_argument(
    "--pcgrad-full",
    action="store_true",
    help="Treat every head as a task head in PCGrad (no penalty priority).",
  )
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
    "--success-gate-penalty",
    type=float,
    default=0.0,
    metavar="P",
    help="Subtract P per step outside the success gate (0 = E2 kernel only).",
  )
  ap.add_argument(
    "--success-gate-threshold",
    type=float,
    default=0.05,
    metavar="M",
    help="Distance in metres defining the success gate.",
  )
  ap.add_argument(
    "--success-gate-window-steps",
    type=int,
    default=0,
    metavar="N",
    help="Charge the gate penalty only over the last N steps (0 = whole episode).",
  )
  ap.add_argument("--iterations", type=int, default=100)
  ap.add_argument("--num-envs", type=int, default=8)
  ap.add_argument("--steps-per-env", type=int, default=24)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--init-std", type=float, default=0.05)
  ap.add_argument(
    "--episode-length-s",
    type=float,
    default=None,
    help="Episode length override (None keeps the env default, currently 6 s).",
  )
  ap.add_argument(
    "--freeze-log-std",
    action="store_true",
    help="Freeze the BC action-noise parameter; useful for narrow BC finetuning.",
  )
  ap.add_argument("--entropy-coef", type=float, default=0.0)
  ap.add_argument("--learning-rate", type=float, default=3e-4)
  ap.add_argument("--num-learning-epochs", type=int, default=5)
  ap.add_argument("--num-mini-batches", type=int, default=4)
  ap.add_argument(
    "--schedule",
    choices=("adaptive", "fixed"),
    default="adaptive",
    help="LR schedule. Use 'fixed' for BC finetuning: adaptive can raise the"
    " lr to 1e-2 and erase a narrow BC basin.",
  )
  ap.add_argument("--desired-kl", type=float, default=0.01)
  ap.add_argument(
    "--normalize-advantage-per-minibatch",
    action="store_true",
    help="Normalise advantages per minibatch instead of over the rollout.",
  )
  ap.add_argument(
    "--bc-checkpoint",
    type=Path,
    default=None,
    help="Optional BC checkpoint; loads the actor only (24-D input).",
  )
  ap.add_argument(
    "--bc-anchor-coef",
    type=float,
    default=0.0,
    help="Weight of the frozen-BC action-mean MSE anchor (0 disables it).",
  )
  ap.add_argument(
    "--residual-max-delta",
    type=float,
    default=None,
    metavar="RAD",
    help="Convert the BC actor into a bounded residual policy π=π_BC+Δ with"
    " |Δ|<=RAD per joint target. Requires --bc-checkpoint.",
  )
  ap.add_argument(
    "--critic-warmup-iterations",
    type=int,
    default=0,
    help="Train only the critic for this many iterations before PPO updates"
    " the actor.",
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
  use_preferences = args.preference_mode != "none"
  run_name = args.run_name or "w_" + "_".join(f"{w:.3f}" for w in weights.tolist())
  if use_preferences:
    run_name = f"{args.preference_mode}_{run_name}"

  if args.bc_checkpoint is not None:
    expected_dim = 27 if use_preferences else 24
    actual_dim = _actor_input_dim(args.bc_checkpoint)
    if actual_dim != expected_dim:
      raise SystemExit(
        f"{args.bc_checkpoint} has a {actual_dim}-D actor but preference_mode="
        f"{args.preference_mode!r} needs {expected_dim}-D. Run "
        "convert_bc_checkpoint.py for the 27-D checkpoint."
      )

  fixed_lambda = tuple(weights.tolist()) if args.preference_mode == "fixed" else None
  env_kwargs = {}
  if args.episode_length_s is not None:
    env_kwargs["episode_length_s"] = args.episode_length_s
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(
      args.num_envs,
      preference=use_preferences,
      fixed_lambda=fixed_lambda,
      action_rate_limit_rad_s=args.action_rate_limit,
      success_mode=args.success_mode,
      success_dwell_steps=args.success_dwell_steps,
      success_gate_penalty=args.success_gate_penalty,
      success_gate_threshold=args.success_gate_threshold,
      success_gate_window_steps=args.success_gate_window_steps,
      **env_kwargs,
    ),
    device=args.device,
  )
  env.seed(args.seed)
  if use_preferences and args.preference_mode == "sample":
    command = env.command_manager.get_term(PREFERENCE_COMMAND_NAME)
    command.cfg.alpha = args.preference_alpha
    command.cfg.special_prob = args.preference_special_prob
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
    schedule=args.schedule,
    desired_kl=args.desired_kl,
    normalize_advantage_per_mini_batch=args.normalize_advantage_per_minibatch,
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
    vec,
    runner_cfg,
    log_dir,
    args.device,
    reward_weights=weights.tolist(),
    use_preferences=use_preferences,
    preference_power=args.preference_power,
    use_pcgrad=args.pcgrad,
    pcgrad_full=args.pcgrad_full,
  )

  if args.bc_checkpoint is not None:
    runner.load(
      str(args.bc_checkpoint),
      load_cfg={"actor": True},
      strict=True,
      map_location=args.device,
    )
    print(f"Loaded actor from {args.bc_checkpoint}")

  if args.freeze_log_std:
    if args.bc_checkpoint is None:
      raise SystemExit("--freeze-log-std requires --bc-checkpoint")
    runner.alg.freeze_log_std()
    print("Action std:      frozen at the BC value")

  if args.residual_max_delta is not None:
    if args.bc_checkpoint is None:
      raise SystemExit("--residual-max-delta requires --bc-checkpoint")
    if args.bc_anchor_coef > 0.0:
      raise SystemExit("--residual-max-delta and --bc-anchor-coef are redundant")
    runner.alg.enable_residual(args.residual_max_delta)

  if args.critic_warmup_iterations > 0:
    runner.alg.set_critic_warmup(args.critic_warmup_iterations)
    print(f"Critic warmup:   {args.critic_warmup_iterations} iterations")

  if args.bc_anchor_coef > 0.0:
    if args.bc_checkpoint is None:
      raise SystemExit("--bc-anchor-coef requires --bc-checkpoint")
    runner.alg.set_bc_anchor(args.bc_anchor_coef)
    print(f"BC anchor:       coef={args.bc_anchor_coef}")

  print(f"Objectives:      {runner.env.reward_component_names}")
  print(f"Env weights:     {[env.reward_manager.get_term_cfg(n).weight for n in env.reward_manager.active_terms]}")
  print(f"Preference mode: {args.preference_mode}")
  print(f"PCGrad:          {args.pcgrad} (full={args.pcgrad_full})")
  print(f"Residual:        max_delta={args.residual_max_delta}")
  print(f"Fixed lambda:    {weights.tolist()}")
  print(f"Action cap:      {args.action_rate_limit} rad/s")
  print(f"Success mode:    {args.success_mode} (dwell={args.success_dwell_steps})")
  print(
    f"Success gate:    {args.success_gate_threshold} m,"
    f" penalty={args.success_gate_penalty}"
    f" (window={args.success_gate_window_steps} steps)"
  )
  print(f"Log dir:         {log_dir}")
  print(f"Device:          {args.device}  envs: {args.num_envs}")

  runner.learn(args.iterations)
  env.close()


if __name__ == "__main__":
  main()
