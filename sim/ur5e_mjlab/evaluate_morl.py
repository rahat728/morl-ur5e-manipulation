"""Fixed-preference evaluation for λ-conditioned MORL checkpoints (step 5).

Evaluates one 27-D checkpoint at a list of pinned preferences and reports, per
λ: success rate, final position error, the three objective returns, EE speed
(max / p95), and the self-collision violation rate. Runs full episodes (300
steps = 6 s) per docs/RECORD.md §26.4, so the returns are directly comparable across
methods.

Run from `sim/ur5e_mjlab/`:

    uv run --with mjlab python evaluate_morl.py \
        --checkpoint ~/log/rsl_rl/ur5e_bc/random_target_large/model_0_lambda.pt \
        --steps 300 --num-envs 16

    # explicit preferences, JSON for downstream hypervolume
    uv run --with mjlab python evaluate_morl.py \
        --checkpoint .../model_100.pt \
        --lambda 1 0 0 --lambda 0.6 0.2 0.2 --lambda 0.333 0.333 0.333 \
        --json-out /tmp/opencode/eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from tensordict import TensorDict

import mdp as ur5e_mdp
from morl import (
  MoVecEnvWrapper,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)
from reaching_env_cfg import (
  COMMAND_NAME,
  EE_SITE,
  PREFERENCE_COMMAND_NAME,
  SELF_COLLISION_SENSOR,
)

DEFAULT_LAMBDAS: tuple[tuple[float, float, float], ...] = (
  (1.0, 0.0, 0.0),
  (0.0, 1.0, 0.0),
  (0.0, 0.0, 1.0),
  (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
)


def _evaluate(
  vec: MoVecEnvWrapper,
  actor,
  env: ManagerBasedRlEnv,
  lam: tuple[float, float, float],
  steps: int,
  device: str,
) -> dict:
  command = env.command_manager.get_term(COMMAND_NAME)
  preference = env.command_manager.get_term(PREFERENCE_COMMAND_NAME)
  robot = env.scene["robot"]
  ee_ids = robot.find_sites(EE_SITE)[0]

  preference.set_fixed_lambda(lam)
  obs, _ = vec.reset()

  returns = torch.zeros(len(env.reward_manager.active_terms), device=device)
  speeds: list[torch.Tensor] = []
  last_success = torch.zeros(env.num_envs, device=device)
  first_goal_step = torch.full(
    (env.num_envs,), -1, dtype=torch.long, device=device
  )
  last_error = command.metrics["position_error"].detach().clone()
  min_error = torch.full((env.num_envs,), float("inf"), device=device)
  collisions = 0
  for step in range(steps):
    td = TensorDict(
      {"actor": obs["actor"]}, batch_size=[env.num_envs], device=device
    )
    actions = actor(td)
    obs, _, dones, _ = vec.step(actions)

    # A timeout auto-resets before `vec.step` returns, so these post-step
    # metrics would describe the next episode. Drop that last transition.
    if bool(torch.any(dones)):
      break

    terms = ur5e_mdp.get_reward_vector(env)
    returns += terms.detach().mean(dim=0)
    ee_speed = torch.norm(
      robot.data.site_lin_vel_w[:, ee_ids].squeeze(1), dim=-1
    )
    speeds.append(ee_speed.detach())
    last_success = command.metrics["episode_success"].detach().clone()
    at_goal = command.metrics["at_goal"].detach() > 0
    first_goal_step = torch.where(
      (first_goal_step < 0) & at_goal,
      torch.full_like(first_goal_step, step + 1),
      first_goal_step,
    )
    last_error = command.metrics["position_error"].detach().clone()
    min_error = torch.minimum(min_error, last_error)
    hits = ur5e_mdp.r_self_collision(env, SELF_COLLISION_SENSOR, 5.0)
    collisions += int((hits > 0).sum().item())

  steps_done = len(speeds)
  if steps_done == 0:
    raise RuntimeError("no steps recorded before the episode ended")
  all_speeds = torch.cat([s.flatten() for s in speeds])
  names = list(env.reward_manager.active_terms)

  reached = first_goal_step >= 0
  time_to_goal = (
    float((first_goal_step[reached].float() * env.step_dt).mean().item())
    if bool(reached.any())
    else None
  )
  row = {
    "lambda": [float(x) for x in lam],
    "steps": steps_done,
    "success_mode": command.cfg.success_mode,
    "action_rate_limit_rad_s": getattr(
      env.action_manager.get_term("joint_pos").cfg,
      "max_joint_velocity_rad_s",
      None,
    ),
    "success_rate": float(last_success.mean().item()),
    "time_to_goal_mean_s": time_to_goal,
    "min_error_mean": float(min_error.mean().item()),
    "min_error_max": float(min_error.max().item()),
    "final_error_mean": float(last_error.mean().item()),
    "final_error_max": float(last_error.max().item()),
    "ee_speed_max": float(all_speeds.max().item()),
    "ee_speed_p95": float(torch.quantile(all_speeds, 0.95).item()),
    "self_collision_frac": collisions / max(steps_done * env.num_envs, 1),
    "returns": {
      name: float(returns[i].item()) for i, name in enumerate(names)
    },
  }
  return row


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument(
    "--lambda",
    dest="lambdas",
    action="append",
    nargs=3,
    type=float,
    metavar=("L1", "L2", "L3"),
    help="Preference to evaluate; repeat for several. Default: vertices + uniform.",
  )
  ap.add_argument("--steps", type=int, default=300, help="Full 300-step (6 s) episodes.")
  ap.add_argument("--num-envs", type=int, default=16)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--fixed-target", action="store_true")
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
    help="Episode success criterion (default: final).",
  )
  ap.add_argument("--success-dwell-steps", type=int, default=20)
  ap.add_argument("--json-out", type=Path, default=None)
  args = ap.parse_args()

  lambdas = tuple(tuple(row) for row in (args.lambdas or DEFAULT_LAMBDAS))

  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(
      args.num_envs,
      play=True,
      preference=True,
      fixed_target=args.fixed_target,
      action_rate_limit_rad_s=args.action_rate_limit,
      success_mode=args.success_mode,
      success_dwell_steps=args.success_dwell_steps,
    ),
    device=args.device,
  )
  env.seed(args.seed)
  vec = MoVecEnvWrapper(env)

  runner_cfg = make_morl_runner_cfg(
    seed=args.seed,
    steps_per_env=24,
    iterations=1,
    init_std=0.05,
    entropy_coef=0.001,
    experiment_name="ur5e_morl_eval",
  )
  log_dir = Path("/tmp/opencode/morl_eval")
  log_dir.mkdir(parents=True, exist_ok=True)
  runner = make_morl_runner(
    vec,
    runner_cfg,
    log_dir,
    args.device,
    reward_weights=lambdas[0],
    use_preferences=True,
  )
  runner.load(
    str(args.checkpoint),
    load_cfg={"actor": True},
    strict=True,
    map_location=args.device,
  )
  actor = runner.alg._raw_actor
  actor.eval()

  rows = []
  for lam in lambdas:
    rows.append(_evaluate(vec, actor, env, lam, args.steps, args.device))

  print(f"Evaluated {args.checkpoint}")
  print(
    f"{'lambda':>20} {'success':>8} {'err_min':>8} {'err_minmax':>10} "
    f"{'v_max':>7} {'v_p95':>7} {'coll':>6} "
    f"{'R_success':>10} {'R_energy':>10} {'R_smooth':>10}"
  )
  for row in rows:
    lam_s = "(" + ", ".join(f"{x:.3f}" for x in row["lambda"]) + ")"
    r = row["returns"]
    print(
      f"{lam_s:>20} {row['success_rate']:>8.3f} {row['min_error_mean']:>8.4f} "
      f"{row['min_error_max']:>10.4f} {row['ee_speed_max']:>7.3f} "
      f"{row['ee_speed_p95']:>7.3f} {row['self_collision_frac']:>6.3f} "
      f"{r['success']:>10.2f} {r['energy']:>10.2f} {r['smooth']:>10.2f}"
    )

  if args.json_out is not None:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Wrote {args.json_out}")

  env.close()


if __name__ == "__main__":
  main()
