"""Deterministic evaluation for any single-objective UR5e checkpoint.

Unlike `evaluate_policy.py`, which is success-gate specific, this reports the
raw reward plus physical signal magnitudes for success / energy / smooth. Use
it for the single-objective learnability gates.

Run from sim/ur5e_mjlab/:

    uv run --with mjlab python evaluate_objective.py \
        --objective smooth --checkpoint /path/to/model_99.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from tensordict import TensorDict

import mdp as ur5e_mdp
from reaching_env_cfg import COMMAND_NAME, EE_SITE, SELF_COLLISION_SENSOR
from single_objective_setup import OBJECTIVES, make_env_cfg, make_runner, make_runner_cfg


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--objective", choices=OBJECTIVES, default="success")
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--steps", type=int, default=150)
  ap.add_argument("--num-envs", type=int, default=8)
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
  args = ap.parse_args()

  cfg = make_env_cfg(
    args.objective,
    args.num_envs,
    fixed_target=args.fixed_target,
    play=True,
    action_rate_limit_rad_s=args.action_rate_limit,
    success_mode=args.success_mode,
    success_dwell_steps=args.success_dwell_steps,
  )
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env.seed(args.seed)
  vec = RslRlVecEnvWrapper(env)

  agent = make_runner_cfg(
    args.objective,
    seed=args.seed,
    steps_per_env=24,
    iterations=1,
    init_std=0.05,
    entropy_coef=0.001,
  )
  log_dir = Path("/tmp/opencode")
  log_dir.mkdir(parents=True, exist_ok=True)
  runner = make_runner(vec, agent, log_dir, args.device)
  runner.load(
    str(args.checkpoint),
    load_cfg={"actor": True},
    strict=True,
    map_location=args.device,
  )
  actor = runner.alg._raw_actor
  actor.eval()

  command = env.command_manager.get_term(COMMAND_NAME)
  robot = env.scene["robot"]
  ee_ids = robot.find_sites(EE_SITE)[0]
  obs, _ = vec.reset()
  last_success = torch.zeros(env.num_envs, device=args.device)
  first_goal_step = torch.full(
    (env.num_envs,), -1, dtype=torch.long, device=args.device
  )
  min_error = torch.full((env.num_envs,), float("inf"), device=args.device)
  final_error = command.metrics["position_error"].detach().clone()
  speeds: list[torch.Tensor] = []

  reward_sum = 0.0
  action_abs_sum = 0.0
  vel_abs_sum = 0.0
  acc_abs_sum = 0.0
  sq_acc_sum = 0.0
  term_sum = torch.zeros(len(cfg.rewards), device=args.device)
  collision_hits = 0
  collision_steps = 0

  with torch.no_grad():
    for step in range(args.steps):
      td = TensorDict(
        {"actor": obs["actor"]}, batch_size=[env.num_envs], device=args.device
      )
      actions = actor(td)
      obs, rewards, dones, _ = vec.step(actions)

      # A timeout auto-resets before `vec.step` returns, so everything below
      # would describe the *next* episode. Stop before recording it.
      if bool(torch.any(dones)):
        break

      reward_sum += float(rewards.detach().mean().item())
      action_abs_sum += float(actions.detach().abs().mean().item())
      vel_abs_sum += float(robot.data.joint_vel.detach().abs().mean().item())
      acc_abs_sum += float(robot.data.joint_acc.detach().abs().mean().item())
      sq_acc_sum += float(
        torch.sum(robot.data.joint_acc.detach() ** 2, dim=-1).mean().item()
      )
      terms = ur5e_mdp.get_reward_vector(env)
      term_sum += terms.detach().mean(dim=0)

      last_success = command.metrics["episode_success"].detach().clone()
      at_goal = command.metrics["at_goal"].detach() > 0
      first_goal_step = torch.where(
        (first_goal_step < 0) & at_goal,
        torch.full_like(first_goal_step, step + 1),
        first_goal_step,
      )
      final_error = command.metrics["position_error"].detach().clone()
      min_error = torch.minimum(min_error, final_error)
      speeds.append(
        torch.norm(
          robot.data.site_lin_vel_w[:, ee_ids].squeeze(1), dim=-1
        ).detach()
      )
      collisions = ur5e_mdp.r_self_collision(
        env, SELF_COLLISION_SENSOR, 5.0
      )
      collision_hits += int((collisions > 0).sum().item())
      collision_steps += env.num_envs

  error = final_error
  threshold = command.cfg.success_threshold
  steps_done = len(speeds)
  if steps_done == 0:
    raise RuntimeError("no steps recorded before the episode ended")
  names = list(env.reward_manager.active_terms)
  all_speeds = torch.cat([s.flatten() for s in speeds])

  print(f"Evaluated {steps_done} steps from {args.checkpoint}")
  print(f"  objective:                {args.objective}")
  print(f"  action rate limit:        {args.action_rate_limit}")
  print(f"  mean step reward:         {reward_sum / steps_done:.6f}")
  print(f"  final position error:     {error.mean().item():.4f} m")
  print(f"  min position error:       {min_error.mean().item():.4f} m "
        f"(max {min_error.max().item():.4f} m)")
  print(f"  min/max error:            {error.min().item():.4f} / {error.max().item():.4f} m")
  print(f"  final success frac:       {(error < threshold).float().mean().item():.4f}")
  print(
    f"  success ({args.success_mode:>5s}):       "
    f"{last_success.mean().item():.4f}"
  )
  reached = first_goal_step >= 0
  if bool(reached.any()):
    ttg = first_goal_step[reached].float() * env.step_dt
    print(f"  time to first goal:       {ttg.mean().item():.3f} s")
  else:
    print("  time to first goal:       n/a")
  print(f"  self-collision frac:      {collision_hits / max(collision_steps, 1):.4f}")
  print(f"  mean abs action:          {action_abs_sum / steps_done:.4f}")
  print(f"  mean abs joint vel:       {vel_abs_sum / steps_done:.4f} rad/s")
  print(f"  mean abs joint acc:       {acc_abs_sum / steps_done:.4f} rad/s^2")
  print(f"  mean ||qddot||^2 / step:  {sq_acc_sum / steps_done:.4f}")
  print(f"  EE speed max:             {all_speeds.max().item():.4f} m/s")
  print(f"  EE speed p95:             {torch.quantile(all_speeds, 0.95).item():.4f} m/s")
  for i, name in enumerate(names):
    print(f"  reward[{name}]:            {term_sum[i].item() / steps_done:.6f}")
  env.close()


if __name__ == "__main__":
  main()
