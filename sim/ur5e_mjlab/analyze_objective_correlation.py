"""Per-step objective correlation for a checkpoint under a joint-target cap.

Builds the full 3-term MORL reward vector (not the single-objective subset),
rolls out the policy deterministically, and correlates the raw components.
Also reports action-change and jerk proxies used to judge whether the smooth
objective should be replaced.

Run from sim/ur5e_mjlab/:

    PYTHONPATH=. uv run --with mjlab python \
        analyze_objective_correlation.py \
        --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large_lr06/model_0.pt \
        --action-rate-limit 0.6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from tensordict import TensorDict

import mdp as ur5e_mdp
from reaching_env_cfg import (
    COMMAND_NAME,
    make_ur5e_reaching_env_cfg,
)
from single_objective_setup import make_runner, make_runner_cfg


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--steps", type=int, default=300)
  ap.add_argument("--num-envs", type=int, default=8)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--action-rate-limit", type=float, default=0.6)
  ap.add_argument("--episode-length-s", type=float, default=6.0)
  ap.add_argument(
    "--energy-objective", choices=("abs_power", "force_sq"), default="abs_power"
  )
  ap.add_argument(
    "--smooth-objective",
    choices=("acceleration", "action_rate", "jerk"),
    default="acceleration",
  )
  ap.add_argument("--smooth-scale", type=float, default=1.0e4)
  args = ap.parse_args()

  cfg = make_ur5e_reaching_env_cfg(
    num_envs=args.num_envs,
    play=True,
    action_rate_limit_rad_s=args.action_rate_limit,
    success_mode="final",
    episode_length_s=args.episode_length_s,
    energy_objective=args.energy_objective,
    smooth_objective=args.smooth_objective,
    smooth_scale=args.smooth_scale,
  )
  cfg.scale_rewards_by_dt = False
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env.seed(args.seed)
  vec = RslRlVecEnvWrapper(env)

  agent = make_runner_cfg(
    "success",
    seed=args.seed,
    steps_per_env=24,
    iterations=1,
    init_std=0.05,
    entropy_coef=0.001,
  )
  runner = make_runner(vec, agent, Path("/tmp/opencode"), args.device)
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
  rows: list[torch.Tensor] = []
  obs, _ = vec.reset()
  last_action = torch.zeros(env.num_envs, 6, device=args.device)
  last_acc = torch.zeros_like(robot.data.joint_acc)
  with torch.no_grad():
    for _ in range(args.steps):
      td = TensorDict(
        {"actor": obs["actor"]}, batch_size=[env.num_envs], device=args.device
      )
      actions = actor(td)
      obs, _, dones, _ = vec.step(actions)
      if bool(torch.any(dones)):
        break
      terms = ur5e_mdp.get_reward_vector(env).detach()
      error = command.metrics["position_error"].detach()
      acc = robot.data.joint_acc.detach()
      extras = torch.stack(
        [
          actions.detach().abs().mean(dim=-1),
          (actions.detach() - last_action).abs().mean(dim=-1),
          (acc - last_acc).abs().mean(dim=-1),
        ],
        dim=-1,
      )
      rows.append(torch.cat([terms, error[:, None], extras], dim=-1))
      last_action = actions.detach()
      last_acc = acc

  data = torch.cat(rows, dim=0).cpu()
  success_r, energy, smooth, error, action_mag, action_change, jerk = data.unbind(
    dim=-1
  )
  at_goal = (error < command.cfg.success_threshold).float()

  def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = a.norm() * b.norm()
    return float((a @ b) / denom) if denom > 0 else float("nan")

  print(f"checkpoint: {args.checkpoint}")
  print(f"steps: {len(rows)} x {args.num_envs} envs = {data.shape[0]} samples")
  print(f"success fraction (at_goal): {at_goal.mean():.4f}")
  print(f"mean success reward: {success_r.mean():.6f}")
  print(f"mean energy reward:  {energy.mean():.6f}")
  print(f"mean smooth reward:  {smooth.mean():.6f}")
  print(f"mean |action|:       {action_mag.mean():.4f}")
  print(f"mean |daction|:      {action_change.mean():.4f}")
  print(f"mean |djerk|:        {jerk.mean():.4f}")
  print("pearson:")
  print(f"  success_reward vs energy: {corr(success_r, energy):+.3f}")
  print(f"  success_reward vs smooth: {corr(success_r, smooth):+.3f}")
  print(f"  energy vs smooth:         {corr(energy, smooth):+.3f}")
  print(f"  at_goal vs energy:        {corr(at_goal, energy):+.3f}")
  print(f"  at_goal vs smooth:        {corr(at_goal, smooth):+.3f}")
  print(f"  position_error vs energy: {corr(error, energy):+.3f}")
  print(f"  position_error vs smooth: {corr(error, smooth):+.3f}")
  print(f"  energy vs |daction|:      {corr(energy, action_change):+.3f}")
  print(f"  smooth vs |daction|:      {corr(smooth, action_change):+.3f}")
  print(f"  energy vs |djerk|:        {corr(energy, jerk):+.3f}")
  print(f"  smooth vs |djerk|:        {corr(smooth, jerk):+.3f}")


if __name__ == "__main__":
  main()
