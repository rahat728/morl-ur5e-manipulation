"""Deterministic evaluation of a UR5e reaching checkpoint.

Reports the same success-gate quantities used during PPO training:
final position error, episode success and self-collision fraction.

Run from sim/ur5e_mjlab/:

    uv run --with mjlab python evaluate_policy.py \
        --checkpoint /path/to/model_299.pt --fixed-target
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from tensordict import TensorDict

import mdp as ur5e_mdp
from reaching_env_cfg import COMMAND_NAME, SELF_COLLISION_SENSOR
from single_objective_setup import make_env_cfg, make_runner, make_runner_cfg


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--steps", type=int, default=150)
  ap.add_argument("--num-envs", type=int, default=4)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--fixed-target", action="store_true")
  args = ap.parse_args()

  cfg = make_env_cfg(
    "success",
    args.num_envs,
    fixed_target=args.fixed_target,
    play=True,
  )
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
  log_dir = Path("/tmp/opencode/eval_bc")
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
  obs, _ = vec.reset()
  successes = torch.zeros(env.num_envs, device=args.device)
  collision_steps = 0
  collision_hits = 0

  with torch.no_grad():
    for step in range(args.steps):
      td = TensorDict(
        {"actor": obs["actor"]}, batch_size=[env.num_envs], device=args.device
      )
      actions = actor(td)
      obs, _, dones, _ = vec.step(actions)
      successes = torch.maximum(
        successes, command.metrics["episode_success"].detach()
      )
      collisions = ur5e_mdp.r_self_collision(env, SELF_COLLISION_SENSOR, 5.0)
      collision_hits += int((collisions > 0).sum().item())
      collision_steps += env.num_envs
      if bool(torch.any(dones)):
        break

  error = command.metrics["position_error"].detach()
  threshold = command.cfg.success_threshold
  final_success = (error < threshold).float().mean()
  print(f"Evaluated {step + 1} steps from {args.checkpoint}")
  print(f"  final position error: {error.mean().item():.4f} m")
  print(f"  min/max error:        {error.min().item():.4f} / {error.max().item():.4f} m")
  print(f"  final success frac:   {final_success.item():.4f}  (< {threshold:.3f} m)")
  print(f"  episode success:      {successes.mean().item():.4f}  (reached at any step)")
  print(f"  self-collision frac:  {collision_hits / max(collision_steps, 1):.4f}")
  env.close()


if __name__ == "__main__":
  main()
