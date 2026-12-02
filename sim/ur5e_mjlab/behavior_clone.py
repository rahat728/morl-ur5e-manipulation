"""Behavior-clone the PPO actor from IK demonstrations.

Produces a checkpoint in the same rsl_rl format as the PPO runner, so it can
be fine-tuned with:

    uv run --with mjlab python train_single_objective.py \
        --objective success --resume <bc_checkpoint> --fixed-target

Run from sim/ur5e_mjlab/:

    uv run --with mjlab python behavior_clone.py \
        --demos /home/rahat/log/rsl_rl/ur5e_demos/fixed_target.pt \
        --output-dir /home/rahat/log/rsl_rl/ur5e_bc/fixed_target \
        --epochs 25
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from tensordict import TensorDict
from torch.utils.data import DataLoader, TensorDataset

import mdp as ur5e_mdp
from reaching_env_cfg import COMMAND_NAME, SELF_COLLISION_SENSOR
from single_objective_setup import (
  make_env_cfg,
  make_runner,
  make_runner_cfg,
)


@torch.no_grad()
def evaluate(
  runner,
  env: ManagerBasedRlEnv,
  vec: RslRlVecEnvWrapper,
  steps: int,
  device: str,
) -> dict[str, float]:
  """Deterministic rollout of the cloned actor (no observation noise)."""
  command = env.command_manager.get_term(COMMAND_NAME)
  obs, _ = vec.reset()
  final_errors = command.metrics["position_error"].detach().clone()
  last_success = torch.zeros(env.num_envs, device=device)
  collision_hits = 0.0
  collision_steps = 0

  actor = runner.alg._raw_actor
  actor.eval()
  for _ in range(steps):
    td = TensorDict({"actor": obs["actor"]}, batch_size=[env.num_envs], device=device)
    actions = actor(td)
    obs, _, dones, _ = vec.step(actions)
    if bool(torch.any(dones)):
      break
    final_errors = command.metrics["position_error"].detach().clone()
    last_success = command.metrics["episode_success"].detach().clone()
    collisions = ur5e_mdp.r_self_collision(env, SELF_COLLISION_SENSOR, 5.0)
    collision_hits += float((collisions > 0).sum().item())
    collision_steps += env.num_envs

  actor.train()
  return {
    "final_position_error_m": float(final_errors.mean().item()),
    "episode_success_frac": float(last_success.mean().item()),
    "self_collision_frac": collision_hits / max(collision_steps, 1),
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--demos", type=Path, required=True)
  ap.add_argument("--output-dir", type=Path, default=None)
  ap.add_argument("--epochs", type=int, default=25)
  ap.add_argument("--batch-size", type=int, default=256)
  ap.add_argument("--lr", type=float, default=1e-3)
  ap.add_argument("--weight-decay", type=float, default=1e-5)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument(
    "--bc-std",
    type=float,
    default=0.05,
    help="Exploration std written into the cloned checkpoint for PPO fine-tuning.",
  )
  ap.add_argument("--eval-steps", type=int, default=150)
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

  demos = torch.load(args.demos, map_location="cpu", weights_only=False)
  obs = demos["obs"].float()
  actions = demos["actions"].float()
  assert obs.shape[0] == actions.shape[0], "demo obs/action counts differ"
  print(f"Loaded {obs.shape[0]} demos from {args.demos}", flush=True)

  if args.output_dir is None:
    args.output_dir = (
      Path(__file__).parents[3]
      / "log"
      / "rsl_rl"
      / "ur5e_bc"
      / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
  args.output_dir.mkdir(parents=True, exist_ok=True)

  fixed_target = bool(demos.get("meta", {}).get("fixed_target", False))
  cfg = make_env_cfg(
    "success",
    num_envs=4,
    fixed_target=fixed_target,
    play=True,
    action_rate_limit_rad_s=args.action_rate_limit,
    success_mode=args.success_mode,
    success_dwell_steps=args.success_dwell_steps,
  )
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env.seed(args.seed)
  vec = RslRlVecEnvWrapper(env)

  runner_cfg = make_runner_cfg(
    "success",
    seed=args.seed,
    steps_per_env=24,
    iterations=1,
    init_std=args.bc_std,
    entropy_coef=0.001,
  )
  runner = make_runner(vec, runner_cfg, args.output_dir, args.device)
  actor = runner.alg._raw_actor
  actor.to(args.device)

  generator = torch.Generator().manual_seed(args.seed)
  perm = torch.randperm(obs.shape[0], generator=generator)
  n_val = max(1, obs.shape[0] // 10)
  val_idx, train_idx = perm[:n_val], perm[n_val:]
  train_loader = DataLoader(
    TensorDataset(obs[train_idx], actions[train_idx]),
    batch_size=args.batch_size,
    shuffle=True,
    generator=generator,
  )
  val_obs = obs[val_idx].to(args.device)
  val_actions = actions[val_idx].to(args.device)

  optimizer = torch.optim.Adam(
    actor.parameters(), lr=args.lr, weight_decay=args.weight_decay
  )
  history: list[dict[str, float]] = []
  print(
    f"Behavior cloning: {len(train_idx)} train / {len(val_idx)} val, "
    f"{args.epochs} epochs",
    flush=True,
  )

  for epoch in range(args.epochs):
    actor.train()
    train_loss = 0.0
    for obs_batch, action_batch in train_loader:
      obs_batch = obs_batch.to(args.device)
      action_batch = action_batch.to(args.device)
      td = TensorDict(
        {"actor": obs_batch}, batch_size=[obs_batch.shape[0]], device=args.device
      )
      pred = actor(td)
      loss = torch.nn.functional.mse_loss(pred, action_batch)
      optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
      optimizer.step()
      train_loss += float(loss.item()) * obs_batch.shape[0]

    actor.eval()
    with torch.no_grad():
      td_val = TensorDict(
        {"actor": val_obs}, batch_size=[val_obs.shape[0]], device=args.device
      )
      val_loss = float(torch.nn.functional.mse_loss(actor(td_val), val_actions).item())
    train_loss /= len(train_idx)
    history.append({"epoch": epoch + 1, "train": train_loss, "val": val_loss})
    if (epoch + 1) % 5 == 0 or epoch == 0:
      print(
        f"  epoch {epoch + 1:2d}/{args.epochs}: "
        f"train mse={train_loss:.5f} val mse={val_loss:.5f}",
        flush=True,
      )

  # Start PPO fine-tuning with small but non-zero exploration.
  distribution = getattr(actor, "distribution", None)
  if distribution is not None and hasattr(distribution, "std_param"):
    with torch.no_grad():
      distribution.std_param.fill_(args.bc_std)

  metrics = evaluate(runner, env, vec, args.eval_steps, args.device)
  print("BC deterministic rollout:", flush=True)
  for key, value in metrics.items():
    print(f"  {key}: {value:.4f}", flush=True)

  checkpoint = args.output_dir / "model_0.pt"
  runner.save(str(checkpoint))
  args_json = {
    key: str(value) if isinstance(value, Path) else value
    for key, value in vars(args).items()
  }
  (args.output_dir / "bc_history.json").write_text(
    json.dumps({"args": args_json, "history": history, "eval": metrics}, indent=2)
  )
  print(f"Saved BC checkpoint to {checkpoint}", flush=True)
  env.close()


if __name__ == "__main__":
  main()
