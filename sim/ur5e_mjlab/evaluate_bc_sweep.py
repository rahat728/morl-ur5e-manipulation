"""BC speed sweep: cap × episode length, with per-episode objective returns.

Implements E0 item 3 from the external review: evaluate the same frozen BC
actor under several joint-target caps and episode lengths using identical
seeds (paired target sets). Per-episode rows are written to JSON so bootstrap
CIs and cross-policy correlations can be computed without retraining.

Run from `sim/ur5e_mjlab/`:

    UV_HTTP_TIMEOUT=300 PYTHONPATH=. uv run --with mjlab python \
        evaluate_bc_sweep.py \
        --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large_lr06/model_0.pt \
        --caps 0.2 0.3 0.4 0.5 0.6 --episode-lengths 6 10 \
        --num-envs 16 --seeds 42 43 44 45 \
        --json-out /tmp/opencode/bc_speed_sweep.json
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
from reaching_env_cfg import COMMAND_NAME, EE_SITE, SELF_COLLISION_SENSOR


def _evaluate(
  checkpoint: Path,
  cap: float,
  episode_length_s: float,
  num_envs: int,
  seeds: list[int],
  device: str,
  residual_max_delta: float | None = None,
  action_noise_std: float = 0.0,
  success_gate_penalty: float = 0.0,
  success_gate_threshold: float = 0.05,
  success_gate_window_steps: int = 0,
) -> list[dict]:
  rows: list[dict] = []
  for seed in seeds:
    cfg = make_morl_env_cfg(
      num_envs,
      play=True,
      action_rate_limit_rad_s=cap,
      success_mode="final",
      success_gate_penalty=success_gate_penalty,
      success_gate_threshold=success_gate_threshold,
      success_gate_window_steps=success_gate_window_steps,
      episode_length_s=episode_length_s,
    )
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env.seed(seed)
    vec = MoVecEnvWrapper(env)

    runner_cfg = make_morl_runner_cfg(
      seed=seed,
      steps_per_env=24,
      iterations=1,
      init_std=0.05,
      entropy_coef=0.0,
      experiment_name="bc_speed_sweep",
    )
    runner = make_morl_runner(
      vec, runner_cfg, Path("/tmp/opencode/bc_sweep"), device
    )
    if residual_max_delta is not None:
      runner.alg.enable_residual(residual_max_delta)
    runner.load(
      str(checkpoint),
      load_cfg={"actor": True},
      strict=True,
      map_location=device,
    )
    actor = runner.alg._raw_actor
    actor.eval()

    command = env.command_manager.get_term(COMMAND_NAME)
    robot = env.scene["robot"]
    ee_ids = robot.find_sites(EE_SITE)[0]
    names = tuple(env.reward_manager.active_terms)

    obs, _ = vec.reset()
    episode_returns = torch.zeros(num_envs, len(names), device=device)
    final_error = command.metrics["position_error"].detach().clone()
    min_error = torch.full((num_envs,), float("inf"), device=device)
    success = torch.zeros(num_envs, dtype=torch.bool, device=device)
    collision_steps = torch.zeros(num_envs, device=device)
    speeds: list[torch.Tensor] = []
    steps = round(episode_length_s / env.step_dt)

    with torch.no_grad():
      noise_generator = torch.Generator().manual_seed(seed)
      for step in range(steps):
        actions = actor(TensorDict({"actor": obs["actor"]}, batch_size=[num_envs]))
        if action_noise_std > 0.0:
          noise = torch.randn(
            actions.shape, generator=noise_generator, dtype=actions.dtype
          ).to(actions.device)
          actions = actions + action_noise_std * noise
        obs, _, dones, _ = vec.step(actions)
        # Timeout auto-resets inside vec.step: drop the post-reset frame.
        if bool(torch.any(dones)):
          break

        episode_returns += ur5e_mdp.get_reward_vector(env).detach()
        final_error = command.metrics["position_error"].detach().clone()
        min_error = torch.minimum(min_error, final_error)
        success = command.metrics["episode_success"].detach().bool()
        hits = ur5e_mdp.r_self_collision(env, SELF_COLLISION_SENSOR, 5.0)
        collision_steps += (hits > 0).float()
        speeds.append(
          torch.norm(robot.data.site_lin_vel_w[:, ee_ids].squeeze(1), dim=-1).detach()
        )

    all_speeds = torch.stack(speeds, dim=0)  # [T, E]
    for i in range(num_envs):
      row = {
        "cap_rad_s": cap,
        "episode_length_s": episode_length_s,
        "action_noise_std": action_noise_std,
        "success_gate_penalty": success_gate_penalty,
        "success_gate_window_steps": success_gate_window_steps,
        "seed": seed,
        "env": i,
        "steps_recorded": len(speeds),
        "success": bool(success[i].item()),
        "final_error": float(final_error[i].item()),
        "min_error": float(min_error[i].item()),
        "ee_speed_p95": float(torch.quantile(all_speeds[:, i], 0.95).item()),
        "ee_speed_max": float(all_speeds[:, i].max().item()),
        "collision_frac": float(collision_steps[i].item() / max(len(speeds), 1)),
        "returns": {
          name: float(episode_returns[i, j].item()) for j, name in enumerate(names)
        },
      }
      rows.append(row)
    env.close()
  return rows


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--caps", nargs="+", type=float, default=[0.2, 0.3, 0.4, 0.5, 0.6])
  ap.add_argument("--episode-lengths", nargs="+", type=float, default=[6.0, 10.0])
  ap.add_argument("--num-envs", type=int, default=16)
  ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45])
  ap.add_argument("--device", default="cpu")
  ap.add_argument(
    "--residual-max-delta",
    type=float,
    default=None,
    metavar="RAD",
    help="Rebuild a bounded residual actor before loading (match the training run).",
  )
  ap.add_argument(
    "--action-noise-std",
    type=float,
    default=0.0,
    metavar="RAD",
    help="Add seeded Gaussian noise to the deterministic action mean (control).",
  )
  ap.add_argument(
    "--success-gate-penalty",
    type=float,
    default=0.0,
    metavar="P",
    help="Subtract P per step outside the success gate (match the training env).",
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
  ap.add_argument("--json-out", type=Path, required=True)
  args = ap.parse_args()

  rows: list[dict] = []
  done: set[tuple[float, float]] = set()
  if args.json_out.exists():
    # Resume after a crash/restart: never rerun a completed cell.
    for row in json.loads(args.json_out.read_text()):
      rows.append(row)
      done.add(
        (float(row["episode_length_s"]), float(row["cap_rad_s"]))
      )
  for length in args.episode_lengths:
    for cap in args.caps:
      if (float(length), float(cap)) in done:
        print(f"skip completed cell T={length:.1f}s cap={cap:.2f}", flush=True)
        continue
      part = _evaluate(
        args.checkpoint,
        cap,
        length,
        args.num_envs,
        args.seeds,
        args.device,
        args.residual_max_delta,
        args.action_noise_std,
        args.success_gate_penalty,
        args.success_gate_threshold,
        args.success_gate_window_steps,
      )
      rows.extend(part)
      # Persist after every (length, cap) so a restart keeps completed cells.
      args.json_out.parent.mkdir(parents=True, exist_ok=True)
      args.json_out.write_text(json.dumps(rows, indent=2) + "\n")
      mean = lambda key: sum(r[key] for r in part) / len(part)
      ret = lambda name: sum(r["returns"][name] for r in part) / len(part)
      print(
        f"T={length:4.1f}s cap={cap:.2f}  success={mean('success'):.3f}  "
        f"err={mean('final_error'):.4f}  retS={ret('success'):7.2f}  "
        f"retE={ret('energy'):8.2f}  retM={ret('smooth'):7.2f}  "
        f"v95={mean('ee_speed_p95'):.3f}",
        flush=True,
      )

  print(f"Wrote {len(rows)} episode rows to {args.json_out}")


if __name__ == "__main__":
  main()
