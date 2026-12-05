"""Measure the residual shift `Δμ = π(x) − π_BC(x)` along evaluation rollouts.

Needed for the noise-matched control: the frozen BC policy is evaluated with
Gaussian action noise whose per-joint standard deviation equals the RMS of the
learned residual shift. This script records that shift on the same seeds and
caps used by `evaluate_bc_sweep.py`, so the control is matched to the policy it
is compared against instead of being chosen by hand.

Run from `sim/ur5e_mjlab/`:

    PYTHONPATH=. uv run --with mjlab python measure_residual_shift.py \
        --checkpoint .../model_50.pt --residual-max-delta 0.5 \
        --json-out /tmp/opencode/residual_shift.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from tensordict import TensorDict

from morl import MoVecEnvWrapper, make_morl_env_cfg, make_morl_runner, make_morl_runner_cfg


def measure(
  checkpoint: Path,
  residual_max_delta: float,
  cap: float,
  episode_length_s: float,
  num_envs: int,
  seeds: list[int],
  device: str,
) -> list[dict]:
  rows: list[dict] = []
  for seed in seeds:
    cfg = make_morl_env_cfg(
      num_envs,
      play=True,
      action_rate_limit_rad_s=cap,
      success_mode="final",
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
      experiment_name="residual_shift",
    )
    runner = make_morl_runner(vec, runner_cfg, Path("/tmp/opencode/residual_shift"), device)
    runner.alg.enable_residual(residual_max_delta)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    actor = runner.alg._raw_actor
    actor.eval()
    residual = actor.mlp

    obs, _ = vec.reset()
    steps = round(episode_length_s / env.step_dt)
    delta_sq_sum = torch.zeros(num_envs, device=device)
    base_sq_sum = torch.zeros(num_envs, device=device)
    delta_max = torch.zeros(num_envs, device=device)
    counts = torch.zeros(num_envs, device=device)

    with torch.no_grad():
      for _ in range(steps):
        latent = obs["actor"]
        action = actor(TensorDict({"actor": latent}, batch_size=[num_envs]))
        base = residual.base(latent)
        delta = action - base
        delta_sq_sum += (delta**2).sum(dim=-1)
        base_sq_sum += (base**2).sum(dim=-1)
        delta_max = torch.maximum(delta_max, delta.abs().amax(dim=-1))
        counts += 1
        obs, _, dones, _ = vec.step(action)
        if bool(torch.any(dones)):
          break

    for i in range(num_envs):
      n = max(int(counts[i].item()), 1)
      delta_rms = float(torch.sqrt(delta_sq_sum[i] / (n * action.shape[-1])).item())
      base_rms = float(torch.sqrt(base_sq_sum[i] / (n * action.shape[-1])).item())
      rows.append(
        {
          "seed": seed,
          "env": i,
          "cap_rad_s": cap,
          "episode_length_s": episode_length_s,
          "residual_max_delta": residual_max_delta,
          "steps_recorded": n,
          "delta_rms_per_joint": delta_rms,
          "delta_mean_norm": float(torch.sqrt(delta_sq_sum[i] / n).item()),
          "delta_max_abs": float(delta_max[i].item()),
          "base_rms_per_joint": base_rms,
        }
      )
    env.close()
  return rows


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--residual-max-delta", type=float, required=True)
  ap.add_argument("--caps", nargs="+", type=float, default=[0.3])
  ap.add_argument("--episode-lengths", nargs="+", type=float, default=[10.0])
  ap.add_argument("--num-envs", type=int, default=16)
  ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45])
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--json-out", type=Path, required=True)
  args = ap.parse_args()

  rows: list[dict] = []
  if args.json_out.exists():
    rows = json.loads(args.json_out.read_text())
  done = {(r["episode_length_s"], r["cap_rad_s"]) for r in rows}
  for length in args.episode_lengths:
    for cap in args.caps:
      if (float(length), float(cap)) in done:
        print(f"skip completed cell T={length:.1f}s cap={cap:.2f}", flush=True)
        continue
      rows.extend(measure(args.checkpoint, args.residual_max_delta, cap, length, args.num_envs, args.seeds, args.device))
      args.json_out.write_text(json.dumps(rows, indent=1))
  rms = sum(r["delta_rms_per_joint"] ** 2 for r in rows) / len(rows)
  norm = sum(r["delta_mean_norm"] for r in rows) / len(rows)
  print(f"rows={len(rows)} matched action-noise std (pooled per-joint RMS)={rms**0.5:.6f}")
  print(f"mean per-step ||Δμ|| = {norm:.6f} rad")
  print(f"mean max|Δμ| = {sum(r['delta_max_abs'] for r in rows)/len(rows):.4f} rad")
  print(f"wrote {args.json_out}")


if __name__ == "__main__":
  main()
