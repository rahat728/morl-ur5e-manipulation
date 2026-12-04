"""E0 diagnostics: per-step E1 reward traces and final arm posture.

The external review (2026-12-04) flagged that `R_smooth` is almost constant
across episode length and cap. A likely cause is step 0, where the action
history is reset to zero and `r_action_rate = -||a_0 - 0||^2 / 0.01` charges
the full distance of the initial joint target from home. This script records
the individual terms and competing smoothness proxies so that hypothesis can
be checked directly.

It also records the final measured joint configuration and distance from the
home keyframe, which tests the follow-up hypothesis that energy/smooth gains
are mostly a redundant-arm posture shift.

Run from `sim/ur5e_mjlab/`:

    PYTHONPATH=. uv run --with mjlab python diagnose_objectives.py \
        --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_lr03/model_0.pt \
        --cap 0.3 --episode-length-s 10 --num-envs 4 --seeds 42 \
        --json-out /tmp/opencode/e0_bc_trace.json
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
from reaching_env_cfg import COMMAND_NAME, EE_SITE


def _load_actor(
  checkpoint: Path,
  vec: MoVecEnvWrapper,
  device: str,
  seed: int,
  residual_max_delta: float | None = None,
):
  runner_cfg = make_morl_runner_cfg(
    seed=seed,
    steps_per_env=24,
    iterations=1,
    init_std=0.05,
    entropy_coef=0.0,
    experiment_name="e0_diagnostics",
  )
  runner = make_morl_runner(
    vec, runner_cfg, Path("/tmp/opencode/e0_diagnostics"), device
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
  return actor


def _trace(
  checkpoint: Path,
  cap: float,
  episode_length_s: float,
  num_envs: int,
  seed: int,
  device: str,
  residual_max_delta: float | None = None,
) -> tuple[dict, list[dict], list[dict]]:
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
  actor = _load_actor(checkpoint, vec, device, seed, residual_max_delta)

  command = env.command_manager.get_term(COMMAND_NAME)
  robot = env.scene["robot"]
  action_term = env.action_manager.get_term("joint_pos")
  ee_ids = robot.find_sites(EE_SITE)[0]
  names = tuple(env.reward_manager.active_terms)
  home_q = robot.data.default_joint_pos.detach().clone()
  home_target = action_term.limited_target.detach().clone()

  obs, _ = vec.reset()
  returns = torch.zeros(num_envs, len(names), device=device)
  final_error = command.metrics["position_error"].detach().clone()
  min_error = torch.full((num_envs,), float("inf"), device=device)
  success = torch.zeros(num_envs, dtype=torch.bool, device=device)
  final_q = robot.data.joint_pos.detach().clone()
  final_q_minus_home = torch.zeros_like(final_q)
  final_action = torch.zeros(num_envs, 6, device=device)
  final_target = action_term.limited_target.detach().clone()
  prev_qacc = robot.data.joint_acc.detach().clone()
  prev_target = home_target.clone()

  trace: list[dict] = []
  step_count = round(episode_length_s / env.step_dt)

  with torch.no_grad():
    for step in range(step_count):
      actions = actor(
        TensorDict({"actor": obs["actor"]}, batch_size=[num_envs], device=device)
      )
      obs, _, dones, _ = vec.step(actions)
      if bool(torch.any(dones)):
        break

      terms = ur5e_mdp.get_reward_vector(env).detach()
      returns += terms
      raw_action = env.action_manager.action.detach()
      prev_action = env.action_manager.prev_action.detach()
      target = action_term.limited_target.detach()
      qacc = robot.data.joint_acc.detach()
      qvel = robot.data.joint_vel.detach()
      q = robot.data.joint_pos.detach()
      error = command.metrics["position_error"].detach()

      # Candidate penalty magnitudes; all are positive costs *before* the
      # fixed reward scale is applied.
      action_norm_sq = torch.sum(torch.square(raw_action), dim=-1)
      action_diff_sq = torch.sum(torch.square(raw_action - prev_action), dim=-1)
      target_diff_sq = torch.sum(torch.square(target - prev_target), dim=-1)
      qacc_sq = torch.sum(torch.square(qacc), dim=-1)
      qjerk_sq = torch.sum(torch.square((qacc - prev_qacc) / env.step_dt), dim=-1)
      qvel_sq = torch.sum(torch.square(qvel), dim=-1)
      force_sq = torch.sum(
        torch.square(
          robot.data.actuator_force[:, action_term.target_ids]
        ),
        dim=-1,
      )

      trace.append(
        {
          "step": step,
          "success_reward": float(terms[0, 0].item()),
          "energy_reward": float(terms[0, 1].item()),
          "smooth_reward": float(terms[0, 2].item()),
          "action_norm_sq": float(action_norm_sq[0].item()),
          "action_diff_sq": float(action_diff_sq[0].item()),
          "target_diff_sq": float(target_diff_sq[0].item()),
          "qacc_sq": float(qacc_sq[0].item()),
          "qjerk_sq": float(qjerk_sq[0].item()),
          "qvel_sq": float(qvel_sq[0].item()),
          "force_sq": float(force_sq[0].item()),
          "position_error": float(error[0].item()),
        }
      )

      final_error = error.clone()
      min_error = torch.minimum(min_error, final_error)
      success = command.metrics["episode_success"].detach().bool()
      final_q = q.clone()
      final_q_minus_home = (q - home_q).clone()
      final_action = raw_action.clone()
      final_target = target.clone()
      prev_qacc = qacc
      prev_target = target

  steps_recorded = len(trace)
  step0_abs_smooth = abs(trace[0]["smooth_reward"]) if trace else 0.0
  total_abs_smooth = sum(abs(row["smooth_reward"]) for row in trace)
  first3_abs_smooth = sum(abs(row["smooth_reward"]) for row in trace[:3])
  summary = {
    "checkpoint": str(checkpoint),
    "cap_rad_s": cap,
    "episode_length_s": episode_length_s,
    "seed": seed,
    "num_envs": num_envs,
    "steps_recorded": steps_recorded,
    "success": int(success.sum().item()),
    "success_rate": float(success.float().mean().item()),
    "final_error_mean": float(final_error.mean().item()),
    "min_error_mean": float(min_error.mean().item()),
    "returns": {
      name: float(returns[:, i].mean().item()) for i, name in enumerate(names)
    },
    "smooth_step0_abs_fraction": (
      step0_abs_smooth / total_abs_smooth if total_abs_smooth else float("nan")
    ),
    "smooth_first3_abs_fraction": (
      first3_abs_smooth / total_abs_smooth if total_abs_smooth else float("nan")
    ),
    "smooth_step0_reward_mean": (
      float(sum(row["smooth_reward"] for row in trace[:1]) / max(len(trace[:1]), 1))
      if trace
      else float("nan")
    ),
    "smooth_per_step_after_step0_mean": (
      float(
        sum(row["smooth_reward"] for row in trace[1:])
        / max(len(trace) - 1, 1)
      )
      if len(trace) > 1
      else float("nan")
    ),
    "action_norm_sq_step0_mean": (
      float(sum(row["action_norm_sq"] for row in trace[:1]))
      if trace
      else float("nan")
    ),
    "action_diff_sq_after_step0_mean": (
      float(
        sum(row["action_diff_sq"] for row in trace[1:])
        / max(len(trace) - 1, 1)
      )
      if len(trace) > 1
      else float("nan")
    ),
    "qacc_sq_mean": (
      float(sum(row["qacc_sq"] for row in trace) / len(trace))
      if trace
      else float("nan")
    ),
    "qjerk_sq_mean": (
      float(sum(row["qjerk_sq"] for row in trace) / len(trace))
      if trace
      else float("nan")
    ),
    "final_q_minus_home_l2_mean": float(
      torch.linalg.vector_norm(final_q_minus_home, dim=-1).mean().item()
    ),
    "final_action_l2_mean": float(
      torch.linalg.vector_norm(final_action, dim=-1).mean().item()
    ),
  }

  episodes: list[dict] = []
  for i in range(num_envs):
    episodes.append(
      {
        "seed": seed,
        "env": i,
        "success": bool(success[i].item()),
        "final_error": float(final_error[i].item()),
        "min_error": float(min_error[i].item()),
        "final_q_minus_home": final_q_minus_home[i].cpu().tolist(),
        "final_q_minus_home_l2": float(
          torch.linalg.vector_norm(final_q_minus_home[i]).item()
        ),
        "final_action": final_action[i].cpu().tolist(),
        "final_target": final_target[i].cpu().tolist(),
        "final_ee": robot.data.site_pos_w[i, ee_ids].squeeze(0).cpu().tolist(),
        "target_position": command.target_pos[i].cpu().tolist(),
      }
    )

  env.close()
  return summary, trace, episodes


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--cap", type=float, default=0.3)
  ap.add_argument("--episode-length-s", type=float, default=10.0)
  ap.add_argument("--num-envs", type=int, default=4)
  ap.add_argument("--seeds", nargs="+", type=int, default=[42])
  ap.add_argument("--device", default="cpu")
  ap.add_argument(
    "--residual-max-delta",
    type=float,
    default=None,
    metavar="RAD",
    help="Rebuild a bounded residual actor before loading (match the training run).",
  )
  ap.add_argument("--json-out", type=Path, required=True)
  args = ap.parse_args()

  summaries: list[dict] = []
  traces: list[dict] = []
  episodes: list[dict] = []
  for seed in args.seeds:
    summary, trace, rows = _trace(
      args.checkpoint,
      args.cap,
      args.episode_length_s,
      args.num_envs,
      seed,
      args.device,
      args.residual_max_delta,
    )
    summaries.append(summary)
    episodes.extend(rows)
    if not traces:
      traces = trace

  payload = {
    "checkpoint": str(args.checkpoint),
    "cap_rad_s": args.cap,
    "episode_length_s": args.episode_length_s,
    "summaries": summaries,
    "trace_seed": args.seeds[0],
    "trace_env": 0,
    "trace": traces,
    "episodes": episodes,
  }
  args.json_out.parent.mkdir(parents=True, exist_ok=True)
  args.json_out.write_text(json.dumps(payload, indent=2) + "\n")

  s = summaries[0]
  print(f"checkpoint: {args.checkpoint}")
  print(
    f"seed={s['seed']} envs={s['num_envs']} steps={s['steps_recorded']} "
    f"success={s['success_rate']:.3f} err={s['final_error_mean']:.4f}"
  )
  print(
    "returns: "
    + " ".join(f"{k}={v:+.2f}" for k, v in s["returns"].items())
  )
  print(
    f"smooth step0 fraction={s['smooth_step0_abs_fraction']:.3f} "
    f"first3 fraction={s['smooth_first3_abs_fraction']:.3f}"
  )
  print(
    f"action_norm_sq step0={s['action_norm_sq_step0_mean']:.4f} "
    f"qacc_sq mean={s['qacc_sq_mean']:.3f} "
    f"qjerk_sq mean={s['qjerk_sq_mean']:.3f} "
    f"|q-home| final={s['final_q_minus_home_l2_mean']:.3f}"
  )
  print("first 5 steps (env 0):")
  for row in traces[:5]:
    print(
      f"  t={row['step']:3d} rS={row['success_reward']:+.4f} "
      f"rE={row['energy_reward']:+.4f} rM={row['smooth_reward']:+10.4f} "
      f"|a|^2={row['action_norm_sq']:.4f} |da|^2={row['action_diff_sq']:.6f} "
      f"|qdd|^2={row['qacc_sq']:.3f} err={row['position_error']:.4f}"
    )
  print(f"Wrote {args.json_out}")


if __name__ == "__main__":
  main()
