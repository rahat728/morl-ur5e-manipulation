"""Scripted IK posture census: does the redundant arm admit an effort trade-off?

The MORL story needs the environment to contain a real trade-off. This script
tests the cheapest version of that question without training: for a fixed,
reachable target it generates distinct feasible postures (an explicit
null-space walk, not just different IK seeds — the minimum-norm solution is
unique, so seeds alone collapse to one pose), then runs the same 10 s episode
for each posture in the real environment and records the three objectives.

Because every posture reaches the same end-effector target, any spread in
effort is a *redundancy* effect, not a speed or accuracy effect. This is a
census, not a Pareto front: it reports the achievable effort/smoothness values
and how many non-dominated pairs exist, nothing more.

Pre-registered criterion (docs/RECORD.md §27.23, written before the run):

    PASS requires, over the sampled targets:
      1. at least one target whose effort spread across feasible postures
         exceeds the 0.74 band (the noise-matched control in §27.19), and
      2. at least one non-dominated (effort, smoothness) pair among postures
         for the same target — i.e. the two axes actually conflict.

    A failed census means the reward pair does not describe a trade-off the
    arm can express, so scaling the learner would not help.

Run from sim/ur5e_mjlab/:

    PYTHONPATH=. uv run --with mjlab python ik_posture_census.py \
        --targets 4 --seed 7 --json-out /tmp/opencode/ik_posture_census.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

import mdp as ur5e_mdp
from generate_ik_demos import IkSolver
from morl import MoVecEnvWrapper, make_morl_env_cfg
from reaching_env_cfg import ACTION_SCALE, COMMAND_NAME, SELF_COLLISION_SENSOR
from ur5e_constants import UR5E_ACTUATOR_FORCE_LIMITS

EFFORT_BAND = 0.74
DISTINCT_RAD = 0.20
IK_TOL = 0.01
# 0.3 rad/s = 0.006 rad/step; a 10 s episode has 500 steps, so ~2.4 rad of
# travel still leaves time to settle. Beyond that the posture is not
# expressible inside one episode at this cap.
MAX_JOINT_DELTA = 2.4

# Posture references for the null-space walk. These are joint-space directions
# to pull the arm toward while the end effector stays on the target; they do
# not have to be feasible or reach the target themselves.
POSTURE_REFS = (
  (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
  (0.5, 0.3, 0.0, 0.0, 0.0, 0.0),
  (-0.5, -0.3, 0.0, 0.0, 0.0, 0.0),
  (0.0, 0.5, -0.4, 0.0, 0.0, 0.0),
  (0.0, -0.5, 0.4, 0.0, 0.0, 0.0),
  (0.0, 0.0, 0.0, 0.6, 0.6, 0.0),
  (0.0, 0.0, 0.0, -0.6, -0.6, 0.8),
)


def _distinct(q: np.ndarray, kept: list[np.ndarray]) -> bool:
  return all(float(np.max(np.abs(q - k))) >= DISTINCT_RAD for k in kept)


def _nullspace_walk(
  solver: IkSolver,
  q_start: np.ndarray,
  ref: np.ndarray,
  target: np.ndarray,
  gain: float = 0.15,
  iters: int = 60,
  max_step: float = 0.05,
) -> tuple[np.ndarray, float]:
  """Slide along the null space toward `ref`, then re-satisfy the position."""
  q = q_start.copy()
  jac = np.zeros((3, solver.model.nv))
  for _ in range(iters):
    solver.data.qpos[:] = q
    mujoco.mj_forward(solver.model, solver.data)
    mujoco.mj_jacSite(solver.model, solver.data, jac, None, solver.site_id)
    hessian = jac @ jac.T + 0.05**2 * np.eye(3)
    pinv = jac.T @ np.linalg.inv(hessian)
    null = np.eye(solver.nq) - pinv @ jac
    step = np.clip(gain * (null @ (ref - q)), -max_step, max_step)
    q = np.clip(q + step, solver.q_min, solver.q_max)
  return solver.solve_one(
    q, target, max_iters=200, tol=1e-3, damping=0.05,
    posture_gain=0.0, max_step=0.2,
  )[:2]


def _static_effort(solver: IkSolver, q: np.ndarray) -> float:
  """Holding effort at rest: the torque the servo must supply, per §27.15."""
  solver.data.qpos[:] = q
  solver.data.qvel[:] = 0.0
  mujoco.mj_forward(solver.model, solver.data)
  bias = np.asarray(solver.data.qfrc_bias[: solver.nq])
  return float(np.sum((bias / UR5E_ACTUATOR_FORCE_LIMITS) ** 2))


def _run_posture(
  vec: MoVecEnvWrapper,
  env,
  q_home: np.ndarray,
  q_goal: np.ndarray,
  target_world: np.ndarray,
  steps: int,
  cap: float,
) -> dict:
  command = env.command_manager.get_term(COMMAND_NAME)
  obs, _ = vec.reset()
  command.target_pos[:] = torch.as_tensor(
    target_world, dtype=torch.float32, device=command.target_pos.device
  )

  # The policy output is an absolute joint target offset from home, and the
  # rate limiter caps how fast the applied target may move. Ramp the reference
  # at the cap so the commanded target is reachable within the episode.
  q_cmd = q_home.copy()
  max_step = float(env.step_dt) * cap

  returns = torch.zeros(3)
  collision_steps = 0.0
  used = 0
  success = 0.0
  final_error = float("nan")
  q_final = q_home.copy()
  robot = env.scene["robot"]
  for _ in range(steps):
    q_cmd = q_cmd + np.clip(q_goal - q_cmd, -max_step, max_step)
    action = torch.as_tensor(
      (q_cmd - q_home) / ACTION_SCALE, dtype=torch.float32
    ).unsqueeze(0)
    obs, _, dones, _ = vec.step(action.expand(env.num_envs, -1))
    # A timeout auto-resets before `vec.step` returns, so the post-step metrics
    # and joint state describe the next episode. Keep the last valid step.
    if bool(torch.any(dones)):
      break
    returns += ur5e_mdp.get_reward_vector(env).detach().mean(dim=0).cpu()
    hits = ur5e_mdp.r_self_collision(env, SELF_COLLISION_SENSOR, 5.0)
    collision_steps += float((hits > 0).sum().item()) / env.num_envs
    success = float(command.metrics["episode_success"].float().mean().item())
    final_error = float(command.metrics["position_error"].mean().item())
    q_final = robot.data.joint_pos[0].detach().cpu().numpy()[:6].copy()
    used += 1

  return {
    "steps": used,
    "success": success,
    "final_error": final_error,
    "effort": float(returns[1].item()),
    "smooth": float(returns[2].item()),
    "collision_frac": collision_steps / max(used, 1),
    "q_final": [round(float(x), 4) for x in q_final],
    "tracking_error": float(np.max(np.abs(q_final - q_goal))),
  }


def _non_dominated(postures: list[dict]) -> int:
  """Pairs where one posture is cheaper on effort but costlier on smoothness."""
  count = 0
  for i, a in enumerate(postures):
    for b in postures[i + 1:]:
      ea, sa = -a["effort"], -a["smooth"]
      eb, sb = -b["effort"], -b["smooth"]
      if (ea < eb and sa > sb) or (eb < ea and sb > sa):
        count += 1
  return count


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--targets", type=int, default=4)
  ap.add_argument("--seed", type=int, default=7)
  ap.add_argument("--cap", type=float, default=0.3)
  ap.add_argument("--episode-length", type=float, default=10.0)
  ap.add_argument("--json-out", type=Path, default=None)
  args = ap.parse_args()

  from mjlab.envs import ManagerBasedRlEnv

  cfg = make_morl_env_cfg(
    1,
    play=True,
    action_rate_limit_rad_s=args.cap,
    success_mode="final",
    episode_length_s=args.episode_length,
  )
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env.seed(args.seed)
  vec = MoVecEnvWrapper(env)
  steps = round(args.episode_length / env.step_dt)

  solver = IkSolver()
  robot = env.scene["robot"]
  q_home = robot.data.default_joint_pos[0].detach().cpu().numpy().copy()
  command = env.command_manager.get_term(COMMAND_NAME)

  targets_out: list[dict] = []
  for t in range(args.targets):
    obs, _ = vec.reset()
    target_world = command.target_pos[0].detach().cpu().numpy().copy()

    base, base_err, _ = solver.solve_one(
      q_home.copy(), target_world, max_iters=300, tol=1e-3,
      damping=0.05, posture_gain=0.0, max_step=0.25,
    )
    candidates: list[np.ndarray] = []
    if base_err <= IK_TOL and float(np.max(np.abs(base - q_home))) <= MAX_JOINT_DELTA:
      candidates.append(base)
    for off in POSTURE_REFS:
      ref = np.clip(q_home + np.asarray(off), solver.q_min, solver.q_max)
      q, err = _nullspace_walk(solver, base, ref, target_world)
      if err > IK_TOL or float(np.max(np.abs(q - q_home))) > MAX_JOINT_DELTA:
        continue
      if _distinct(q, candidates):
        candidates.append(q)

    postures: list[dict] = []
    for q_goal in candidates:
      row = _run_posture(
        vec, env, q_home, q_goal, target_world, steps, args.cap
      )
      row["q"] = [round(float(x), 4) for x in q_goal]
      row["static_effort"] = _static_effort(solver, q_goal)
      postures.append(row)
      print(
        f"  target {t + 1} posture {len(postures)}: "
        f"effort {row['effort']:.2f} smooth {row['smooth']:.2f} "
        f"success {row['success']:.2f} err {row['final_error']:.3f} "
        f"track {row['tracking_error']:.3f} collisions {row['collision_frac']:.3f}",
        flush=True,
      )

    feasible = [p for p in postures if p["collision_frac"] == 0.0 and p["success"] >= 0.9]
    efforts = [p["effort"] for p in feasible]
    target_row = {
      "target_world": [round(float(x), 4) for x in target_world],
      "n_postures": len(postures),
      "n_feasible": len(feasible),
      "efforts": efforts,
      "effort_spread": float(max(efforts) - min(efforts)) if efforts else 0.0,
      "non_dominated_pairs": _non_dominated(feasible),
      "postures": postures,
    }
    targets_out.append(target_row)
    print(
      f"target {t + 1}: {len(feasible)}/{len(postures)} feasible, "
      f"effort spread {target_row['effort_spread']:.2f}, "
      f"non-dominated pairs {target_row['non_dominated_pairs']}",
      flush=True,
    )

  spreads = [row["effort_spread"] for row in targets_out]
  pairs = sum(row["non_dominated_pairs"] for row in targets_out)
  summary = {
    "targets": args.targets,
    "seed": args.seed,
    "cap_rad_s": args.cap,
    "episode_length_s": args.episode_length,
    "effort_band": EFFORT_BAND,
    "max_effort_spread": max(spreads) if spreads else 0.0,
    "median_effort_spread": float(np.median(spreads)) if spreads else 0.0,
    "targets_with_spread_above_band": int(sum(s > EFFORT_BAND for s in spreads)),
    "non_dominated_pairs": pairs,
    "criterion": {
      "spread_above_band": (max(spreads) if spreads else 0.0) > EFFORT_BAND,
      "has_non_dominated_pair": pairs > 0,
      "pass": (max(spreads) if spreads else 0.0) > EFFORT_BAND and pairs > 0,
    },
  }
  payload = {"summary": summary, "targets": targets_out}
  if args.json_out:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2))
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
