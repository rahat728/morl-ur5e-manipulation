"""Scripted IK posture census: does the redundant arm admit an effort trade-off?

The MORL story needs the environment to contain a real trade-off. This script
tests the cheapest possible version of that question without training: for a
fixed, reachable target, solve IK from several joint-seed basins into distinct
feasible postures, then run the same 500-step episode for each posture in the
real environment and record the three objectives.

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
from reaching_env_cfg import (
  ACTION_SCALE,
  COMMAND_NAME,
  EPISODE_LENGTH_S,
  SELF_COLLISION_SENSOR,
)
from ur5e_constants import UR5E_ACTUATOR_FORCE_LIMITS

EFFORT_BAND = 0.74
DISTINCT_RAD = 0.20
IK_TOL = 0.01

# Joint-space offsets used as IK starting basins. A 3-D position task on a
# 6-DOF arm has a 3-D null space, so different basins converge to genuinely
# different postures rather than to the same local solution.
BASINS = (
  (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
  (0.7, 0.0, 0.0, 0.0, 0.0, 0.0),
  (-0.7, 0.3, 0.0, 0.0, 0.0, 0.0),
  (0.0, -0.5, 0.4, 0.0, 0.0, 0.0),
  (0.0, 0.5, -0.4, 0.0, 0.0, 0.0),
  (0.0, 0.0, 0.0, 0.7, 0.6, 0.0),
  (0.0, 0.0, 0.0, -0.7, -0.6, 1.0),
)


def _distinct(q: np.ndarray, kept: list[np.ndarray]) -> bool:
  return all(float(np.max(np.abs(q - k))) >= DISTINCT_RAD for k in kept)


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
) -> dict:
  command = env.command_manager.get_term(COMMAND_NAME)
  obs, _ = vec.reset()
  command.target_pos[:] = torch.as_tensor(
    target_world, dtype=torch.float32, device=command.target_pos.device
  )
  action = torch.as_tensor(
    (q_goal - q_home) / ACTION_SCALE, dtype=torch.float32
  ).unsqueeze(0)

  returns = torch.zeros(3)
  collision_steps = 0.0
  used = 0
  for _ in range(steps):
    obs, _, dones, _ = vec.step(action.expand(env.num_envs, -1))
    if bool(torch.any(dones)):
      break
    returns += ur5e_mdp.get_reward_vector(env).detach().mean(dim=0).cpu()
    hits = ur5e_mdp.r_self_collision(env, SELF_COLLISION_SENSOR, 5.0)
    collision_steps += float((hits > 0).sum().item()) / env.num_envs
    used += 1

  return {
    "steps": used,
    "success": float(command.metrics["episode_success"].float().mean().item()),
    "final_error": float(command.metrics["position_error"].mean().item()),
    "effort": float(returns[1].item()),
    "smooth": float(returns[2].item()),
    "collision_frac": collision_steps / max(used, 1),
  }


def _non_dominated(postures: list[dict]) -> int:
  """Count pairs where one posture is cheaper on effort but costlier on smooth."""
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
  ap.add_argument("--episode-length", type=float, default=EPISODE_LENGTH_S)
  ap.add_argument("--json-out", type=Path, default=None)
  args = ap.parse_args()

  cfg = make_morl_env_cfg(
    1,
    play=True,
    action_rate_limit_rad_s=args.cap,
    success_mode="final",
    episode_length_s=args.episode_length,
  )
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env.seed(args.seed)
  vec = MoVecEnvWrapper(env)
  steps = round(args.episode_length / env.step_dt)

  solver = IkSolver()
  robot = env.scene["robot"]
  q_home = robot.data.default_joint_pos[0].detach().cpu().numpy().copy()
  origins = env.scene.env_origins[0].detach().cpu().numpy()

  command = env.command_manager.get_term(COMMAND_NAME)
  targets_out: list[dict] = []

  for t in range(args.targets):
    obs, _ = vec.reset()
    target_world = command.target_pos[0].detach().cpu().numpy().copy()
    target_b = target_world - origins

    postures: list[dict] = []
    kept: list[np.ndarray] = []
    for offset in BASINS:
      q_init = np.clip(q_home + np.asarray(offset), solver.q_min, solver.q_max)
      q_goal, ik_err, _ = solver.solve_one(
        q_init,
        target_b,
        max_iters=300,
        tol=1e-3,
        damping=0.05,
        posture_gain=0.0,
        max_step=0.25,
      )
      if ik_err > IK_TOL or not _distinct(q_goal, kept):
        continue
      kept.append(q_goal)
      row = _run_posture(vec, env, q_home, q_goal, target_world, steps)
      row["q"] = [round(float(x), 4) for x in q_goal]
      row["ik_error"] = ik_err
      row["static_effort"] = _static_effort(solver, q_goal)
      postures.append(row)
      print(
        f"  target {t + 1} posture {len(postures)}: "
        f"effort {row['effort']:.2f} smooth {row['smooth']:.2f} "
        f"success {row['success']:.2f} err {row['final_error']:.3f} "
        f"collisions {row['collision_frac']:.3f}",
        flush=True,
      )

    feasible = [p for p in postures if p["collision_frac"] == 0.0]
    efforts = [p["effort"] for p in feasible]
    target_row = {
      "target_world": [round(float(x), 4) for x in target_world],
      "n_postures": len(postures),
      "n_feasible": len(feasible),
      "success": [p["success"] for p in postures],
      "efforts": efforts,
      "effort_spread": float(max(efforts) - min(efforts)) if efforts else 0.0,
      "non_dominated_pairs": _non_dominated(feasible),
      "postures": postures,
    }
    targets_out.append(target_row)
    print(
      f"target {t + 1}: {len(feasible)} feasible postures, "
      f"effort spread {target_row['effort_spread']:.2f}, "
      f"non-dominated pairs {target_row['non_dominated_pairs']}",
      flush=True,
    )

  spreads = [row["effort_spread"] for row in targets_out]
  dominated = sum(row["non_dominated_pairs"] for row in targets_out)
  summary = {
    "targets": args.targets,
    "seed": args.seed,
    "cap_rad_s": args.cap,
    "episode_length_s": args.episode_length,
    "effort_band": EFFORT_BAND,
    "max_effort_spread": max(spreads) if spreads else 0.0,
    "median_effort_spread": float(np.median(spreads)) if spreads else 0.0,
    "targets_with_spread_above_band": sum(s > EFFORT_BAND for s in spreads),
    "non_dominated_pairs": dominated,
    "criterion": {
      "spread_above_band": (max(spreads) if spreads else 0.0) > EFFORT_BAND,
      "has_non_dominated_pair": dominated > 0,
      "pass": (max(spreads) if spreads else 0.0) > EFFORT_BAND and dominated > 0,
    },
  }
  payload = {"summary": summary, "targets": targets_out}
  if args.json_out:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2))
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
