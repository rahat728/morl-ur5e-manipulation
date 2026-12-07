"""Generate closed-loop IK demonstrations for the UR5e reaching task.

At every policy step the "expert" solves position-only IK from the robot's
current joint state to the current target, then emits the corresponding
joint-position action. The resulting (observation, action) pairs are saved
for behavior-cloning pretraining in `behavior_clone.py`.

Run from sim/ur5e_mjlab/:

    uv run --with mjlab python generate_ik_demos.py \
        --episodes 20 --steps-per-episode 120 --num-envs 16 \
        --output /home/rahat/log/rsl_rl/ur5e_demos/fixed_target.pt \
        --fixed-target
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

import mdp as ur5e_mdp
from reaching_env_cfg import ACTION_SCALE, COMMAND_NAME, SELF_COLLISION_SENSOR
from single_objective_setup import make_env_cfg
from ur5e_constants import get_ur5e_robot_cfg


class IkSolver:
  """Damped least-squares position IK on a standalone UR5e MuJoCo model."""

  def __init__(self) -> None:
    robot = Entity(get_ur5e_robot_cfg())
    self.model = robot.compile()
    self.data = mujoco.MjData(self.model)
    self.site_id = mujoco.mj_name2id(
      self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site"
    )
    if self.site_id < 0:
      self.site_id = mujoco.mj_name2id(
        self.model, mujoco.mjtObj.mjOBJ_SITE, "robot/attachment_site"
      )
    if self.site_id < 0:
      raise RuntimeError("Could not find the UR5e attachment_site")

    self.nq = self.model.nq
    home_kf = next(
      (i for i in range(self.model.nkey) if self.model.key(i).name == "home"), 0
    )
    mujoco.mj_resetDataKeyframe(self.model, self.data, home_kf)
    self.q_home = self.data.qpos.copy()

    # mjlab clamps position targets to 90% of the configured joint range.
    ranges = self.model.jnt_range[:, :2].copy()
    centers = 0.5 * (ranges[:, 0] + ranges[:, 1])
    half_widths = 0.45 * (ranges[:, 1] - ranges[:, 0])
    self.q_min = centers - half_widths
    self.q_max = centers + half_widths
    # Unlimited joints in MuJoCo use [0, 0]; treat those as truly unlimited.
    unlimited = (ranges[:, 1] - ranges[:, 0]) <= 0.0
    self.q_min[unlimited] = -np.inf
    self.q_max[unlimited] = np.inf

  def _wrap_to_nearest(self, q: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """Pick the equivalent 2*pi-wrapped angle closest to the current pose."""
    out = q.copy()
    for j in range(self.nq):
      if np.isinf(self.q_min[j]) or np.isinf(self.q_max[j]):
        while out[j] - q_ref[j] > np.pi:
          out[j] -= 2.0 * np.pi
        while out[j] - q_ref[j] < -np.pi:
          out[j] += 2.0 * np.pi
      out[j] = float(np.clip(out[j], self.q_min[j], self.q_max[j]))
    return out

  def solve_one(
    self,
    q_init: np.ndarray,
    target: np.ndarray,
    *,
    max_iters: int,
    tol: float,
    damping: float,
    posture_gain: float,
    max_step: float,
    posture_ref: np.ndarray | None = None,
  ) -> tuple[np.ndarray, float, int]:
    q = np.clip(q_init.copy(), self.q_min, self.q_max)
    jac = np.zeros((3, self.model.nv))
    used_iters = 0

    for it in range(max_iters):
      self.data.qpos[:] = q
      mujoco.mj_forward(self.model, self.data)
      error = target - np.asarray(self.data.site_xpos[self.site_id])
      err_norm = float(np.linalg.norm(error))
      if err_norm < tol:
        used_iters = it
        break

      mujoco.mj_jacSite(self.model, self.data, jac, None, self.site_id)
      hessian = jac @ jac.T + damping**2 * np.eye(3)
      step = jac.T @ np.linalg.solve(hessian, error)

      if posture_gain > 0.0:
        # Small null-space bias towards home keeps the arm out of folded
        # configurations without moving the end effector at the solution.
        pinv = jac.T @ np.linalg.inv(hessian)
        nullspace = np.eye(self.nq) - pinv @ jac
        ref = self.q_home if posture_ref is None else posture_ref
        step += posture_gain * (nullspace @ (ref - q))

      step = np.clip(step, -max_step, max_step)
      q = np.clip(q + step, self.q_min, self.q_max)
      used_iters = it + 1

    self.data.qpos[:] = q
    mujoco.mj_forward(self.model, self.data)
    final_error = float(
      np.linalg.norm(target - np.asarray(self.data.site_xpos[self.site_id]))
    )
    return self._wrap_to_nearest(q, q_init), final_error, used_iters


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--episodes", type=int, default=20)
  ap.add_argument("--steps-per-episode", type=int, default=120)
  ap.add_argument("--num-envs", type=int, default=16)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument(
    "--output",
    type=Path,
    default=Path("/home/rahat/log/rsl_rl/ur5e_demos/random_target.pt"),
  )
  ap.add_argument(
    "--fixed-target",
    action="store_true",
    help="Demonstrate only the fixed gate target (0.4, 0.0, 0.3).",
  )
  ap.add_argument("--ik-iters", type=int, default=25)
  ap.add_argument("--ik-tol", type=float, default=1e-4)
  ap.add_argument("--ik-damping", type=float, default=0.05)
  ap.add_argument("--posture-gain", type=float, default=0.02)
  ap.add_argument("--ik-max-step", type=float, default=0.2)
  ap.add_argument("--force-threshold", type=float, default=5.0)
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
    help="Episode success criterion recorded in the demo metadata.",
  )
  ap.add_argument("--success-dwell-steps", type=int, default=20)
  ap.add_argument("--episode-length-s", type=float, default=6.0)
  args = ap.parse_args()

  cfg = make_env_cfg(
    "success",
    args.num_envs,
    fixed_target=args.fixed_target,
    action_rate_limit_rad_s=args.action_rate_limit,
    success_mode=args.success_mode,
    success_dwell_steps=args.success_dwell_steps,
    episode_length_s=args.episode_length_s,
  )
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env.seed(args.seed)
  vec = RslRlVecEnvWrapper(env)
  robot = env.scene["robot"]
  q_home = robot.data.default_joint_pos[0].detach().cpu().numpy()
  command = env.command_manager.get_term(COMMAND_NAME)
  solver = IkSolver()

  obs_chunks: list[torch.Tensor] = []
  action_chunks: list[torch.Tensor] = []
  target_chunks: list[torch.Tensor] = []
  q_chunks: list[torch.Tensor] = []
  q_goal_chunks: list[torch.Tensor] = []
  ik_error_chunks: list[torch.Tensor] = []
  skipped = 0
  total = 0

  print(
    f"Generating {args.episodes} episodes x {args.steps_per_episode} steps "
    f"x {args.num_envs} envs -> {args.output}",
    flush=True,
  )

  for ep in range(args.episodes):
    obs, _ = vec.reset()
    ep_errors: list[float] = []
    track_errors: list[float] = []

    for _ in range(args.steps_per_episode):
      q = env.sim.data.qpos[:, :6].detach().cpu().numpy()
      target_b = (
        command.target_pos - env.scene.env_origins
      ).detach().cpu().numpy()
      q_goal = np.empty_like(q)
      ik_errors = np.empty(q.shape[0])
      for i in range(q.shape[0]):
        q_goal[i], ik_errors[i], _ = solver.solve_one(
          q[i],
          target_b[i],
          max_iters=args.ik_iters,
          tol=args.ik_tol,
          damping=args.ik_damping,
          posture_gain=args.posture_gain,
          max_step=args.ik_max_step,
        )
      ep_errors.append(float(ik_errors.mean()))

      actions = torch.as_tensor(
        (q_goal - q_home) / ACTION_SCALE, dtype=torch.float32, device=args.device
      )
      next_obs, _, dones, _ = vec.step(actions)

      track_errors.append(
        float(command.metrics["position_error"].detach().mean().item())
      )
      collisions = ur5e_mdp.r_self_collision(
        env, SELF_COLLISION_SENSOR, args.force_threshold
      )
      keep = (collisions == 0).detach().cpu()
      skipped += int((~keep).sum().item())
      total += int(keep.numel())

      obs_cpu = obs["actor"].detach().cpu()
      act_cpu = actions.detach().cpu()
      target_cpu = torch.as_tensor(target_b, dtype=torch.float32)
      q_cpu = torch.as_tensor(q, dtype=torch.float32)
      q_goal_cpu = torch.as_tensor(q_goal, dtype=torch.float32)
      err_cpu = torch.as_tensor(ik_errors, dtype=torch.float32)

      obs_chunks.append(obs_cpu[keep])
      action_chunks.append(act_cpu[keep])
      target_chunks.append(target_cpu[keep])
      q_chunks.append(q_cpu[keep])
      q_goal_chunks.append(q_goal_cpu[keep])
      ik_error_chunks.append(err_cpu[keep])

      if bool(torch.any(dones)):
        obs, _ = vec.reset()
        break
      obs = next_obs

    print(
      f"  episode {ep + 1:2d}/{args.episodes}: "
      f"IK error {np.mean(ep_errors):.4f} m, "
      f"tracking error {np.mean(track_errors):.4f} m, "
      f"skipped {skipped}/{total} collision steps",
      flush=True,
    )

  payload = {
    "obs": torch.cat(obs_chunks, dim=0),
    "actions": torch.cat(action_chunks, dim=0),
    "target_pos_b": torch.cat(target_chunks, dim=0),
    "joint_pos": torch.cat(q_chunks, dim=0),
    "expert_joint_goal": torch.cat(q_goal_chunks, dim=0),
    "ik_error": torch.cat(ik_error_chunks, dim=0),
    "meta": {
      "action_scale": ACTION_SCALE,
      "action_rate_limit_rad_s": args.action_rate_limit,
      "success_mode": args.success_mode,
      "success_dwell_steps": args.success_dwell_steps,
      "fixed_target": args.fixed_target,
      "num_envs": args.num_envs,
      "steps_per_episode": args.steps_per_episode,
      "episodes": args.episodes,
      "skipped_collision_steps": skipped,
      "total_steps": total,
    },
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  torch.save(payload, args.output)
  print(
    f"Saved {payload['obs'].shape[0]} demos to {args.output} "
    f"(skipped {skipped}/{total} collision steps)",
    flush=True,
  )
  env.close()


if __name__ == "__main__":
  main()
