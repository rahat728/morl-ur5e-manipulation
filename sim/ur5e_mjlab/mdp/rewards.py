"""MOMDP reward terms for UR5e manipulation.

Implements the three objectives from docs/momdp_spec.md:
  r_success  -- task success (reaching a target position)
  r_energy   -- negative joint power (torque * velocity)
  r_smooth   -- negative joint-space jerk/acceleration penalty

Follows mjlab's own manipulation-task reward conventions
(see mjlab/tasks/manipulation/mdp/rewards.py) -- Gaussian kernels over
squared position error, not the linear-distance sketch in the first draft
of momdp_spec.md. This file supersedes that draft's exact formulas; the
spec doc's *structure* (3 objectives, vector reward, CMDP bounds) is
unchanged.

Requires the robot entity to expose the "attachment_site" site (present in
the menagerie UR5e MJCF as the tool-mount / end-effector point).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def r_success(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  std_fine: float | None = None,
  distance_weight: float = 0.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  collision_weight: float = 0.0,
  sensor_name: str = "self_collision",
  force_threshold: float = 5.0,
  gate_threshold: float | None = None,
  gate_penalty: float = 0.0,
  gate_window_steps: int = 0,
) -> torch.Tensor:
  """Reaching reward: coarse+fine Gaussian kernels plus a dense distance term.

  If `std_fine` is given, averages a coarse and a fine Gaussian kernel. The
  coarse kernel keeps a far-field gradient; the fine one keeps a gradient
  near the goal (a single coarse kernel is nearly flat at 5 cm).

  `distance_weight` subtracts `weight * ||p_ee - p_target||`, giving a
  non-vanishing gradient in the mid-field where an exponential kernel is
  almost flat. The 300-iteration gate stalled at ~0.43 m with kernels alone;
  this term is needed to carry the policy the rest of the way to 5 cm.

  `collision_weight > 0` folds the self-collision penalty into the success
  component: `reward -= collision_weight * r_self_collision(...)`. The MORL
  env uses this so the reward vector still has exactly three terms and
  `sum(vector) == reward_buf` (docs/RECORD.md §27.6).

  `gate_threshold`/`gate_penalty` align the dense kernel with the binary
  success gate used for evaluation: every step with `||p_ee - p_target|| >
  gate_threshold` loses `gate_penalty`. Without it a policy can trade a few
  centimetres of terminal accuracy for energy, because the kernel still pays
  ~`0.88` at 5 cm versus `0.98` at 2 cm (docs/RECORD.md §27.16, §27.18).

  `gate_window_steps > 0` charges that penalty only over the final
  `gate_window_steps` steps of the episode, matching `success_mode="final"`.
  Charging it over the whole episode would also penalize time-to-reach,
  which is a speed axis, not a terminal-accuracy axis.

  Defaults leave the original pure-kernel behaviour unchanged for existing
  configs.
  """
  robot: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_term(command_name)
  ee_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  squared_error = torch.sum(
    torch.square(command.target_pos - ee_pos_w), dim=-1  # type: ignore[attr-defined]
  )
  reward = torch.exp(-squared_error / std**2)
  if std_fine is not None:
    reward = 0.5 * (reward + torch.exp(-squared_error / std_fine**2))
  if distance_weight:
    reward = reward - distance_weight * torch.sqrt(squared_error)
  if collision_weight:
    reward = reward - collision_weight * r_self_collision(
      env, sensor_name, force_threshold
    )
  if gate_threshold is not None and gate_penalty:
    outside = (torch.sqrt(squared_error) > gate_threshold).float()
    if gate_window_steps:
      # `episode_length_buf` is the number of steps completed in the episode.
      remaining = env.max_episode_length - env.episode_length_buf
      outside = outside * (remaining <= gate_window_steps).float()
    reward = reward - gate_penalty * outside
  return reward


def r_self_collision(
  env: ManagerBasedRlEnv,
  sensor_name: str = "self_collision",
  force_threshold: float = 5.0,
) -> torch.Tensor:
  """Penalize robot self-collisions (any link touching another link).

  Uses mjlab's ContactSensor to catch contacts between the robot's own
  geoms. With force history enabled, counts the number of substeps in the
  last policy step where a contact force exceeds `force_threshold`; this
  catches brief collisions that would otherwise be missed.

  Returns a non-negative count; give the reward term a negative weight.
  """
  sensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()
  assert data.found is not None
  return data.found.sum(dim=-1)


def r_energy(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Negative joint power: -sum(|actuator_force * joint_vel|).

  Uses `actuator_force` (scalar actuation-space output), not `joint_torques`
  (deliberately unimplemented in mjlab -- ambiguous for non-trivial
  actuation, see entity/data.py). Valid here because the UR5e MJCF defines
  one direct position actuator per joint -- actuation space == joint space,
  so actuator_force and joint_vel index-align 1:1 without remapping.
  `actuator_force` is indexed by actuator space (`actuator_ids`), while
  `joint_vel` is indexed by joint space (`joint_ids`); those only align
  because of the 1:1 actuator/joint mapping above.
  """
  robot: Entity = env.scene[asset_cfg.name]
  power = robot.data.actuator_force[:, asset_cfg.actuator_ids] * robot.data.joint_vel[:, asset_cfg.joint_ids]
  return -torch.sum(torch.abs(power), dim=-1)


def r_smooth(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  acc_scale: float = 1.0,
) -> torch.Tensor:
  """Scaled negative joint-space acceleration penalty: -||qddot||^2 / acc_scale.

  Raw UR5e joint accelerations are large under position-controlled random
  actions (~100 rad/s^2 per joint), so the unscaled sum of squares is ~1e4-1e5
  per step. PPO then sees a value target orders of magnitude larger than the
  success/energy objectives. `acc_scale` brings the term into the same rough
  range as the other objectives; the env config sets it to 1e4.

  Direct analogue of mjlab's joint_velocity_hinge_penalty pattern, but
  penalizing acceleration magnitude unconditionally rather than only above
  a hinge threshold -- appropriate here since smoothness is one of our
  named MORL objectives, not a soft regularizer on top of a single-scalar
  reward.
  """
  robot: Entity = env.scene[asset_cfg.name]
  joint_acc = robot.data.joint_acc[:, asset_cfg.joint_ids]
  return -torch.sum(torch.square(joint_acc), dim=-1) / acc_scale


def r_energy_force_sq(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  force_scale: float | tuple[float, ...] = 1.0,
) -> torch.Tensor:
  """Negative squared actuator force, normalized per actuator.

  `Σ_j (F_j / force_scale_j)^2` is a copper-loss proxy. Unlike absolute
  mechanical power, it charges for *holding torque* against gravity even when
  the arm is still. That creates a posture trade-off: a 6-DOF arm has
  redundant joint configurations that reach the same EE pose with different
  gravitational torque. Keep the absolute-power reward (`r_energy`) as a
  logged diagnostic.

  `force_scale` may be a scalar or one value per actuator. The MORL env passes
  the UR5e MJCF force ranges (shoulder/elbow 150 N m, wrist 28 N m), because a
  uniform scale would under-penalize the much weaker wrist joints.
  """
  robot: Entity = env.scene[asset_cfg.name]
  force = robot.data.actuator_force[:, asset_cfg.actuator_ids]
  if not isinstance(force_scale, torch.Tensor):
    force_scale = torch.as_tensor(
      force_scale, device=force.device, dtype=force.dtype
    )
  else:
    force_scale = force_scale.to(device=force.device, dtype=force.dtype)
  return -torch.sum(torch.square(force / force_scale), dim=-1)


def r_action_rate(
  env: ManagerBasedRlEnv,
  scale: float = 1.0,
  action_term: str = "joint_pos",
) -> torch.Tensor:
  """Negative squared change of the raw policy action: -||a_t-a_{t-1}||^2/scale.

  Uses the action manager's raw action, so this measures the commanded
  motion rather than the realized acceleration (which the rate limiter can
  mask). Per-step correlation against `r_energy` is near zero on the BC
  baseline, unlike acceleration smoothness.

  The **first control step is masked**. The action manager resets
  `prev_action` to zero, so without the mask step 0 would charge
  `-||a_0||^2/scale` -- the full posture offset from home, not a change
  between two actions. On the cap-0.3 BC this single artifact was 99.8% of
  the whole `R_smooth` return. `episode_length_buf == 1` identifies exactly
  that first step (it is incremented before rewards are computed).
  """
  action = env.action_manager.action
  prev = env.action_manager.prev_action
  penalty = torch.sum(torch.square(action - prev), dim=-1) / scale
  first_step = env.episode_length_buf <= 1
  return -torch.where(first_step, torch.zeros_like(penalty), penalty)


def r_jerk(
  env: ManagerBasedRlEnv,
  scale: float = 1.0,
  action_term: str = "joint_pos",
) -> torch.Tensor:
  """Negative squared second difference of the raw action (jerk proxy)."""
  action = env.action_manager.action
  prev = env.action_manager.prev_action
  prev_prev = env.action_manager.prev_prev_action
  jerk = action - 2.0 * prev + prev_prev
  return -torch.sum(torch.square(jerk), dim=-1) / scale