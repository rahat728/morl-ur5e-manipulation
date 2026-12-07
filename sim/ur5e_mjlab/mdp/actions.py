"""Custom action terms for the UR5e reaching env.

The stock mjlab joint-position action applies scale/offset to the raw policy
action and writes the result as the joint target. That lets a policy jump from
one target to another in a single 20 ms control step: with ``ACTION_SCALE=1``
rad and ``dt=0.02 s`` the commanded target can move at effectively 50 rad/s,
which is far outside the real UR5e joint-speed range.

``RateLimitedJointPositionAction`` keeps the raw action untouched (so the
policy's ``last_action`` observation still sees what it commanded) but rate
limits the *applied* target:

    target_t = target_{t-1} + clip(target_raw - target_{t-1}, ±v_max * dt)

This is the sim-side counterpart of the joint-velocity cap used on the real
robot (docs/RECORD.md §27.7).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions.actions import (
  JointPositionAction,
  JointPositionActionCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class RateLimitedJointPositionActionCfg(JointPositionActionCfg):
  """Joint-position action with an optional per-step target-rate cap."""

  max_joint_velocity_rad_s: float | None = None
  """Maximum applied joint-target speed in rad/s. ``None`` disables the cap."""

  def build(self, env: ManagerBasedRlEnv) -> RateLimitedJointPositionAction:
    return RateLimitedJointPositionAction(self, env)


class RateLimitedJointPositionAction(JointPositionAction):
  """Joint-position action whose applied target moves at most ``v_max * dt``."""

  cfg: RateLimitedJointPositionActionCfg

  def __init__(
    self, cfg: RateLimitedJointPositionActionCfg, env: ManagerBasedRlEnv
  ) -> None:
    super().__init__(cfg=cfg, env=env)

    if cfg.max_joint_velocity_rad_s is not None:
      if cfg.max_joint_velocity_rad_s <= 0.0:
        raise ValueError(
          "max_joint_velocity_rad_s must be positive or None, got "
          f"{cfg.max_joint_velocity_rad_s}"
        )
    self._max_joint_velocity = cfg.max_joint_velocity_rad_s
    self._dt = float(env.step_dt)
    self._limited_target = torch.zeros_like(self._raw_actions)
    self._reset_limited_target(slice(None))

  def _reset_limited_target(self, env_ids: torch.Tensor | slice) -> None:
    """Start each episode at the target produced by a zero raw action."""
    if isinstance(self._offset, torch.Tensor):
      self._limited_target[env_ids] = self._offset[env_ids]
    else:
      self._limited_target[env_ids] = float(self._offset)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._reset_limited_target(slice(None) if env_ids is None else env_ids)

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(actions)

    if self._max_joint_velocity is None:
      self._limited_target[:] = self._processed_actions
      return

    max_delta = self._max_joint_velocity * self._dt
    delta = self._processed_actions - self._limited_target
    self._limited_target += torch.clamp(delta, -max_delta, max_delta)
    self._processed_actions = self._limited_target

  @property
  def limited_target(self) -> torch.Tensor:
    """Applied joint target after the rate limit. Shape ``(num_envs, action_dim)``."""
    return self._limited_target
