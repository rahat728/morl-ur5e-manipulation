"""Observation terms for the UR5e reaching task.

mjlab's built-in `target_position` observation raises TypeError unless the
command is a LiftingCommand / MultiCubeLiftingCommand, so reaching needs its
own. Both terms are expressed in the robot's base frame (the UR5e base is
fixed, so this is a stable frame that does not depend on EE orientation).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_inv

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def target_pos_b(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reaching target position in the robot base frame. Shape (B, 3)."""
  robot: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_term(command_name)
  rel_w = command.target_pos - robot.data.root_link_pos_w  # type: ignore[attr-defined]
  return quat_apply(quat_inv(robot.data.root_link_quat_w), rel_w)


def ee_to_target_b(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Vector from the EE site to the target, in the robot base frame. (B, 3).

  `asset_cfg.site_names` must name the end-effector site (one site).
  """
  robot: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_term(command_name)
  ee_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  rel_w = command.target_pos - ee_pos_w  # type: ignore[attr-defined]
  return quat_apply(quat_inv(robot.data.root_link_quat_w), rel_w)
