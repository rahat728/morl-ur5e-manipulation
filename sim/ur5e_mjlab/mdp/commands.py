"""Reaching command for the UR5e MOMDP benchmark.

Generates a target end-effector position, sampled once per episode from a
workspace box (no object entity involved -- pure reaching, unlike mjlab's
LiftingCommand which tracks an object being lifted to a target).

NOTE on "static" vs "dynamic": this implements the plan's *static* reaching
task only -- target_pos is resampled once per episode, then held fixed for
that episode's duration. The plan's separate "dynamic variants (moving
obstacle, moving target)" benchmark task -- a target that moves *within* an
episode -- is a follow-on, not implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import sample_uniform

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class ReachingCommand(CommandTerm):
  cfg: ReachingCommandCfg

  def __init__(self, cfg: ReachingCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    self.robot = env.scene[cfg.robot_entity_name]
    self._ee_site_ids = self.robot.find_sites(cfg.ee_site_name)[0]
    if len(self._ee_site_ids) != 1:
      raise ValueError(
        f"ee_site_name={cfg.ee_site_name!r} must match exactly one site on "
        f"'{cfg.robot_entity_name}', matched {len(self._ee_site_ids)}."
      )

    if self.cfg.success_dwell_steps < 1:
      raise ValueError(
        "success_dwell_steps must be >= 1, got "
        f"{self.cfg.success_dwell_steps}"
      )

    self.target_pos = torch.zeros(self.num_envs, 3, device=self.device)
    self.episode_success = torch.zeros(self.num_envs, device=self.device)
    self.at_goal_steps = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )

    self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["at_goal"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["at_goal_steps"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["episode_success"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.target_pos

  def _ee_pos_w(self) -> torch.Tensor:
    return self.robot.data.site_pos_w[:, self._ee_site_ids].squeeze(1)

  def _update_metrics(self) -> None:
    position_error = torch.norm(self.target_pos - self._ee_pos_w(), dim=-1)
    at_goal = (position_error < self.cfg.success_threshold).float()

    if self.cfg.success_mode == "ever":
      self.episode_success = torch.maximum(self.episode_success, at_goal)
    elif self.cfg.success_mode == "final":
      # The evaluator reads this on the last step before the timeout, so this
      # is the terminal error criterion. It is intentionally not sticky: a
      # high-speed fly-through that leaves the ball must not count.
      self.episode_success = at_goal
    else:
      assert self.cfg.success_mode == "dwell"
      self.at_goal_steps = torch.where(
        at_goal > 0,
        self.at_goal_steps + 1,
        torch.zeros_like(self.at_goal_steps),
      )
      dwelled = (self.at_goal_steps >= self.cfg.success_dwell_steps).float()
      self.episode_success = torch.maximum(self.episode_success, dwelled)

    self.metrics["position_error"] = position_error
    self.metrics["at_goal"] = at_goal
    self.metrics["at_goal_steps"] = self.at_goal_steps.float()
    self.metrics["episode_success"] = self.episode_success

  def compute_success(self) -> torch.Tensor:
    """Current-step goal indicator (not the episode-level success metric)."""
    return self.metrics["position_error"] < self.cfg.success_threshold

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    self.episode_success[env_ids] = 0.0
    self.at_goal_steps[env_ids] = 0
    self.metrics["at_goal_steps"][env_ids] = 0

    if self.cfg.difficulty == "fixed":
      target = torch.tensor(
        self.cfg.fixed_target, device=self.device, dtype=torch.float32
      ).expand(n, 3)
    else:
      assert self.cfg.difficulty == "random_per_episode"
      r = self.cfg.target_position_range
      lower = torch.tensor([r.x[0], r.y[0], r.z[0]], device=self.device)
      upper = torch.tensor([r.x[1], r.y[1], r.z[1]], device=self.device)
      target = sample_uniform(lower, upper, (n, 3), device=self.device)

    self.target_pos[env_ids] = target + self._env.scene.env_origins[env_ids]

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    # target_pos is a free-floating point, not tied to any scene entity, so
    # there is no teleported state to refresh.
    del env_ids

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    for batch in env_indices:
      visualizer.add_sphere(
        center=self.target_pos[batch].cpu().numpy(),
        radius=0.03,
        color=self.cfg.viz.target_color,
        label=f"reaching_target_{batch}",
      )


@dataclass(kw_only=True)
class ReachingCommandCfg(CommandTermCfg):
  robot_entity_name: str = "robot"
  ee_site_name: str = "attachment_site"
  success_threshold: float = 0.05
  success_mode: Literal["ever", "final", "dwell"] = "final"
  """How `episode_success` is decided.

  - ``ever``: sticky; success after touching the goal once (old behaviour).
  - ``final``: current error at the step the evaluator reads, i.e. a terminal
    error gate. This rejects a high-speed fly-through that leaves the goal.
  - ``dwell``: success after ``success_dwell_steps`` consecutive steps inside
    the goal. This is the strictest "actually arrived and stayed" criterion.
  """
  success_dwell_steps: int = 20
  """Consecutive in-goal steps required when ``success_mode == "dwell"``."""
  difficulty: Literal["fixed", "random_per_episode"] = "random_per_episode"

  # Used when difficulty == "fixed". Expressed relative to each env origin.
  fixed_target: tuple[float, float, float] = (0.4, 0.0, 0.3)

  @dataclass
  class TargetPositionRangeCfg:
    """Workspace box (relative to env origin) for random_per_episode sampling.

    All 8 corners of this default box were checked reachable from the UR5e
    home pose with position-only IK (collisions and EE orientation ignored,
    so this is a necessary check, not a sufficient one).
    """

    x: tuple[float, float] = (0.3, 0.5)
    y: tuple[float, float] = (-0.2, 0.2)
    z: tuple[float, float] = (0.2, 0.4)

  target_position_range: TargetPositionRangeCfg = field(
    default_factory=TargetPositionRangeCfg
  )

  @dataclass
  class VizCfg:
    target_color: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.5)

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> ReachingCommand:
    return ReachingCommand(self, env)
