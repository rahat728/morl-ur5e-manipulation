"""UR5e static-reaching MOMDP environment for mjlab.

Wires the UR5e entity, the ReachingCommand, and the three MOMDP reward terms
(docs/momdp_spec.md) into a ManagerBasedRlEnvCfg, following mjlab's own
lift_cube_env_cfg.py structure.

Observations are PROPRIOCEPTIVE ONLY (joint state + target position). Vision
(DP3 point cloud) is a later stage; mjlab already ships depth CameraSensorCfg
support (see tasks/manipulation/config/yam/env_cfgs.py) which that stage will
build on.

Reward terms are registered with weight 1.0 each so that each one is a raw
objective component. They are NOT meant to be scalarised here: the MORL
algorithm reads the per-term vector via mdp.get_reward_vector(env) and applies
the preference weights itself. The summed scalar `reward_buf` is just the
equal-preference scalarisation, useful for the single-objective sanity runs.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

import mdp as ur5e_mdp
from ur5e_constants import get_ur5e_robot_cfg, UR5E_ACTUATOR_FORCE_LIMITS

EE_SITE = "attachment_site"
COMMAND_NAME = "reach_target"
PREFERENCE_COMMAND_NAME = "preference"
SELF_COLLISION_SENSOR = "self_collision"

# Position-action scale in rad per unit action, around the home pose.
# PLACEHOLDER TO TUNE. mjlab's YAM rule (0.25 * effort_limit / stiffness)
# gives ~0.019 rad for this UR5e (150 N*m / kp 2000), i.e. the policy could
# only move ~1 degree from home -- too small to reach a 0.3-0.5 m target box.
# 0.5 matches mjlab's lift-cube template default.
ACTION_SCALE = 1.0

EPISODE_LENGTH_S = 6.0


def make_ur5e_reaching_env_cfg(
  num_envs: int = 1,
  play: bool = False,
  *,
  action_rate_limit_rad_s: float | None = None,
  success_mode: str = "final",
  success_dwell_steps: int = 20,
  episode_length_s: float = EPISODE_LENGTH_S,
  energy_objective: str = "abs_power",
  smooth_objective: str = "acceleration",
  energy_force_scale: float | tuple[float, ...] = UR5E_ACTUATOR_FORCE_LIMITS,
  smooth_scale: float = 1.0e4,
) -> ManagerBasedRlEnvCfg:
  actor_terms = {
    "joint_pos": ObservationTermCfg(
      func=base_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
    ),
    "joint_vel": ObservationTermCfg(
      func=base_mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5)
    ),
    "target_pos_b": ObservationTermCfg(
      func=ur5e_mdp.target_pos_b,
      params={"command_name": COMMAND_NAME},
    ),
    "ee_to_target_b": ObservationTermCfg(
      func=ur5e_mdp.ee_to_target_b,
      params={
        "command_name": COMMAND_NAME,
        "asset_cfg": SceneEntityCfg("robot", site_names=(EE_SITE,)),
      },
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "actions": ObservationTermCfg(func=base_mdp.last_action),
  }
  critic_terms = {**actor_terms}
  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": ur5e_mdp.RateLimitedJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=ACTION_SCALE,
      use_default_offset=True,
      max_joint_velocity_rad_s=action_rate_limit_rad_s,
    )
  }

  commands: dict[str, CommandTermCfg] = {
    COMMAND_NAME: ur5e_mdp.ReachingCommandCfg(
      # Timer far longer than an episode: target is resampled on reset only,
      # i.e. once per episode (the "static" benchmark task).
      resampling_time_range=(EPISODE_LENGTH_S * 10, EPISODE_LENGTH_S * 10),
      debug_vis=True,
      difficulty="random_per_episode",
      ee_site_name=EE_SITE,
      success_mode=success_mode,
      success_dwell_steps=success_dwell_steps,
    )
  }

  events = {
    # Positions the (fixed) robot base at each env origin.
    "reset_base": EventTermCfg(
      func=base_mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {}, "velocity_range": {}},
    ),
    # Every episode starts exactly at the home keyframe.
    "reset_robot_joints": EventTermCfg(
      func=base_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
  }

  # The three MOMDP objectives, each a raw component (weight 1.0).
  #
  # r_success kernel width. Home-pose EE is ~0.76 m (min 0.54, max 0.97) from
  # a random target, so exp(-d^2/std^2) at the START of an episode is:
  #   std=0.1 -> ~1e-16 (no learning signal)   std=0.2 -> ~1e-5
  #   std=0.3 -> ~4e-3                           std=0.5 -> ~0.11
  # 0.5 gives a usable far-field gradient but is nearly flat near the goal
  # (0.99 at 5 cm). If single-objective PPO reaches the neighbourhood but not
  # the 5 cm threshold, the fix is a two-scale kernel (coarse + fine), not a
  # smaller std. Decide that at the Month-2 learnability gate.
  if energy_objective == "abs_power":
    energy_func = ur5e_mdp.r_energy
    energy_params = {
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=(".*",), actuator_names=(".*",)
      )
    }
  elif energy_objective == "force_sq":
    energy_func = ur5e_mdp.r_energy_force_sq
    energy_params = {
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=(".*",), actuator_names=(".*",)
      ),
      "force_scale": energy_force_scale,
    }
  else:
    raise ValueError(f"unknown energy_objective: {energy_objective}")

  if smooth_objective == "acceleration":
    smooth_func = ur5e_mdp.r_smooth
    smooth_params = {
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "acc_scale": smooth_scale,
    }
  elif smooth_objective in ("action_rate", "jerk"):
    smooth_func = (
      ur5e_mdp.r_action_rate
      if smooth_objective == "action_rate"
      else ur5e_mdp.r_jerk
    )
    smooth_params = {"scale": smooth_scale}
  else:
    raise ValueError(f"unknown smooth_objective: {smooth_objective}")

  rewards = {
    "success": RewardTermCfg(
      func=ur5e_mdp.r_success,
      weight=1.0,
      params={
        "command_name": COMMAND_NAME,
        "std": 0.5,
        "asset_cfg": SceneEntityCfg("robot", site_names=(EE_SITE,)),
      },
    ),
    "energy": RewardTermCfg(
      func=energy_func,
      weight=1.0,
      params=energy_params,
    ),
    "smooth": RewardTermCfg(
      func=smooth_func,
      weight=1.0,
      params=smooth_params,
    ),
  }

  # Only a timeout for now. Safety (CMDP: velocity / table clearance /
  # D_safe from docs/momdp_spec.md) is Month-3 work and is deliberately not
  # approximated with a termination here.
  terminations = {
    "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
  }

  # Watches contacts internal to the robot subtree (NOT ground contacts).
  # Used by the self-collision reward during the success gate.
  self_collision_sensor = ContactSensorCfg(
    name=SELF_COLLISION_SENSOR,
    primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_ur5e_robot_cfg()},
      sensors=(self_collision_sensor,),
      num_envs=num_envs,
      env_spacing=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base",
      distance=2.0,
      elevation=-15.0,
      azimuth=120.0,
    ),
    sim=SimulationCfg(
      nconmax=55,
      njmax=600,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=4,
    episode_length_s=episode_length_s,
  )
