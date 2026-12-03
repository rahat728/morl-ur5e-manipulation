"""Shared env / runner setup for the single-objective learnability gate.

Both `train_single_objective.py` and the IK imitation scripts use these
helpers so the actor architecture and reward wiring are identical.
"""

from __future__ import annotations

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl import (
  MjlabOnPolicyRunner,
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

import mdp as ur5e_mdp
from reaching_env_cfg import (
  COMMAND_NAME,
  SELF_COLLISION_SENSOR,
  make_ur5e_reaching_env_cfg,
)

OBJECTIVES = ("success", "energy", "smooth")


def make_env_cfg(
  objective: str,
  num_envs: int,
  *,
  fixed_target: bool = False,
  std_fine: float = 0.1,
  distance_weight: float = 0.1,
  self_collision_weight: float = 0.5,
  play: bool = False,
  action_rate_limit_rad_s: float | None = None,
  success_mode: str = "final",
  success_dwell_steps: int = 20,
  episode_length_s: float = 6.0,
):
  """Build the env cfg used by every single-objective gate run."""
  if objective not in OBJECTIVES:
    raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")

  cfg = make_ur5e_reaching_env_cfg(
    num_envs=num_envs,
    play=play,
    action_rate_limit_rad_s=action_rate_limit_rad_s,
    success_mode=success_mode,
    success_dwell_steps=success_dwell_steps,
    episode_length_s=episode_length_s,
  )
  # Raw reward signals (no dt scaling) make the learnability check easier to read.
  cfg.scale_rewards_by_dt = False

  if fixed_target:
    command = cfg.commands[COMMAND_NAME]
    command.difficulty = "fixed"
    command.fixed_target = (0.4, 0.0, 0.3)

  # Gate one objective at a time; the summed scalar reward is just this term.
  cfg.rewards = {objective: cfg.rewards[objective]}
  if objective == "success":
    cfg.rewards["success"].params["std_fine"] = std_fine
    cfg.rewards["success"].params["distance_weight"] = distance_weight
    # The policy found a folded posture that pushed upper_arm_link through
    # wrist_2_link in 281/300 steps. Penalise that while learning to reach.
    cfg.rewards["self_collision"] = RewardTermCfg(
      func=ur5e_mdp.r_self_collision,
      weight=-self_collision_weight,
      params={
        "sensor_name": SELF_COLLISION_SENSOR,
        "force_threshold": 5.0,
      },
    )
  return cfg


def make_runner_cfg(
  objective: str,
  *,
  seed: int,
  steps_per_env: int,
  iterations: int,
  init_std: float,
  entropy_coef: float,
  learning_rate: float = 3e-4,
  num_learning_epochs: int = 5,
  num_mini_batches: int = 4,
) -> RslRlOnPolicyRunnerCfg:
  """Build the stock rsl_rl PPO runner config used by the gate."""
  return RslRlOnPolicyRunnerCfg(
    seed=seed,
    num_steps_per_env=steps_per_env,
    max_iterations=iterations,
    save_interval=50,
    experiment_name=f"ur5e_{objective}_only",
    run_name="cpu",
    logger="tensorboard",  # no wandb login needed
    upload_model=False,
    actor=RslRlModelCfg(
      hidden_dims=(128, 128),
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": init_std,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(hidden_dims=(128, 128)),
    algorithm=RslRlPpoAlgorithmCfg(
      learning_rate=learning_rate,
      num_learning_epochs=num_learning_epochs,
      num_mini_batches=num_mini_batches,
      gamma=0.99,
      lam=0.95,
      entropy_coef=entropy_coef,
    ),
  )


def make_runner(
  env,
  runner_cfg: RslRlOnPolicyRunnerCfg,
  log_dir,
  device: str,
) -> MjlabOnPolicyRunner:
  """Construct the runner from a config without mutating the caller's copy."""
  from dataclasses import asdict

  return MjlabOnPolicyRunner(env, asdict(runner_cfg), str(log_dir), device)
