"""Config helpers for the multi-head MORL env and runner (steps 2–4).

The env keeps exactly the three MOMDP reward terms so
`get_reward_vector(env).sum(-1) == env.reward_buf` still holds. Fixed
per-objective scales are applied as reward-term **weights** (docs/RECORD.md §27.6),
and the self-collision penalty is folded into the success component.
`make_morl_env_cfg(preference=True)` adds the `PreferenceCommand` λ term and
`make_morl_runner` enables fixed weights, per-sample λ, and/or PCGrad.
"""

from __future__ import annotations

from dataclasses import asdict

from mjlab.envs import mdp as base_mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

import mdp as ur5e_mdp
from morl.runner import MorlOnPolicyRunner
from reaching_env_cfg import (
  COMMAND_NAME,
  EPISODE_LENGTH_S,
  PREFERENCE_COMMAND_NAME,
  SELF_COLLISION_SENSOR,
  make_ur5e_reaching_env_cfg,
)
from ur5e_constants import UR5E_ACTUATOR_FORCE_LIMITS

# Fixed constants measured once from the BC policy over full 300-step
# episodes under the 0.6 rad/s cap (docs/RECORD.md §27.6 / §27.13). E2 raw per-step
# magnitudes with per-joint normalized force-squared energy and measured
# joint-acceleration smoothness:
#   success 0.624, energy -0.030, smooth -48.4 (cap 0.3 / 10 s BC)
# Round each to a power of 10 and divide the reward term by it. The smooth
# value is the raw acceleration cost, so the weight is 1/100.
MORL_REWARD_SCALES: dict[str, float] = {
  "success": 1.0,
  "energy": 0.05,
  "smooth": 100.0,
}
MORL_REWARD_WEIGHTS: dict[str, float] = {
  name: 1.0 / scale for name, scale in MORL_REWARD_SCALES.items()
}

# Success-gate kernel settings, reused by the MORL env so λ=(1,0,0) is the
# same task the BC policy was trained on.
SUCCESS_STD = 0.5
SUCCESS_STD_FINE = 0.1
SUCCESS_DISTANCE_WEIGHT = 0.1
SUCCESS_GATE_THRESHOLD = 0.05
SELF_COLLISION_WEIGHT = 0.5

PREFERENCE_OBS_DIM = 3
PREFERENCE_POWER = 1.0


def make_morl_env_cfg(
  num_envs: int = 1,
  play: bool = False,
  *,
  preference: bool = False,
  fixed_lambda: tuple[float, float, float] | None = None,
  fixed_target: bool = False,
  action_rate_limit_rad_s: float | None = None,
  success_mode: str = "final",
  success_dwell_steps: int = 20,
  episode_length_s: float = EPISODE_LENGTH_S,
  energy_objective: str = "force_sq",
  smooth_objective: str = "acceleration",
  energy_force_scale: float | tuple[float, ...] = UR5E_ACTUATOR_FORCE_LIMITS,
  smooth_scale: float = 1.0,
  success_gate_penalty: float = 0.0,
  success_gate_threshold: float = SUCCESS_GATE_THRESHOLD,
  success_gate_window_steps: int = 0,
):
  """Three-objective env with fixed rescaling and safety folded into success.

  `r_success` subtracts `0.5 * r_self_collision` internally, so the reward
  vector is `(success, energy, smooth)` with no fourth term. Weights are
  `1 / s_c`; the resulting per-step scales are all O(1) near the BC policy.

  With `preference=True`, a `PreferenceCommand` samples `λ` per episode and
  `generated_commands` appends it as the **last three** dimensions of both the
  actor and critic observations (24 → 27). `fixed_lambda` pins `λ` instead,
  for evaluation or fixed-preference training. `fixed_target` pins the reach
  target across episodes (evaluation comparisons).

  `success_gate_penalty > 0` subtracts that amount from the success component
  on every step outside `success_gate_threshold`, making the binary evaluation
  gate unprofitable to cross (docs/RECORD.md §27.21). `success_gate_window_steps > 0`
  restricts that penalty to the last N steps of the episode so it measures
  terminal accuracy rather than speed.
  """
  cfg = make_ur5e_reaching_env_cfg(
    num_envs=num_envs,
    play=play,
    action_rate_limit_rad_s=action_rate_limit_rad_s,
    success_mode=success_mode,
    success_dwell_steps=success_dwell_steps,
    episode_length_s=episode_length_s,
    energy_objective=energy_objective,
    smooth_objective=smooth_objective,
    energy_force_scale=energy_force_scale,
    smooth_scale=smooth_scale,
  )
  cfg.scale_rewards_by_dt = False

  if fixed_target:
    cfg.commands[COMMAND_NAME].difficulty = "fixed"
    cfg.commands[COMMAND_NAME].fixed_target = (0.4, 0.0, 0.3)

  terms = tuple(cfg.rewards)
  expected = ("success", "energy", "smooth")
  if terms != expected:
    raise ValueError(f"MORL env expects reward terms {expected}, got {terms}")

  success = cfg.rewards["success"]
  success.params.update(
    std=SUCCESS_STD,
    std_fine=SUCCESS_STD_FINE,
    distance_weight=SUCCESS_DISTANCE_WEIGHT,
    collision_weight=SELF_COLLISION_WEIGHT,
    sensor_name=SELF_COLLISION_SENSOR,
    force_threshold=5.0,
    gate_threshold=success_gate_threshold,
    gate_penalty=success_gate_penalty,
    gate_window_steps=success_gate_window_steps,
  )

  for name, weight in MORL_REWARD_WEIGHTS.items():
    cfg.rewards[name].weight = weight

  if preference:
    cfg.commands[PREFERENCE_COMMAND_NAME] = ur5e_mdp.PreferenceCommandCfg(
      # Same "once per episode" trick as the reaching target.
      resampling_time_range=(EPISODE_LENGTH_S * 10, EPISODE_LENGTH_S * 10),
      debug_vis=False,
      fixed_lambda=fixed_lambda,
    )
    # Inserted last in each group so λ is the last 3 observation dims. Create
    # one term per group so the two cfgs never alias each other.
    for group_name in ("actor", "critic"):
      cfg.observations[group_name].terms["preference"] = ObservationTermCfg(
        func=base_mdp.generated_commands,
        params={"command_name": PREFERENCE_COMMAND_NAME},
      )

  return cfg


def make_morl_runner_cfg(
  *,
  seed: int = 42,
  steps_per_env: int = 24,
  iterations: int = 100,
  init_std: float = 0.05,
  entropy_coef: float = 0.0,
  learning_rate: float = 3e-4,
  num_learning_epochs: int = 5,
  num_mini_batches: int = 4,
  schedule: str = "adaptive",
  desired_kl: float = 0.01,
  normalize_advantage_per_mini_batch: bool = False,
  experiment_name: str = "ur5e_morl",
  run_name: str = "cpu",
) -> RslRlOnPolicyRunnerCfg:
  """Use the installed runner with `MultiHeadPPO` instead of stock PPO."""
  return RslRlOnPolicyRunnerCfg(
    seed=seed,
    num_steps_per_env=steps_per_env,
    max_iterations=iterations,
    save_interval=50,
    experiment_name=experiment_name,
    run_name=run_name,
    logger="tensorboard",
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
      class_name="morl:MultiHeadPPO",
      learning_rate=learning_rate,
      schedule=schedule,
      desired_kl=desired_kl,
      normalize_advantage_per_mini_batch=normalize_advantage_per_mini_batch,
      num_learning_epochs=num_learning_epochs,
      num_mini_batches=num_mini_batches,
      gamma=0.99,
      lam=0.95,
      entropy_coef=entropy_coef,
    ),
  )


def make_morl_runner(
  env,
  runner_cfg: RslRlOnPolicyRunnerCfg,
  log_dir,
  device: str,
  reward_weights: list[float] | tuple[float, ...] | None = None,
  *,
  use_preferences: bool = False,
  preference_power: float = PREFERENCE_POWER,
  use_pcgrad: bool = False,
  pcgrad_full: bool = False,
) -> MorlOnPolicyRunner:
  """Build the runner and inject MORL options into the algorithm cfg.

  `reward_weights` is a fixed preference vector `w` (normalised inside
  `MultiHeadPPO`). With `use_preferences=True`, the algorithm instead reads
  per-sample `λ` from the last three observation dims; `reward_weights` then
  only serves as a fallback/logging value. `use_pcgrad` enables per-head
  gradient projection; `pcgrad_full` treats every head as a task head.
  """
  cfg = asdict(runner_cfg)
  if reward_weights is not None:
    cfg["algorithm"]["reward_weights"] = list(reward_weights)
  cfg["algorithm"]["use_preferences"] = bool(use_preferences)
  cfg["algorithm"]["preference_power"] = float(preference_power)
  cfg["algorithm"]["use_pcgrad"] = bool(use_pcgrad)
  cfg["algorithm"]["pcgrad_full"] = bool(pcgrad_full)
  return MorlOnPolicyRunner(env, cfg, str(log_dir), device)
