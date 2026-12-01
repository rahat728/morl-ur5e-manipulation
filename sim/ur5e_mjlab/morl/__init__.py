"""MORL plumbing for the UR5e reaching task.

Kept separate from the single-objective gate modules so the BC/PPO baseline
stays runnable and checkpoint-compatible.
"""

from morl.config import (
  MORL_REWARD_SCALES,
  MORL_REWARD_WEIGHTS,
  PREFERENCE_OBS_DIM,
  PREFERENCE_POWER,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)
from morl.gae import bootstrap_timeouts, compute_gae_multi
from morl.ppo import MultiHeadPPO
from morl.runner import MorlLogger, MorlOnPolicyRunner
from morl.storage import MultiHeadRolloutStorage
from morl.vec_env import MoVecEnvWrapper

__all__ = [
  "MORL_REWARD_SCALES",
  "MORL_REWARD_WEIGHTS",
  "PREFERENCE_OBS_DIM",
  "PREFERENCE_POWER",
  "MoVecEnvWrapper",
  "MorlLogger",
  "MorlOnPolicyRunner",
  "MultiHeadPPO",
  "MultiHeadRolloutStorage",
  "bootstrap_timeouts",
  "compute_gae_multi",
  "make_morl_env_cfg",
  "make_morl_runner",
  "make_morl_runner_cfg",
]
