"""MORL plumbing for the UR5e reaching task.

Kept separate from the single-objective gate modules so the BC/PPO baseline
stays runnable and checkpoint-compatible.
"""

from morl.gae import bootstrap_timeouts, compute_gae_multi
from morl.vec_env import MoVecEnvWrapper

__all__ = ["MoVecEnvWrapper", "bootstrap_timeouts", "compute_gae_multi"]
