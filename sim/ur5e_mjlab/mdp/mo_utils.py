"""Vector-reward access for the multi-head critic (GCR-PPO).

mjlab's RewardManager sums all weighted terms into one scalar `reward_buf`.
GCR-PPO needs the per-objective components, shape [num_envs, num_terms].
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def get_reward_vector(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Per-term rewards from the last env.step(), shape [num_envs, num_terms].

  Scaled the same way as `env.reward_buf`, so (in a correct setup)
  `get_reward_vector(env).sum(-1) == env.reward_buf`. smoke_test_env.py
  asserts this.

  Newer mjlab exposes the public `RewardManager.term_rewards`. Older
  versions only have the private `_step_reward` buffer, which always stores
  the unscaled reward rate (`raw_value * weight`), so we must apply the same
  dt scaling that `RewardManager.compute()` applied to `reward_buf`.
  Column order is `env.reward_manager.active_terms`.
  """
  rm = env.reward_manager
  if hasattr(rm, "term_rewards"):
    return rm.term_rewards
  # Older mjlab: `_step_reward` is the unscaled rate. Only multiply by dt when
  # the manager was configured to scale rewards by dt; otherwise reward_buf
  # used the raw rate directly.
  if hasattr(rm, "_scale_by_dt"):
    scale = env.step_dt if rm._scale_by_dt else 1.0
    return rm._step_reward * scale
  if hasattr(rm, "_scale"):
    return rm._step_reward * rm._scale
  return rm._step_reward * env.step_dt
