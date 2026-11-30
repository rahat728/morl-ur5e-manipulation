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
  versions (incl. the one this repo was first developed against) only have
  the private `_step_reward` buffer, filled as value/scale, so we rescale it.
  Column order is `env.reward_manager.active_terms`.
  """
  rm = env.reward_manager
  if hasattr(rm, "term_rewards"):
    return rm.term_rewards
  return rm._step_reward * getattr(rm, "_scale", env.step_dt)
