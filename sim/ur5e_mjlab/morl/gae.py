"""Vector-reward GAE used by the multi-head critic.

The stock rsl_rl storage is hard-coded to a scalar reward/value. These helpers
keep the math testable before it is wired into a RolloutStorage subclass.
Shapes are `[T, E, C]` for rewards/values and `[T, E]` for dones/time_outs,
where `C` is the number of reward components.
"""

from __future__ import annotations

import torch


def bootstrap_timeouts(
  rewards: torch.Tensor,
  values: torch.Tensor,
  time_outs: torch.Tensor,
  gamma: float,
) -> torch.Tensor:
  """Add the per-head timeout bootstrap to rewards.

  Mirrors `PPO.process_env_step`:

      rewards += gamma * values * time_outs.unsqueeze(1)

  but broadcast is explicit over the component axis so `[E, C]` values cannot
  silently collapse to a scalar.
  """
  return rewards + gamma * values * time_outs.unsqueeze(-1).to(rewards.dtype)


def compute_gae_multi(
  rewards: torch.Tensor,
  values: torch.Tensor,
  dones: torch.Tensor,
  last_values: torch.Tensor,
  gamma: float,
  lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-component GAE and returns.

  Args:
    rewards: `[T, E, C]`, already timeout-bootstrapped if applicable.
    values: `[T, E, C]`.
    dones: `[T, E]` or `[T, E, 1]`; treated as a terminal mask.
    last_values: `[E, C]` critic values after the last transition.
    gamma, lam: standard GAE constants.

  Returns:
    advantages `[T, E, C]`, returns `[T, E, C]`.
  """
  if rewards.ndim != 3 or values.shape != rewards.shape:
    raise ValueError(f"rewards/values must both be [T,E,C]; got {tuple(rewards.shape)} and {tuple(values.shape)}")
  if dones.ndim == 3:
    if dones.shape[-1] != 1:
      raise ValueError(f"dones must be [T,E] or [T,E,1]; got {tuple(dones.shape)}")
    dones = dones.squeeze(-1)
  if dones.shape != rewards.shape[:2]:
    raise ValueError(f"dones must be [T,E]; got {tuple(dones.shape)} for rewards {tuple(rewards.shape)}")
  if last_values.shape != rewards.shape[1:]:
    raise ValueError(f"last_values must be [E,C]; got {tuple(last_values.shape)} for rewards {tuple(rewards.shape)}")

  t_steps = rewards.shape[0]
  advantages = torch.zeros_like(rewards)
  last_adv = torch.zeros_like(last_values)
  next_values = last_values
  for step in reversed(range(t_steps)):
    not_terminal = (1.0 - dones[step]).unsqueeze(-1).to(rewards.dtype)
    delta = rewards[step] + not_terminal * gamma * next_values - values[step]
    last_adv = delta + not_terminal * gamma * lam * last_adv
    advantages[step] = last_adv
    next_values = values[step]
  returns = advantages + values
  return advantages, returns
