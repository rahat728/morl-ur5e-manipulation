"""Tests for the MORL vector-reward plumbing.

Run from `sim/ur5e_mjlab/`:

    uv run --with mjlab --with pytest python -m pytest tests/test_morl_gae.py
"""

from __future__ import annotations

import torch

from morl import MoVecEnvWrapper, bootstrap_timeouts, compute_gae_multi


def scalar_gae(
  rewards: torch.Tensor,
  values: torch.Tensor,
  dones: torch.Tensor,
  last_values: torch.Tensor,
  gamma: float,
  lam: float,
) -> torch.Tensor:
  """Reference scalar GAE matching rsl_rl's PPO.compute_returns loop."""
  advantages = torch.zeros_like(rewards)
  last_adv = torch.zeros_like(last_values)
  next_values = last_values
  for step in reversed(range(rewards.shape[0])):
    not_terminal = 1.0 - dones[step]
    delta = rewards[step] + not_terminal * gamma * next_values - values[step]
    last_adv = delta + not_terminal * gamma * lam * last_adv
    advantages[step] = last_adv
    next_values = values[step]
  return advantages


def test_identical_heads_match_scalar_gae() -> None:
  torch.manual_seed(0)
  steps, envs, comps = 7, 4, 3
  reward = torch.randn(steps, envs)
  value = torch.randn(steps, envs)
  dones = (torch.rand(steps, envs) < 0.2).float()
  last_value = torch.randn(envs)
  gamma, lam = 0.99, 0.95

  ref = scalar_gae(reward, value, dones, last_value, gamma, lam)
  adv, ret = compute_gae_multi(
    reward.unsqueeze(-1).repeat(1, 1, comps),
    value.unsqueeze(-1).repeat(1, 1, comps),
    dones,
    last_value.unsqueeze(-1).repeat(1, comps),
    gamma,
    lam,
  )

  for c in range(comps):
    torch.testing.assert_close(adv[..., c], ref)
  torch.testing.assert_close(ret, adv + value.unsqueeze(-1).repeat(1, 1, comps))


def test_sum_of_head_gae_equals_gae_of_sum() -> None:
  torch.manual_seed(1)
  steps, envs, comps = 9, 5, 3
  rewards = torch.randn(steps, envs, comps)
  values = torch.randn(steps, envs, comps)
  dones = (torch.rand(steps, envs) < 0.15).float()
  last_values = torch.randn(envs, comps)
  gamma, lam = 0.99, 0.95

  adv, _ = compute_gae_multi(rewards, values, dones, last_values, gamma, lam)
  ref = scalar_gae(
    rewards.sum(-1),
    values.sum(-1),
    dones,
    last_values.sum(-1),
    gamma,
    lam,
  )
  torch.testing.assert_close(adv.sum(-1), ref)


def test_timeout_bootstrap_broadcasts_per_head() -> None:
  rewards = torch.zeros(4, 3)
  values = torch.arange(12, dtype=torch.float32).reshape(4, 3)
  time_outs = torch.tensor([1.0, 0.0, 0.5, 0.0])
  gamma = 0.9

  out = bootstrap_timeouts(rewards, values, time_outs, gamma)
  expected = rewards + gamma * values * time_outs.unsqueeze(-1)
  torch.testing.assert_close(out, expected)
  torch.testing.assert_close(out[1], torch.zeros(3))
  torch.testing.assert_close(out[0], gamma * values[0])


def test_wrapper_exposes_vector_and_keeps_scalar_reward() -> None:
  from mjlab.envs import ManagerBasedRlEnv

  from reaching_env_cfg import make_ur5e_reaching_env_cfg

  env = ManagerBasedRlEnv(cfg=make_ur5e_reaching_env_cfg(2), device="cpu")
  vec = MoVecEnvWrapper(env)
  try:
    assert vec.reward_components == 3
    assert vec.reward_component_names == ["success", "energy", "smooth"]
    assert vec.reward_component_task_rew == ["success"]

    actions = torch.zeros(vec.num_envs, env.action_manager.total_action_dim)
    _, rewards, _, extras = vec.step(actions)

    assert rewards.shape == (vec.num_envs,)
    reward_vec = extras["reward_vec"]
    assert reward_vec.shape == (vec.num_envs, 3)
    torch.testing.assert_close(reward_vec.sum(-1), rewards, atol=1e-5, rtol=0)
  finally:
    vec.close()
