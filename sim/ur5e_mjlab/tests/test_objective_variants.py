"""Tests for the E1 objective variants (force-squared energy, action-rate smooth).

Run from `sim/ur5e_mjlab/`:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_objective_variants.py -q
"""

from __future__ import annotations

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

import mdp as ur5e_mdp
from morl import MORL_REWARD_SCALES, MoVecEnvWrapper, make_morl_env_cfg


def test_morl_env_uses_new_objective_variants() -> None:
  cfg = make_morl_env_cfg(2, action_rate_limit_rad_s=0.6)
  assert cfg.rewards["energy"].func is ur5e_mdp.r_energy_force_sq
  assert cfg.rewards["smooth"].func is ur5e_mdp.r_action_rate
  for name, scale in MORL_REWARD_SCALES.items():
    assert cfg.rewards[name].weight == 1.0 / scale

  # The single-objective env must keep the validated gate terms.
  legacy = make_morl_env_cfg(
    2, energy_objective="abs_power", smooth_objective="acceleration"
  )
  assert legacy.rewards["energy"].func is ur5e_mdp.r_energy
  assert legacy.rewards["smooth"].func is ur5e_mdp.r_smooth


def test_new_objectives_step_finite_and_sum_to_scalar() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(2, action_rate_limit_rad_s=0.6), device="cpu"
  )
  vec = MoVecEnvWrapper(env)
  try:
    env.seed(42)
    obs, _ = vec.reset()
    for _ in range(3):
      actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
      obs, reward, _, _ = vec.step(actions)
      vector = ur5e_mdp.get_reward_vector(env)
      assert torch.isfinite(vector).all()
      assert vector.shape == (env.num_envs, 3)
      torch.testing.assert_close(vector.sum(-1), reward, atol=1e-5, rtol=0)
      assert (vector[:, 1] <= 0).all()
      assert (vector[:, 2] <= 0).all()
    # Two identical zero actions -> zero commanded change.
    assert torch.allclose(vector[:, 2], torch.zeros_like(vector[:, 2]), atol=1e-8)
  finally:
    vec.close()


def test_unknown_variant_rejected() -> None:
  with pytest.raises(ValueError):
    make_morl_env_cfg(1, energy_objective="nope")
  with pytest.raises(ValueError):
    make_morl_env_cfg(1, smooth_objective="nope")
