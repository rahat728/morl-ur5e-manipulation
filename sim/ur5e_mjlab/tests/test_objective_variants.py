"""Tests for the E1 objective variants (force-squared energy, action-rate smooth).

Run from `sim/ur5e_mjlab/`:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_objective_variants.py -q
"""

from __future__ import annotations

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

import mdp as ur5e_mdp
from morl import MORL_REWARD_SCALES, MoVecEnvWrapper, make_morl_env_cfg
from reaching_env_cfg import COMMAND_NAME, EE_SITE
from ur5e_constants import UR5E_ACTUATOR_FORCE_LIMITS


def test_morl_env_uses_new_objective_variants() -> None:
  cfg = make_morl_env_cfg(2, action_rate_limit_rad_s=0.6)
  assert cfg.rewards["energy"].func is ur5e_mdp.r_energy_force_sq
  assert cfg.rewards["smooth"].func is ur5e_mdp.r_smooth
  assert cfg.rewards["energy"].params["force_scale"] == (150.0, 150.0, 150.0, 28.0, 28.0, 28.0)
  for name, scale in MORL_REWARD_SCALES.items():
    assert cfg.rewards[name].weight == 1.0 / scale

  # The legacy single-objective env must keep the validated gate terms.
  legacy = make_morl_env_cfg(
    2, energy_objective="abs_power", smooth_objective="acceleration"
  )
  assert legacy.rewards["energy"].func is ur5e_mdp.r_energy
  assert legacy.rewards["smooth"].func is ur5e_mdp.r_smooth


def test_energy_force_sq_normalizes_each_actuator() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(1, action_rate_limit_rad_s=0.6), device="cpu"
  )
  vec = MoVecEnvWrapper(env)
  try:
    env.seed(42)
    vec.reset()
    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
    vec.step(actions)
    robot = env.scene["robot"]
    force = robot.data.actuator_force
    scales = torch.tensor(
      UR5E_ACTUATOR_FORCE_LIMITS, device=force.device, dtype=force.dtype
    )
    expected = -torch.sum(torch.square(force / scales), dim=-1)
    actual = ur5e_mdp.r_energy_force_sq(
      env,
      SceneEntityCfg("robot", actuator_names=(".*",)),
      force_scale=UR5E_ACTUATOR_FORCE_LIMITS,
    )
    torch.testing.assert_close(actual, expected)
  finally:
    vec.close()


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
  finally:
    vec.close()


def test_action_rate_masks_first_step() -> None:
  """Step 0 must not charge the full posture offset from home."""
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(
      2,
      action_rate_limit_rad_s=0.6,
      smooth_objective="action_rate",
    ),
    device="cpu",
  )
  vec = MoVecEnvWrapper(env)
  try:
    env.seed(42)
    obs, _ = vec.reset()
    action = torch.ones(env.num_envs, env.action_manager.total_action_dim)
    obs, _, _, _ = vec.step(action)
    first = ur5e_mdp.get_reward_vector(env)[:, 2]
    assert torch.allclose(first, torch.zeros_like(first))

    action = action + 0.1
    obs, _, _, _ = vec.step(action)
    second = ur5e_mdp.get_reward_vector(env)[:, 2]
    assert (second < 0).all()
  finally:
    vec.close()


def test_unknown_variant_rejected() -> None:
  with pytest.raises(ValueError):
    make_morl_env_cfg(1, energy_objective="nope")
  with pytest.raises(ValueError):
    make_morl_env_cfg(1, smooth_objective="nope")


def test_success_gate_penalty_is_wired_off_by_default() -> None:
  default = make_morl_env_cfg(1)
  assert default.rewards["success"].params["gate_penalty"] == 0.0
  assert default.rewards["success"].params["gate_threshold"] == 0.05

  gated = make_morl_env_cfg(1, success_gate_penalty=0.5, success_gate_threshold=0.04)
  params = gated.rewards["success"].params
  assert params["gate_penalty"] == 0.5
  assert params["gate_threshold"] == 0.04


def test_success_gate_penalty_only_outside_the_gate() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(1, action_rate_limit_rad_s=0.6), device="cpu"
  )
  vec = MoVecEnvWrapper(env)
  try:
    env.seed(42)
    vec.reset()
    vec.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim))
    robot = env.scene["robot"]
    ee = robot.data.site_pos_w[:, robot.find_sites(EE_SITE)[0]].squeeze(1)
    command = env.command_manager.get_term(COMMAND_NAME)
    kwargs = dict(
      command_name=COMMAND_NAME,
      std=0.5,
      std_fine=0.1,
      distance_weight=0.1,
      asset_cfg=SceneEntityCfg("robot", site_names=(EE_SITE,)),
      gate_threshold=0.05,
      gate_penalty=0.5,
    )
    command.target_pos = ee + torch.tensor([[0.02, 0.0, 0.0]])
    inside = ur5e_mdp.r_success(env, **kwargs)
    inside_ungated = ur5e_mdp.r_success(env, **dict(kwargs, gate_penalty=0.0))
    command.target_pos = ee + torch.tensor([[0.10, 0.0, 0.0]])
    outside = ur5e_mdp.r_success(env, **kwargs)
    outside_ungated = ur5e_mdp.r_success(env, **dict(kwargs, gate_penalty=0.0))
    torch.testing.assert_close(inside, inside_ungated)
    torch.testing.assert_close(outside, outside_ungated - 0.5)
  finally:
    vec.close()


def test_success_gate_window_limits_penalty_to_terminal_steps() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(1, action_rate_limit_rad_s=0.6), device="cpu"
  )
  vec = MoVecEnvWrapper(env)
  try:
    env.seed(42)
    vec.reset()
    vec.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim))
    robot = env.scene["robot"]
    ee = robot.data.site_pos_w[:, robot.find_sites(EE_SITE)[0]].squeeze(1)
    command = env.command_manager.get_term(COMMAND_NAME)
    command.target_pos = ee + torch.tensor([[0.10, 0.0, 0.0]])
    kwargs = dict(
      command_name=COMMAND_NAME,
      std=0.5,
      std_fine=0.1,
      distance_weight=0.1,
      asset_cfg=SceneEntityCfg("robot", site_names=(EE_SITE,)),
      gate_threshold=0.05,
      gate_penalty=0.5,
      gate_window_steps=10,
    )
    ungated = ur5e_mdp.r_success(env, **dict(kwargs, gate_penalty=0.0))

    # Early in the episode the window is not active: no gate penalty.
    env.episode_length_buf[:] = 1
    torch.testing.assert_close(ur5e_mdp.r_success(env, **kwargs), ungated)

    # Inside the final window the penalty applies.
    env.episode_length_buf[:] = env.max_episode_length - 1
    torch.testing.assert_close(
      ur5e_mdp.r_success(env, **kwargs), ungated - 0.5
    )
  finally:
    vec.close()
