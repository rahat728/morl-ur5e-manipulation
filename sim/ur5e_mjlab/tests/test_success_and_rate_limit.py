"""Tests for the stricter success gate and the joint-target rate limiter."""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv

from morl import make_morl_env_cfg
from reaching_env_cfg import COMMAND_NAME, make_ur5e_reaching_env_cfg
from single_objective_setup import make_env_cfg


def _command(env: ManagerBasedRlEnv):
  return env.command_manager.get_term(COMMAND_NAME)


def _move_target_to_ee(env: ManagerBasedRlEnv) -> None:
  command = _command(env)
  command.target_pos[:] = command._ee_pos_w()


def _move_target_far(env: ManagerBasedRlEnv) -> None:
  _command(env).target_pos[:] += 10.0


def test_success_defaults_to_final() -> None:
  assert make_ur5e_reaching_env_cfg(1).commands[COMMAND_NAME].success_mode == "final"
  assert make_env_cfg("success", 1).commands[COMMAND_NAME].success_mode == "final"
  assert make_morl_env_cfg(1).commands[COMMAND_NAME].success_mode == "final"


def test_final_success_is_not_sticky() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_env_cfg("success", 2, fixed_target=True, play=True),
    device="cpu",
  )
  try:
    command = _command(env)
    _move_target_to_ee(env)
    command._update_metrics()
    assert bool((command.metrics["episode_success"] == 1).all())

    _move_target_far(env)
    command._update_metrics()
    assert bool((command.metrics["episode_success"] == 0).all())
  finally:
    env.close()


def test_ever_success_remains_sticky() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_env_cfg("success", 2, fixed_target=True, play=True, success_mode="ever"),
    device="cpu",
  )
  try:
    command = _command(env)
    _move_target_to_ee(env)
    command._update_metrics()
    _move_target_far(env)
    command._update_metrics()
    assert bool((command.metrics["episode_success"] == 1).all())
  finally:
    env.close()


def test_dwell_success_requires_consecutive_steps() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_env_cfg(
      "success",
      2,
      fixed_target=True,
      play=True,
      success_mode="dwell",
      success_dwell_steps=3,
    ),
    device="cpu",
  )
  try:
    command = _command(env)
    _move_target_to_ee(env)

    command._update_metrics()
    command._update_metrics()
    assert bool((command.metrics["episode_success"] == 0).all())

    command._update_metrics()
    assert bool((command.metrics["episode_success"] == 1).all())

    _move_target_far(env)
    command._update_metrics()
    assert bool((command.metrics["episode_success"] == 1).all())
  finally:
    env.close()


def test_rate_limiter_caps_applied_target_but_keeps_raw_action() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_env_cfg(
      "success",
      2,
      fixed_target=True,
      play=True,
      action_rate_limit_rad_s=1.0,
    ),
    device="cpu",
  )
  try:
    term = env.action_manager.get_term("joint_pos")
    offset = term._offset
    assert isinstance(offset, torch.Tensor)
    max_delta = 1.0 * env.step_dt

    raw = torch.full((env.num_envs, term.action_dim), 10.0)
    term.process_actions(raw)
    first_delta = term.limited_target - offset
    assert float(first_delta.abs().max()) <= max_delta + 1e-6
    assert torch.allclose(term.raw_action, raw)

    previous = term.limited_target.clone()
    term.process_actions(raw)
    second_delta = term.limited_target - previous
    assert float(second_delta.abs().max()) <= max_delta + 1e-6
    assert bool((second_delta > 0.99 * max_delta).all())
  finally:
    env.close()
