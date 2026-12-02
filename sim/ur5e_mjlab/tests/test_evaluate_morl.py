"""Smoke tests for the fixed-preference MORL evaluator (step 5).

Run from `sim/ur5e_mjlab/`:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest \
        python -m pytest tests/test_evaluate_morl.py -q
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnv

from evaluate_morl import _evaluate
from morl import (
  MoVecEnvWrapper,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)
from reaching_env_cfg import COMMAND_NAME


def test_morl_env_fixed_target_flag() -> None:
  cfg = make_morl_env_cfg(2, preference=True, fixed_target=True)
  command = cfg.commands[COMMAND_NAME]
  assert command.difficulty == "fixed"
  assert command.fixed_target == (0.4, 0.0, 0.3)


def test_evaluate_returns_all_fields(tmp_path) -> None:
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(2, play=True, preference=True, fixed_target=True),
    device="cpu",
  )
  vec = MoVecEnvWrapper(env)
  try:
    runner_cfg = make_morl_runner_cfg(
      steps_per_env=2,
      iterations=1,
      num_learning_epochs=1,
      num_mini_batches=1,
      experiment_name="morl_eval_unit",
    )
    runner = make_morl_runner(
      vec,
      runner_cfg,
      tmp_path,
      "cpu",
      reward_weights=[1.0, 0.0, 0.0],
      use_preferences=True,
    )
    row = _evaluate(vec, runner.alg._raw_actor, env, (0.2, 0.3, 0.5), 3, "cpu")

    assert row["lambda"] == [0.2, 0.3, 0.5]
    assert row["steps"] == 3
    assert 0.0 <= row["success_rate"] <= 1.0
    assert row["min_error_mean"] >= 0.0
    assert row["ee_speed_max"] >= row["ee_speed_p95"] >= 0.0
    assert 0.0 <= row["self_collision_frac"] <= 1.0
    assert set(row["returns"]) == {"success", "energy", "smooth"}
  finally:
    vec.close()


def test_evaluate_drops_timeout_transition(tmp_path) -> None:
  """A done returned by `vec.step` is post-reset; do not record it."""
  cfg = make_morl_env_cfg(2, play=True, preference=True, fixed_target=True)
  cfg.episode_length_s = 0.1  # 5 policy steps at dt=0.02.
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  vec = MoVecEnvWrapper(env)
  try:
    runner_cfg = make_morl_runner_cfg(
      steps_per_env=2,
      iterations=1,
      num_learning_epochs=1,
      num_mini_batches=1,
      experiment_name="morl_eval_timeout_unit",
    )
    runner = make_morl_runner(
      vec,
      runner_cfg,
      tmp_path,
      "cpu",
      reward_weights=[1.0, 0.0, 0.0],
      use_preferences=True,
    )
    row = _evaluate(vec, runner.alg._raw_actor, env, (1.0, 0.0, 0.0), 10, "cpu")

    assert env.max_episode_length == 5
    assert row["steps"] == env.max_episode_length - 1
  finally:
    vec.close()
