"""Tests for preference conditioning and BC checkpoint conversion (step 3).

Run from `sim/ur5e_mjlab/`:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest \
        python -m pytest tests/test_morl_preferences.py -q
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv
from tensordict import TensorDict

from convert_bc_checkpoint import convert_checkpoint
from morl import (
  MoVecEnvWrapper,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)
from reaching_env_cfg import PREFERENCE_COMMAND_NAME


def test_preference_command_dirichlet_and_special_rows() -> None:
  env = ManagerBasedRlEnv(cfg=make_morl_env_cfg(4, preference=True), device="cpu")
  vec = MoVecEnvWrapper(env)
  command = env.command_manager.get_term(PREFERENCE_COMMAND_NAME)
  try:
    # Interior samples: rows on the simplex, not all equal.
    command.cfg.special_prob = 0.0
    rows = []
    for _ in range(20):
      vec.reset()
      rows.append(command.preference.clone())
    samples = torch.cat(rows, dim=0)
    assert torch.allclose(samples.sum(-1), torch.ones(samples.shape[0]), atol=1e-5)
    assert (samples >= 0).all()
    assert len({tuple(r) for r in samples.round(decimals=6).tolist()}) > 1

    # special_prob=1 must land on a vertex or edge midpoint.
    command.cfg.special_prob = 1.0
    vec.reset()
    allowed = {
      (1.0, 0.0, 0.0),
      (0.0, 1.0, 0.0),
      (0.0, 0.0, 1.0),
      (0.5, 0.5, 0.0),
      (0.5, 0.0, 0.5),
      (0.0, 0.5, 0.5),
    }
    got = {tuple(r) for r in command.preference.round(decimals=6).tolist()}
    assert got <= allowed, got
  finally:
    vec.close()


def test_preference_command_fixed_lambda_setter() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(3, preference=True, fixed_lambda=(0.2, 0.3, 0.5)),
    device="cpu",
  )
  vec = MoVecEnvWrapper(env)
  command = env.command_manager.get_term(PREFERENCE_COMMAND_NAME)
  try:
    vec.reset()
    expected = torch.tensor([0.2, 0.3, 0.5])
    torch.testing.assert_close(command.preference, expected.expand(3, 3))

    # Setter applies immediately and survives resets.
    command.set_fixed_lambda((0.0, 1.0, 0.0))
    torch.testing.assert_close(
      command.preference, torch.tensor([0.0, 1.0, 0.0]).expand(3, 3)
    )
    vec.reset()
    torch.testing.assert_close(
      command.preference, torch.tensor([0.0, 1.0, 0.0]).expand(3, 3)
    )

    # Clearing it restores per-episode sampling.
    command.set_fixed_lambda(None)
    vec.reset()
    assert not torch.allclose(
      command.preference, torch.tensor([0.0, 1.0, 0.0]).expand(3, 3)
    )
  finally:
    vec.close()


def test_env_appends_lambda_last_and_without_noise() -> None:
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(4, preference=True, fixed_lambda=(0.1, 0.2, 0.7)),
    device="cpu",
  )
  vec = MoVecEnvWrapper(env)
  command = env.command_manager.get_term(PREFERENCE_COMMAND_NAME)
  try:
    obs, _ = vec.reset()
    assert obs["actor"].shape == (4, 27)
    assert obs["critic"].shape == (4, 27)
    # Actor group has corruption enabled, λ must still be exact.
    torch.testing.assert_close(obs["actor"][:, -3:], command.preference)
    torch.testing.assert_close(obs["critic"][:, -3:], command.preference)

    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
    obs, _, _, _ = vec.step(actions)
    torch.testing.assert_close(obs["actor"][:, -3:], command.preference)
  finally:
    vec.close()


def test_convert_bc_checkpoint_preserves_columns(tmp_path) -> None:
  torch.manual_seed(0)
  actor = {
    "distribution.std_param": torch.full((6,), 0.05),
    "mlp.0.weight": torch.randn(128, 24),
    "mlp.0.bias": torch.randn(128),
    "mlp.2.weight": torch.randn(128, 128),
    "mlp.2.bias": torch.randn(128),
    "mlp.4.weight": torch.randn(6, 128),
    "mlp.4.bias": torch.randn(6),
  }
  source = tmp_path / "bc.pt"
  target = tmp_path / "bc_lambda.pt"
  torch.save(
    {"actor_state_dict": actor, "critic_state_dict": {}, "iter": 7, "infos": {"a": 1}},
    source,
  )

  info = convert_checkpoint(source, target)
  assert info["old_shape"] == (128, 24)
  assert info["new_shape"] == (128, 27)

  converted = torch.load(target, map_location="cpu", weights_only=False)
  weight = converted["actor_state_dict"]["mlp.0.weight"]
  assert weight.shape == (128, 27)
  torch.testing.assert_close(weight[:, :24], actor["mlp.0.weight"])
  assert torch.count_nonzero(weight[:, 24:]).item() == 0
  assert converted["actor_state_dict"]["mlp.2.weight"].shape == (128, 128)
  assert converted["iter"] == 0
  assert converted["infos"]["a"] == 1
  assert converted["infos"]["bc_conversion"]["old_shape"] == [128, 24]
  # Critic/optimizer must not be carried over.
  assert "critic_state_dict" not in converted
  assert "optimizer_state_dict" not in converted

  # Refuse to clobber unless asked.
  try:
    convert_checkpoint(source, target)
  except FileExistsError:
    pass
  else:
    raise AssertionError("existing output should raise FileExistsError")


def test_per_sample_lambda_weights(tmp_path) -> None:
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(4, preference=True, fixed_lambda=(1.0, 0.0, 0.0)),
    device="cpu",
  )
  vec = MoVecEnvWrapper(env)
  try:
    cfg = make_morl_runner_cfg(
      steps_per_env=4,
      iterations=1,
      num_learning_epochs=1,
      num_mini_batches=1,
      experiment_name="pref_unit",
    )
    runner = make_morl_runner(
      vec, cfg, tmp_path, "cpu", reward_weights=[1.0, 0.0, 0.0],
      use_preferences=True, preference_power=1.0,
    )
    alg = runner.alg
    assert alg.use_preferences is True
    assert alg._raw_actor.mlp[0].in_features == 27
    assert alg._raw_critic.mlp[-1].out_features == 3

    batch = type("Batch", (), {})()
    lam = torch.tensor(
      [[0.2, 0.3, 0.5], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]
    )
    batch.advantages = torch.zeros(4, 3)
    batch.observations = TensorDict(
      {"actor": torch.cat([torch.zeros(4, 24), lam], dim=-1)},
      batch_size=[4],
    )
    weights = alg._batch_weights(batch)
    torch.testing.assert_close(weights, lam)

    # p=2 reweights and renormalises λ².
    alg.preference_power = 2.0
    weights = alg._batch_weights(batch)
    expected = lam**2
    expected = expected / expected.sum(-1, keepdim=True)
    torch.testing.assert_close(weights, expected)

    # One real rollout/update exercises the full path.
    alg.preference_power = 1.0
    runner.learn(1)
    assert set(alg.explained_variance) == {"success", "energy", "smooth"}
  finally:
    vec.close()
