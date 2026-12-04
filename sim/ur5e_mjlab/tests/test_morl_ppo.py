"""Tests for the fixed-weight multi-head PPO baseline (step 2).

Run from `sim/ur5e_mjlab/`:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_morl_ppo.py -q
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from morl import (
  MORL_REWARD_SCALES,
  MORL_REWARD_WEIGHTS,
  MoVecEnvWrapper,
  MultiHeadRolloutStorage,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)


def test_morl_env_uses_fixed_scales_and_three_terms() -> None:
  from mjlab.envs import ManagerBasedRlEnv

  cfg = make_morl_env_cfg(2)
  assert tuple(cfg.rewards) == ("success", "energy", "smooth")
  for name, scale in MORL_REWARD_SCALES.items():
    assert cfg.rewards[name].weight == MORL_REWARD_WEIGHTS[name]
    assert cfg.rewards[name].weight == 1.0 / scale
  assert cfg.rewards["success"].params["collision_weight"] == 0.5
  assert cfg.rewards["success"].params["std_fine"] == 0.1
  assert cfg.rewards["success"].params["distance_weight"] == 0.1
  assert cfg.scale_rewards_by_dt is False

  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  vec = MoVecEnvWrapper(env)
  try:
    actions = torch.zeros(vec.num_envs, env.action_manager.total_action_dim)
    _, rewards, _, extras = vec.step(actions)
    vec_rewards = extras["reward_vec"]
    assert vec_rewards.shape == (vec.num_envs, 3)
    torch.testing.assert_close(vec_rewards.sum(-1), rewards, atol=1e-5, rtol=0)
  finally:
    vec.close()


def test_storage_vector_buffers_and_generator() -> None:
  envs, steps, comps, action_dim = 5, 7, 3, 6
  obs = TensorDict(
    {
      "actor": torch.zeros(envs, 24),
      "critic": torch.zeros(envs, 24),
    },
    batch_size=[envs],
  )
  storage = MultiHeadRolloutStorage("rl", envs, steps, obs, [action_dim], comps)

  assert storage.rewards.shape == (steps, envs, comps)
  assert storage.values.shape == (steps, envs, comps)
  assert storage.returns.shape == (steps, envs, comps)
  assert storage.advantages.shape == (steps, envs, comps)

  for i in range(steps):
    t = MultiHeadRolloutStorage.Transition()
    t.observations = obs.clone()
    t.actions = torch.full((envs, action_dim), float(i))
    t.rewards = torch.arange(envs * comps, dtype=torch.float32).reshape(envs, comps) + i
    t.dones = torch.zeros(envs)
    t.values = torch.ones(envs, comps)
    t.actions_log_prob = torch.zeros(envs)
    t.distribution_params = (torch.zeros(envs, action_dim),)
    t.hidden_states = (None, None)
    storage.add_transition(t)

  storage.advantages = torch.arange(steps * envs * comps, dtype=torch.float32).reshape(
    steps, envs, comps
  )
  storage.returns = storage.advantages + storage.values

  batches = list(storage.mini_batch_generator(num_mini_batches=1, num_epochs=1))
  assert len(batches) == 1
  batch = batches[0]
  assert batch.advantages.shape == (steps * envs, comps)
  assert batch.returns.shape == (steps * envs, comps)
  assert batch.values.shape == (steps * envs, comps)

  # A wrong reward width must be rejected rather than silently broadcast.
  storage.step = 0
  t = MultiHeadRolloutStorage.Transition()
  t.observations = obs.clone()
  t.actions = torch.zeros(envs, action_dim)
  t.rewards = torch.zeros(envs, comps + 1)
  t.dones = torch.zeros(envs)
  t.values = torch.ones(envs, comps)
  t.actions_log_prob = torch.zeros(envs)
  t.distribution_params = (torch.zeros(envs, action_dim),)
  t.hidden_states = (None, None)
  try:
    storage.add_transition(t)
  except ValueError:
    pass
  else:
    raise AssertionError("wrong reward width should raise ValueError")


def test_multihead_ppo_runs_one_iteration(tmp_path) -> None:
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg=make_morl_env_cfg(2), device="cpu")
  vec = MoVecEnvWrapper(env)
  try:
    cfg = make_morl_runner_cfg(
      steps_per_env=4,
      iterations=1,
      num_learning_epochs=1,
      num_mini_batches=1,
      experiment_name="morl_test",
    )
    runner = make_morl_runner(
      vec, cfg, tmp_path, "cpu", reward_weights=[0.6, 0.2, 0.2]
    )
    alg = runner.alg

    assert type(alg).__name__ == "MultiHeadPPO"
    assert alg.storage.rewards.shape == (4, 2, 3)
    assert alg.critic.mlp[-1].out_features == 3
    torch.testing.assert_close(
      alg.reward_weights, torch.tensor([0.6, 0.2, 0.2])
    )

    runner.learn(1)

    assert set(alg.explained_variance) == {"success", "energy", "smooth"}
    assert all(torch.isfinite(torch.tensor(v)) for v in alg.explained_variance.values())
    assert alg.storage.step == 0  # cleared after update
  finally:
    vec.close()


def test_bc_anchor_freezes_actor_copy_and_updates(tmp_path) -> None:
  """The optional BC anchor freezes a copy and survives a training update."""
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg=make_morl_env_cfg(2), device="cpu")
  vec = MoVecEnvWrapper(env)
  try:
    cfg = make_morl_runner_cfg(
      steps_per_env=4,
      iterations=1,
      num_learning_epochs=1,
      num_mini_batches=1,
      experiment_name="morl_anchor_test",
    )
    runner = make_morl_runner(
      vec, cfg, tmp_path, "cpu", reward_weights=[1.0, 0.0, 0.0]
    )
    alg = runner.alg
    assert alg.bc_actor is None and alg.bc_coef == 0.0

    alg.set_bc_anchor(100.0)
    assert alg.bc_coef == 100.0
    assert alg.bc_actor is not None
    assert all(not p.requires_grad for p in alg.bc_actor.parameters())
    # The anchor must not share parameters with the trainable actor.
    actor_ids = {id(p) for p in alg.actor.parameters()}
    assert all(id(p) not in actor_ids for p in alg.bc_actor.parameters())

    runner.learn(1)
    assert set(alg.explained_variance) == {"success", "energy", "smooth"}

    alg.set_bc_anchor(0.0)
    assert alg.bc_actor is None and alg.bc_coef == 0.0

    try:
      alg.set_bc_anchor(-1.0)
    except ValueError:
      pass
    else:
      raise AssertionError("negative anchor coefficient should raise ValueError")
  finally:
    vec.close()


def test_freeze_log_std_preserves_action_noise(tmp_path) -> None:
  """BC finetuning can freeze std while leaving the action mean trainable."""
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg=make_morl_env_cfg(2), device="cpu")
  vec = MoVecEnvWrapper(env)
  try:
    cfg = make_morl_runner_cfg(
      steps_per_env=4,
      iterations=1,
      num_learning_epochs=1,
      num_mini_batches=1,
      experiment_name="morl_freeze_std_test",
    )
    runner = make_morl_runner(
      vec, cfg, tmp_path, "cpu", reward_weights=[1.0, 0.0, 0.0]
    )
    alg = runner.alg
    alg.freeze_log_std()
    std = alg.actor.distribution.std_param
    assert not std.requires_grad
    before = std.detach().clone()
    runner.learn(1)
    torch.testing.assert_close(std.detach(), before)
  finally:
    vec.close()


def test_fixed_schedule_keeps_learning_rate(tmp_path) -> None:
  """Adaptive KL can lift lr to 1e-2; a fixed schedule must not move it."""
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg=make_morl_env_cfg(2), device="cpu")
  vec = MoVecEnvWrapper(env)
  try:
    cfg = make_morl_runner_cfg(
      steps_per_env=4,
      iterations=1,
      num_learning_epochs=1,
      num_mini_batches=1,
      learning_rate=1e-5,
      schedule="fixed",
      experiment_name="morl_fixed_lr_test",
    )
    runner = make_morl_runner(
      vec, cfg, tmp_path, "cpu", reward_weights=[1.0, 0.0, 0.0]
    )
    alg = runner.alg
    assert alg.schedule == "fixed"
    assert alg.learning_rate == 1e-5
    assert alg.normalize_advantage_per_mini_batch is False

    runner.learn(1)
    assert alg.learning_rate == 1e-5
    assert all(g["lr"] == 1e-5 for g in alg.optimizer.param_groups)
  finally:
    vec.close()


def _actor_obs(alg, batch_size: int = 3) -> TensorDict:
  return TensorDict(
    {"actor": torch.randn(batch_size, alg.actor.mlp[0].in_features)},
    batch_size=[batch_size],
  )


def test_residual_actor_is_identity_at_init_and_bounded(tmp_path) -> None:
  """π = π_BC + Δ must start exactly at BC and keep |Δ| <= max_delta."""
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg=make_morl_env_cfg(2), device="cpu")
  vec = MoVecEnvWrapper(env)
  try:
    cfg = make_morl_runner_cfg(
      steps_per_env=4,
      iterations=1,
      num_learning_epochs=1,
      num_mini_batches=1,
      experiment_name="morl_residual_test",
    )
    runner = make_morl_runner(
      vec, cfg, tmp_path, "cpu", reward_weights=[1.0, 0.0, 0.0]
    )
    alg = runner.alg
    obs = _actor_obs(alg)
    with torch.no_grad():
      before = alg.actor(obs.clone()).clone()

    alg.enable_residual(0.25)
    with torch.no_grad():
      after = alg.actor(obs.clone())
    torch.testing.assert_close(after, before, atol=1e-6, rtol=0)

    residual = alg.actor.mlp
    assert type(residual).__name__ == "ResidualMLP"
    assert all(not p.requires_grad for p in residual.base.parameters())
    assert any(p.requires_grad for p in residual.delta.parameters())
    delta_ids = {id(p) for p in residual.delta.parameters()}
    optimizer_ids = {
      id(p) for group in alg.optimizer.param_groups for p in group["params"]
    }
    assert delta_ids <= optimizer_ids

    runner.learn(1)
    with torch.no_grad():
      latent = alg.actor.get_latent(obs.clone())
      base_out = residual.base(latent)
      total = residual(latent)
    assert (total - base_out).abs().max() <= 0.25 + 1e-6

    # Save/reload a residual checkpoint the same way the evaluator does:
    # rebuild the structure first, then strict-load the actor state dict.
    checkpoint = tmp_path / "residual.pt"
    saved = alg.save()
    saved["iter"] = 0
    saved["infos"] = {}
    torch.save(saved, checkpoint)
    with torch.no_grad():
      expected = alg.actor(obs.clone()).clone()
    runner2 = make_morl_runner(
      vec,
      make_morl_runner_cfg(
        steps_per_env=4,
        iterations=1,
        num_learning_epochs=1,
        num_mini_batches=1,
        experiment_name="morl_residual_test",
      ),
      tmp_path / "reload",
      "cpu",
      reward_weights=[1.0, 0.0, 0.0],
    )
    runner2.alg.enable_residual(0.25)
    runner2.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cpu")
    with torch.no_grad():
      reloaded = runner2.alg.actor(obs.clone())
    torch.testing.assert_close(reloaded, expected, atol=1e-6, rtol=0)
  finally:
    vec.close()


def test_critic_warmup_leaves_actor_unchanged(tmp_path) -> None:
  """During critic warmup only the value heads should receive updates."""
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg=make_morl_env_cfg(2), device="cpu")
  vec = MoVecEnvWrapper(env)
  try:
    cfg = make_morl_runner_cfg(
      steps_per_env=4,
      iterations=1,
      num_learning_epochs=1,
      num_mini_batches=1,
      experiment_name="morl_warmup_test",
    )
    runner = make_morl_runner(
      vec, cfg, tmp_path, "cpu", reward_weights=[1.0, 0.0, 0.0]
    )
    alg = runner.alg
    actor_before = [p.detach().clone() for p in alg.actor.parameters()]
    critic_before = [p.detach().clone() for p in alg.critic.parameters()]

    alg.set_critic_warmup(1)
    runner.learn(1)

    assert alg.critic_warmup_remaining == 0
    for old, new in zip(actor_before, alg.actor.parameters()):
      torch.testing.assert_close(old, new)
    assert any(
      not torch.equal(old, new)
      for old, new in zip(critic_before, alg.critic.parameters())
    )
  finally:
    vec.close()
