"""Tests for PCGrad and MORL metric routing (step 4).

Run from `sim/ur5e_mjlab/`:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest \
        python -m pytest tests/test_morl_pcgrad.py -q
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv

from morl import (
  MoVecEnvWrapper,
  MorlLogger,
  MorlOnPolicyRunner,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)


def _make_alg(tmp_path, **runner_kwargs):
  env = ManagerBasedRlEnv(cfg=make_morl_env_cfg(2), device="cpu")
  vec = MoVecEnvWrapper(env)
  cfg = make_morl_runner_cfg(
    steps_per_env=2,
    iterations=1,
    num_learning_epochs=1,
    num_mini_batches=1,
    experiment_name="pcgrad_unit",
  )
  runner = make_morl_runner(
    vec, cfg, tmp_path, "cpu", reward_weights=[1.0, 0.0, 0.0], **runner_kwargs
  )
  return vec, runner


def _fix_order(monkeypatch) -> None:
  """Make PCGrad's random projection order deterministic."""
  monkeypatch.setattr(
    torch, "randperm", lambda n, device=None: torch.arange(n, device=device)
  )


def test_pcgrad_penalty_is_projected_against_task(tmp_path, monkeypatch) -> None:
  _fix_order(monkeypatch)
  vec, runner = _make_alg(tmp_path)
  alg = runner.alg
  try:
    # Objective order is (success, energy, smooth); `success` is the only task.
    task = [torch.tensor([1.0, 0.0])]
    penalty = [torch.tensor([-1.0, 0.0])]
    zero = [torch.zeros(2)]
    combined = alg._apply_pcgrad([task, penalty, zero])
    assert len(combined) == 1
    # The task head is untouched; the anti-parallel penalty is projected to
    # zero, so the sum is the task gradient.
    torch.testing.assert_close(combined[0], torch.tensor([1.0, 0.0]))
  finally:
    vec.close()


def test_pcgrad_ignores_non_conflicting_grads(tmp_path, monkeypatch) -> None:
  _fix_order(monkeypatch)
  vec, runner = _make_alg(tmp_path)
  alg = runner.alg
  try:
    task = [torch.tensor([1.0, 0.0])]
    penalty = [torch.tensor([0.0, 1.0])]
    zero = [torch.zeros(2)]
    combined = alg._apply_pcgrad([task, penalty, zero])
    torch.testing.assert_close(combined[0], torch.tensor([1.0, 1.0]))
  finally:
    vec.close()


def test_pcgrad_full_treats_every_head_as_task(tmp_path, monkeypatch) -> None:
  _fix_order(monkeypatch)
  vec, runner = _make_alg(tmp_path, pcgrad_full=True)
  alg = runner.alg
  try:
    task = [torch.tensor([1.0, 0.0])]
    penalty = [torch.tensor([-1.0, 1.0])]
    zero = [torch.zeros(2)]
    combined = alg._apply_pcgrad([task, penalty, zero])
    # With task priority the task head would stay [1, 0] and the penalty would
    # become [0, 1]; with pcgrad_full the task head is projected too.
    torch.testing.assert_close(combined[0], torch.tensor([-0.5, 1.5]))
  finally:
    vec.close()


def test_runner_uses_morl_logger_and_pcgrad_iteration(tmp_path) -> None:
  vec, runner = _make_alg(tmp_path, use_pcgrad=True)
  alg = runner.alg
  try:
    assert isinstance(runner, MorlOnPolicyRunner)
    assert isinstance(runner.logger, MorlLogger)
    assert alg.use_pcgrad is True
    runner.learn(1)
    assert set(alg.explained_variance) == {"success", "energy", "smooth"}
  finally:
    vec.close()

  events = list(tmp_path.rglob("events.out.tfevents*"))
  assert events, f"no TensorBoard event file under {tmp_path}"
  payload = b"".join(p.read_bytes() for p in events)
  assert b"Metrics/explained_variance_success" in payload
  assert b"Metrics/explained_variance_energy" in payload
  assert b"Metrics/explained_variance_smooth" in payload
  assert b"Loss/explained_variance_success" not in payload
