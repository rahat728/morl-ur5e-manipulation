"""Rollout storage with per-objective reward/value/return/advantage buffers."""

from __future__ import annotations

import torch

from rsl_rl.storage import RolloutStorage


class MultiHeadRolloutStorage(RolloutStorage):
  """`RolloutStorage` with the RL buffers extended from `[T,E,1]` to `[T,E,C]`.

  `dones`, `actions`, and `actions_log_prob` keep their stock shapes; only the
  scalar reward/value/return/advantage fields become vectors. The inherited
  feed-forward `mini_batch_generator` works unchanged because it flattens the
  leading two dimensions.
  """

  def __init__(
    self,
    training_type: str,
    num_envs: int,
    num_transitions_per_env: int,
    obs,
    actions_shape: tuple[int, ...] | list[int],
    num_components: int = 3,
    device: str = "cpu",
  ) -> None:
    super().__init__(
      training_type,
      num_envs,
      num_transitions_per_env,
      obs,
      actions_shape,
      device,
    )
    if training_type != "rl":
      raise NotImplementedError("MultiHeadRolloutStorage currently supports RL only")
    if num_components < 1:
      raise ValueError(f"num_components must be positive, got {num_components}")

    self.num_components = num_components
    shape = (num_transitions_per_env, num_envs, num_components)
    self.rewards = torch.zeros(*shape, device=device)
    self.values = torch.zeros(*shape, device=device)
    self.returns = torch.zeros(*shape, device=device)
    self.advantages = torch.zeros(*shape, device=device)

  def add_transition(self, transition) -> None:
    """Add one transition, copying the vector reward/value buffers as-is."""
    if self.step >= self.num_transitions_per_env:
      raise OverflowError("Rollout buffer overflow! You should call clear() before adding new transitions.")

    if transition.rewards is None or transition.values is None:
      raise ValueError("transition.rewards and transition.values must be set")
    if tuple(transition.rewards.shape) != (self.num_envs, self.num_components):
      raise ValueError(
        f"reward shape {tuple(transition.rewards.shape)} != "
        f"{(self.num_envs, self.num_components)}"
      )
    if tuple(transition.values.shape) != (self.num_envs, self.num_components):
      raise ValueError(
        f"value shape {tuple(transition.values.shape)} != "
        f"{(self.num_envs, self.num_components)}"
      )

    self.observations[self.step].copy_(transition.observations)
    self.actions[self.step].copy_(transition.actions)
    self.rewards[self.step].copy_(transition.rewards)
    self.dones[self.step].copy_(transition.dones.view(-1, 1))
    self.values[self.step].copy_(transition.values)
    self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))

    if self.distribution_params is None:
      self.distribution_params = tuple(
        torch.zeros(self.num_transitions_per_env, *p.shape, device=self.device)
        for p in transition.distribution_params
      )
    for i, p in enumerate(transition.distribution_params):
      self.distribution_params[i][self.step].copy_(p)

    self._save_hidden_states(transition.hidden_states)
    self.step += 1
