"""Vec-env wrapper that carries the vector reward without changing the scalar path.

The rsl_rl runner logs and bootstraps `rewards`, so we keep that scalar
(`reward_buf`) exactly as before. The multi-head critic reads the per-objective
vector from `extras["reward_vec"]`.

This follows the round-2 review decision: do not alter the runner's reward
shape, and do not duplicate the storage/generator paths.
"""

from __future__ import annotations

import torch

from mjlab.rl import RslRlVecEnvWrapper

from mdp import get_reward_vector


class MoVecEnvWrapper(RslRlVecEnvWrapper):
  """`RslRlVecEnvWrapper` + `extras["reward_vec"]` of shape `[E, 3]`."""

  REWARD_COMPONENT_NAMES: tuple[str, ...] = ("success", "energy", "smooth")
  TASK_REWARD_COMPONENTS: tuple[str, ...] = ("success",)

  def __init__(self, env, clip_actions: float | None = None):
    super().__init__(env, clip_actions)
    terms = tuple(self.env.reward_manager.active_terms)
    if terms != self.REWARD_COMPONENT_NAMES:
      raise ValueError(
        f"reward terms must be {self.REWARD_COMPONENT_NAMES}, got {terms}. "
        "Use make_ur5e_reaching_env_cfg() with all three MO terms active."
      )

  @property
  def reward_components(self) -> int:
    return len(self.REWARD_COMPONENT_NAMES)

  @property
  def reward_component_names(self) -> list[str]:
    return list(self.REWARD_COMPONENT_NAMES)

  @property
  def reward_component_task_rew(self) -> list[str]:
    return list(self.TASK_REWARD_COMPONENTS)

  def step(self, actions: torch.Tensor):
    obs, rewards, dones, extras = super().step(actions)
    vec = get_reward_vector(self.env).detach()
    expected = (self.num_envs, self.reward_components)
    if tuple(vec.shape) != expected:
      raise RuntimeError(f"reward_vec shape {tuple(vec.shape)} != expected {expected}")
    if not torch.isfinite(vec).all():
      raise RuntimeError("reward_vec contains non-finite values")

    # Copy so callers cannot mutate the env's internal extras dict by accident.
    extras = dict(extras)
    extras["reward_vec"] = vec
    return obs, rewards, dones, extras
