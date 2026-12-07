"""Preference command for preference-conditioned MORL (docs/RECORD.md §27.5).

The command samples a preference vector ``λ`` on the 3-simplex once per
episode and holds it for the whole episode. It is exposed to the policy via
mjlab's built-in ``generated_commands`` observation term, appended as the last
three observation dimensions in both the actor and critic groups.

Sampling follows the contract in docs/RECORD.md §27 (and `docs/momdp_spec.md`):

- Dirichlet ``α≈0.5`` so the simplex interior is covered;
- ~10% vertex/edge samples, because a Dirichlet with ``α>1`` (and even
  ``α=0.5``) rarely reaches the exact extremes, which are the important
  single-objective policies;
- no noise;
- resampling interval longer than the episode, so ``λ`` is per-episode;
- a ``fixed_lambda`` setter for evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

NUM_OBJECTIVES = 3

# Vertices and edge midpoints of the 3-simplex.
_VERTEX_AND_EDGE = (
  (1.0, 0.0, 0.0),
  (0.0, 1.0, 0.0),
  (0.0, 0.0, 1.0),
  (0.5, 0.5, 0.0),
  (0.5, 0.0, 0.5),
  (0.0, 0.5, 0.5),
)


class PreferenceCommand(CommandTerm):
  """Per-episode preference vector in the 3-simplex."""

  cfg: PreferenceCommandCfg

  def __init__(self, cfg: PreferenceCommandCfg, env) -> None:
    super().__init__(cfg, env)
    self.preference = torch.full(
      (self.num_envs, NUM_OBJECTIVES),
      1.0 / NUM_OBJECTIVES,
      device=self.device,
    )
    self._fixed_lambda: torch.Tensor | None = None
    if cfg.fixed_lambda is not None:
      self.set_fixed_lambda(cfg.fixed_lambda)

  @property
  def command(self) -> torch.Tensor:
    """Current preference, shape ``(num_envs, 3)``, rows sum to 1."""
    return self.preference

  @property
  def fixed_lambda(self) -> torch.Tensor | None:
    return None if self._fixed_lambda is None else self._fixed_lambda.clone()

  def set_fixed_lambda(
    self, lam: torch.Tensor | tuple[float, float, float] | list[float] | None
  ) -> None:
    """Pin every env to `lam` and disable resampling.

    Passing `None` restores per-episode Dirichlet sampling. The pinned value is
    applied immediately, so an evaluator can call this without resetting.
    """
    if lam is None:
      self._fixed_lambda = None
      return
    tensor = torch.as_tensor(lam, dtype=torch.float32, device=self.device).flatten()
    if tensor.numel() != NUM_OBJECTIVES:
      raise ValueError(f"fixed_lambda needs {NUM_OBJECTIVES} values, got {tensor.numel()}")
    if not torch.isfinite(tensor).all() or (tensor < 0).any() or tensor.sum() <= 0:
      raise ValueError(f"fixed_lambda must be finite, non-negative, non-zero: {tensor}")
    self._fixed_lambda = tensor / tensor.sum()
    self.preference[:] = self._fixed_lambda

  def _sample_vertex_or_edge(self, n: int) -> torch.Tensor:
    special = torch.tensor(_VERTEX_AND_EDGE, dtype=torch.float32, device=self.device)
    idx = torch.randint(0, special.shape[0], (n,), device=self.device)
    return special[idx]

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    if n == 0:
      return
    if self._fixed_lambda is not None:
      self.preference[env_ids] = self._fixed_lambda
      return

    lam = torch.distributions.Dirichlet(
      torch.full((n, NUM_OBJECTIVES), self.cfg.alpha, device=self.device)
    ).sample()

    # Replace a fraction of rows with exact vertices / edge midpoints.
    special_mask = torch.rand(n, device=self.device) < self.cfg.special_prob
    if special_mask.any():
      lam[special_mask] = self._sample_vertex_or_edge(int(special_mask.sum()))

    self.preference[env_ids] = lam

  def _update_metrics(self) -> None:
    # Preference is a command, not a tracked metric.
    pass

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    # The preference is held for the episode; nothing to advance.
    del env_ids


@dataclass(kw_only=True)
class PreferenceCommandCfg(CommandTermCfg):
  """Configuration for :class:`PreferenceCommand`."""

  alpha: float = 0.5
  """Dirichlet concentration. ``0.5`` favours the simplex corners."""

  special_prob: float = 0.10
  """Probability of an exact vertex or edge midpoint instead of Dirichlet."""

  fixed_lambda: tuple[float, float, float] | None = None
  """If set, pin the preference (evaluation / fixed-preference training)."""

  def __post_init__(self) -> None:
    if self.alpha <= 0:
      raise ValueError(f"alpha must be positive, got {self.alpha}")
    if not 0.0 <= self.special_prob <= 1.0:
      raise ValueError(f"special_prob must be in [0, 1], got {self.special_prob}")

  def build(self, env) -> PreferenceCommand:
    return PreferenceCommand(self, env)
