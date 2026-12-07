"""MORL runner: keep rsl_rl's loop, split MORL metrics out of the loss namespace.

The algorithm already computes per-head explained variance from the rollout
returns before the update (docs/RECORD.md §27.9). The stock logger writes every
`loss_dict` entry under `Loss/`, so this thin logger moves the
`explained_variance_*` entries to `Metrics/explained_variance_*` in
TensorBoard, where they belong.
"""

from __future__ import annotations

import torch

from mjlab.rl import MjlabOnPolicyRunner
from rsl_rl.utils.logger import Logger


class MorlLogger(Logger):
  """Logger that routes `explained_variance_*` to their own TensorBoard group."""

  def log(  # type: ignore[override]
    self,
    it: int,
    start_it: int,
    total_it: int,
    collect_time: float,
    learn_time: float,
    loss_dict: dict,
    learning_rate: float,
    action_std: torch.Tensor,
    rnd_weight: float | None,
    print_minimal: bool = False,
    width: int = 80,
    pad: int = 40,
  ) -> None:
    metrics = {
      key: loss_dict.pop(key)
      for key in list(loss_dict)
      if key.startswith("explained_variance_")
    }
    super().log(
      it=it,
      start_it=start_it,
      total_it=total_it,
      collect_time=collect_time,
      learn_time=learn_time,
      loss_dict=loss_dict,
      learning_rate=learning_rate,
      action_std=action_std,
      rnd_weight=rnd_weight,
      print_minimal=print_minimal,
      width=width,
      pad=pad,
    )
    if self.writer is not None:
      for key, value in metrics.items():
        self.writer.add_scalar(f"Metrics/{key}", value, it)  # type: ignore[arg-type]
    if not print_minimal:
      for key, value in metrics.items():
        print(f"{f'Mean {key}:':>{pad}} {value:.4f}")


class MorlOnPolicyRunner(MjlabOnPolicyRunner):
  """`MjlabOnPolicyRunner` with the MORL logger attached."""

  def __init__(
    self,
    env,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    super().__init__(env, train_cfg, log_dir, device)
    # Replace the logger created by the parent so MORL metrics land under
    # `Metrics/`. The writer is only created on `init_logging_writer()` inside
    # `learn()`, so nothing is lost by swapping here.
    self.logger = MorlLogger(
      log_dir=log_dir,
      cfg=self.cfg,
      env_cfg=self.env.cfg,
      num_envs=self.env.num_envs,
      is_distributed=self.is_distributed,
      gpu_world_size=self.gpu_world_size,
      gpu_global_rank=self.gpu_global_rank,
      device=self.device,
    )
