"""Convert a 24-D BC actor checkpoint to the 27-D λ-conditioned actor.

The BC policy was trained without a preference vector, so its first layer is
`[128, 24]`. Preference-conditioned MORL appends λ as the **last three**
observation dimensions (docs/RECORD.md §27.2/§27.5). This script widens the first
layer to `[128, 27]` and fills the three new columns with zeros, so the
converted actor is behaviourally identical at step 0.

The critic and optimizer are deliberately **not** copied: the critic must be
built fresh with 27 inputs and 3 outputs, and the old optimizer state has the
wrong parameter shapes.

Run from `sim/ur5e_mjlab/`:

    uv run --with mjlab python convert_bc_checkpoint.py \
        --input /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0.pt \
        --output /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0_lambda.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _find_first_linear_weight(actor: dict[str, torch.Tensor], in_dim: int) -> str:
  """Return the key of the first `[hidden, in_dim]` weight in the actor."""
  preferred = "mlp.0.weight"
  if preferred in actor and actor[preferred].ndim == 2:
    return preferred
  for key, value in actor.items():
    if (
      isinstance(value, torch.Tensor)
      and value.ndim == 2
      and value.shape[1] == in_dim
      and key.endswith("weight")
    ):
      return key
  raise KeyError(f"could not find a linear weight with input dim {in_dim}")


def convert_checkpoint(
  input_path: Path,
  output_path: Path,
  *,
  old_dim: int = 24,
  new_dim: int = 27,
  overwrite: bool = False,
) -> dict:
  """Widen the actor input layer and write a runner-format checkpoint."""
  if new_dim <= old_dim:
    raise ValueError(f"new_dim ({new_dim}) must exceed old_dim ({old_dim})")
  if output_path.exists() and not overwrite:
    raise FileExistsError(f"{output_path} exists; pass --overwrite to replace it")

  checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)
  if "actor_state_dict" not in checkpoint:
    raise KeyError(f"{input_path} has no 'actor_state_dict'")

  actor = dict(checkpoint["actor_state_dict"])
  weight_key = _find_first_linear_weight(actor, old_dim)
  old_weight = actor[weight_key]
  if tuple(old_weight.shape[1:]) != (old_dim,):
    raise ValueError(
      f"{weight_key} has shape {tuple(old_weight.shape)}; expected input dim {old_dim}"
    )

  new_weight = torch.zeros(
    old_weight.shape[0], new_dim, dtype=old_weight.dtype, device=old_weight.device
  )
  new_weight[:, :old_dim] = old_weight
  actor[weight_key] = new_weight

  infos = dict(checkpoint.get("infos", {}))
  infos["bc_conversion"] = {
    "source": str(input_path),
    "weight_key": weight_key,
    "old_shape": list(old_weight.shape),
    "new_shape": list(new_weight.shape),
    "new_columns_zero": True,
  }

  converted = {
    "actor_state_dict": actor,
    "iter": 0,
    "infos": infos,
  }
  output_path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(converted, output_path)

  # Verify that the only difference is the appended zero block.
  reloaded = torch.load(output_path, map_location="cpu", weights_only=False)
  reloaded_weight = reloaded["actor_state_dict"][weight_key]
  if not torch.equal(reloaded_weight[:, :old_dim], old_weight):
    raise RuntimeError("converted checkpoint changed the original actor columns")
  if not torch.count_nonzero(reloaded_weight[:, old_dim:]).item() == 0:
    raise RuntimeError("converted checkpoint has non-zero λ columns")

  return {
    "output": str(output_path),
    "weight_key": weight_key,
    "old_shape": tuple(old_weight.shape),
    "new_shape": tuple(new_weight.shape),
    "num_zero_columns": new_dim - old_dim,
  }


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--input", type=Path, required=True, help="24-D BC checkpoint")
  ap.add_argument("--output", type=Path, required=True, help="converted 27-D checkpoint")
  ap.add_argument("--old-dim", type=int, default=24)
  ap.add_argument("--new-dim", type=int, default=27)
  ap.add_argument("--overwrite", action="store_true")
  args = ap.parse_args()

  info = convert_checkpoint(
    args.input,
    args.output,
    old_dim=args.old_dim,
    new_dim=args.new_dim,
    overwrite=args.overwrite,
  )
  print(f"Wrote {info['output']}")
  print(f"  {info['weight_key']}: {info['old_shape']} -> {info['new_shape']}")
  print(f"  appended {info['num_zero_columns']} zero columns")
  print("  critic/optimizer dropped (build them fresh with 27 inputs / 3 heads)")


if __name__ == "__main__":
  main()
