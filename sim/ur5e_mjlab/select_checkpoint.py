"""Apply the pre-registered checkpoint-selection rule.

The rule was fixed before the interior-lambda runs (docs/RECORD.md §27.15):

1. Evaluate every saved checkpoint (50, 100, 150, 199 iterations) on the
   validation seeds 42-45.
2. Select the first checkpoint whose success rate is at least the threshold
   (default 0.90).
3. Stop scanning at the first later checkpoint that drops below the threshold.
   Checkpoints after a drop are not eligible, even if they recover.

This script only reads per-episode JSON files written by
``evaluate_bc_sweep.py``; it never re-evaluates. The unit of analysis for the
final paper claim is the training seed, so run it once per seed and report the
selected iteration (or "none") for each.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_CHECKPOINT_RE = re.compile(r"_m(?P<iter>\d+)_")


def checkpoint_iter(path: Path) -> int:
  """Extract the iteration from ``..._m150_64.json``."""
  m = _CHECKPOINT_RE.search(path.stem)
  if m is None:
    raise ValueError(f"cannot parse checkpoint iteration from {path.name}")
  return int(m.group("iter"))


def select(records: list[tuple[int, float, int]], threshold: float = 0.90):
  """Return (selected_iter, rows) for the pre-registered rule.

  ``records`` is a list of ``(iteration, success_mean, n_episodes)``. The
  returned ``rows`` annotates each record with ``eligible`` and ``reason``.
  """
  if not records:
    raise ValueError("no records")
  ordered = sorted(records, key=lambda r: r[0])
  selected: int | None = None
  rows: list[dict] = []
  for it, success, n in ordered:
    passed = success >= threshold
    if selected is None:
      reason = "selected" if passed else "below_threshold"
      if passed:
        selected = it
      eligible = passed
    elif passed:
      # A recovery after a drop is not eligible: the scan already stopped.
      reason = "after_stop"
      eligible = False
    else:
      reason = "stop"
      eligible = False
    rows.append(
      {
        "iteration": it,
        "success": success,
        "n": n,
        "eligible": eligible,
        "reason": reason,
      }
    )
  return selected, rows


def load_success(path: Path) -> tuple[int, float, int]:
  rows = json.loads(path.read_text())
  if not rows:
    raise ValueError(f"{path} has no episode rows")
  success = sum(bool(r["success"]) for r in rows) / len(rows)
  return checkpoint_iter(path), success, len(rows)


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("json", nargs="+", type=Path)
  ap.add_argument("--threshold", type=float, default=0.90)
  ap.add_argument(
    "--expected-episodes",
    type=int,
    default=64,
    help="Warn when a checkpoint has a different number of episodes.",
  )
  args = ap.parse_args(argv)

  records = [load_success(p) for p in args.json]
  for it, _, n in records:
    if n != args.expected_episodes:
      print(
        f"WARNING: iteration {it} has {n} episodes, expected "
        f"{args.expected_episodes}",
        file=sys.stderr,
      )

  selected, rows = select(records, args.threshold)
  print(f"{'iter':>6} {'n':>5} {'success':>8}  status")
  for r in rows:
    print(
      f"{r['iteration']:>6} {r['n']:>5} {r['success']:>8.3f}  {r['reason']}"
    )
  if selected is None:
    print(f"SELECTED: none (no checkpoint reached {args.threshold:.2f})")
  else:
    print(f"SELECTED: iteration {selected}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
