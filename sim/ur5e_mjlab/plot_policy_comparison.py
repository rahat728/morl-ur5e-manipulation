"""Figures for the policy-comparison claims, from the evaluator's JSON rows.

Two panels, both from `evaluate_bc_sweep.py` output:

1. `final_error_strip.png` — every paired episode's final error per policy, with
   the 5 cm success gate. This is the distribution behind the reported success
   rates, not a single illustrative rollout.
2. `checkpoint_trajectories.png` — success versus training iteration for each
   run, with the pre-registered 0.90 selection line, so a collapse is visible
   rather than asserted.

Run from `sim/ur5e_mjlab/`:

    uv run --with mjlab python plot_policy_comparison.py \
        --set oracle=.../v3_oracle_..._holdout128.json \
        --set interior=..._m50_holdout128.json \
        --set control=..._m150_holdout128.json \
        --curve "v1 seed42=2026-12-04/e2_interior_060_025_015_seed42_m50_64.json,....json" \
        --out-dir ../../docs/visuals/v3_gate
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GATE_M = 0.05
_ITER = re.compile(r"_m(\d+)_")


def _load(spec: str) -> tuple[str, list[dict]]:
  label, path = spec.split("=", 1)
  return label, json.loads(Path(path).read_text())


def _success_rate(rows: list[dict]) -> float:
  return float(np.mean([bool(r["success"]) for r in rows]))


def strip_plot(sets: list[tuple[str, list[dict]]], out: Path) -> None:
  fig, ax = plt.subplots(figsize=(7.5, 4), dpi=140)
  rng = np.random.default_rng(0)
  for i, (label, rows) in enumerate(sets):
    err = np.array([r["final_error"] for r in rows]) * 100
    x = i + rng.uniform(-0.12, 0.12, size=len(err))
    inside = err < GATE_M * 100
    ax.scatter(x[inside], err[inside], s=12, color="#1a7f37", alpha=0.55)
    ax.scatter(x[~inside], err[~inside], s=12, color="#c62828", alpha=0.55)
    ax.hlines(err.mean(), i - 0.22, i + 0.22, color="black", lw=2)
    ax.text(i, err.max() + 0.6,
            f"success {100 * _success_rate(rows):.0f}%", ha="center", fontsize=8)
  ax.axhline(GATE_M * 100, color="crimson", ls="--", lw=1.2)
  ax.text(len(sets) - 0.45, GATE_M * 100 + 0.25, "5 cm gate", color="crimson",
          fontsize=8, ha="right")
  ax.set_xticks(range(len(sets)))
  ax.set_xticklabels([label for label, _ in sets], fontsize=9)
  ax.set_ylabel("final position error [cm]")
  ax.set_title("Every paired episode (green = inside gate, red = outside)")
  ax.grid(axis="y", alpha=0.25)
  fig.tight_layout()
  fig.savefig(out)
  plt.close(fig)


def curve_plot(curves: list[tuple[str, list[dict]]], out: Path) -> None:
  fig, ax = plt.subplots(figsize=(7.5, 4), dpi=140)
  for label, rows in curves:
    iters = sorted(rows, key=lambda r: r["iteration"])
    x = [r["iteration"] for r in iters]
    y = [100 * r["success"] for r in iters]
    ax.plot(x, y, marker="o", ms=4, lw=1.5, label=label)
  ax.axhline(90, color="crimson", ls="--", lw=1.2)
  ax.text(2, 91.5, "selection rule: success >= 90%", color="crimson", fontsize=8)
  ax.set_xlabel("training iteration")
  ax.set_ylabel("validation success [%]")
  ax.set_ylim(-2, 105)
  ax.set_title("Checkpoint trajectories on validation seeds 42-45 (64 episodes)")
  ax.grid(alpha=0.25)
  ax.legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(out)
  plt.close(fig)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--set", action="append", default=[], metavar="LABEL=PATH")
  ap.add_argument(
    "--curve",
    action="append",
    default=[],
    metavar="LABEL=PATH1,PATH2,...",
    help="Comma-separated per-checkpoint JSONs; iteration is parsed from `_m<N>_`.",
  )
  ap.add_argument(
    "--out-dir",
    type=Path,
    default=Path(__file__).resolve().parent.parent / "docs" / "visuals" / "policy_comparison",
    help="Defaults to a durable folder inside the repo, not /tmp.",
  )
  args = ap.parse_args()
  args.out_dir.mkdir(parents=True, exist_ok=True)

  if args.set:
    sets = [_load(spec) for spec in args.set]
    strip_plot(sets, args.out_dir / "final_error_strip.png")
    print(f"Wrote {args.out_dir / 'final_error_strip.png'}")

  curves = []
  for spec in args.curve:
    label, paths = spec.split("=", 1)
    points = []
    for path in paths.split(","):
      p = Path(path)
      match = _ITER.search(p.name)
      if not match:
        raise SystemExit(f"cannot parse iteration from {p.name}")
      rows = json.loads(p.read_text())
      points.append(
        {"iteration": int(match.group(1)), "success": _success_rate(rows)}
      )
    curves.append((label, points))
  if curves:
    curve_plot(curves, args.out_dir / "checkpoint_trajectories.png")
    print(f"Wrote {args.out_dir / 'checkpoint_trajectories.png'}")


if __name__ == "__main__":
  main()
