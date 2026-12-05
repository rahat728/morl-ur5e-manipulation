"""Compare paired BC baseline rolls under the current MORL objectives.

`evaluate_bc_sweep.py` writes one JSON row per (seed, env, cap, episode length).
This script groups those rows, bootstraps 95% CIs per condition, and computes
paired deltas between two checkpoint families at matched cap/length/seed/env.

Run from `sim/ur5e_mjlab/`:

    UV_HTTP_TIMEOUT=300 PYTHONPATH=. uv run --with mjlab python \
        analyze_bc_baselines.py \
        --set sweep=/tmp/opencode/bc_speed_sweep_e1.json \
        --set oracle_045=/tmp/opencode/bc_oracle_045.json \
        --set oracle_03=/tmp/opencode/bc_oracle_03.json \
        --pair sweep:oracle_045 --pair sweep:oracle_03
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

METRICS = ("success", "energy", "smooth")


def _load_sets(specs: list[str]) -> dict[str, list[dict]]:
  sets: dict[str, list[dict]] = {}
  for spec in specs:
    label, path = spec.split("=", 1)
    if label in sets:
      raise ValueError(f"duplicate set label: {label}")
    sets[label] = json.loads(Path(path).read_text())
  return sets


def _group(rows: list[dict]) -> dict[tuple[float, float], list[dict]]:
  groups: dict[tuple[float, float], list[dict]] = defaultdict(list)
  for row in rows:
    groups[(float(row["episode_length_s"]), float(row["cap_rad_s"]))].append(row)
  return groups


def _ci(values: np.ndarray, rng: np.random.Generator, n: int = 2000):
  idx = rng.integers(0, len(values), size=(n, len(values)))
  return tuple(np.percentile(values[idx].mean(axis=1), [2.5, 97.5]))


def _metric(row: dict, name: str) -> float:
  if name == "success":
    return float(bool(row["success"]))
  return float(row["returns"][name])


def _print_delta(
  label: str,
  length: float,
  map_a: dict,
  map_b: dict,
  rng: np.random.Generator,
  bootstrap: int,
) -> None:
  keys = sorted(set(map_a) & set(map_b))
  if not keys:
    return
  cells = []
  for name in METRICS:
    delta = np.array([_metric(map_b[k], name) - _metric(map_a[k], name) for k in keys])
    lo, hi = _ci(delta, rng, bootstrap)
    cells.append(f"{delta.mean():+7.3f} [{lo:+7.3f},{hi:+7.3f}]")
  print(f"{label} T={length:.0f}s n={len(keys):3d}  " + "  ".join(cells))


def _seed_delta_rows(maps_a: list[dict], maps_b: list[dict]) -> list[dict[str, float]]:
  """Per-training-seed mean paired delta for each metric.

  Each `maps_*` entry is one training seed's `(seed, env) -> row` map, so the
  returned rows are the unit of analysis for the paper claim.
  """
  rows: list[dict[str, float]] = []
  for map_a, map_b in zip(maps_a, maps_b):
    keys = sorted(set(map_a) & set(map_b))
    if not keys:
      return []
    rows.append(
      {
        name: float(
          np.mean([_metric(map_b[k], name) - _metric(map_a[k], name) for k in keys])
        )
        for name in METRICS
      }
    )
  return rows


def _print_seed_delta(
  label: str,
  seed_labels: list[str],
  length: float,
  maps_a: list[dict],
  maps_b: list[dict],
  rng: np.random.Generator,
  bootstrap: int,
) -> None:
  per_seed = _seed_delta_rows(maps_a, maps_b)
  if not per_seed:
    return
  cells = []
  for name in METRICS:
    values = np.array([row[name] for row in per_seed])
    lo, hi = _ci(values, rng, bootstrap)
    cells.append(f"{values.mean():+7.3f} [{lo:+7.3f},{hi:+7.3f}]")
  print(f"{label} T={length:.0f}s seeds={len(per_seed)}  " + "  ".join(cells))
  for seed_label, row in zip(seed_labels, per_seed):
    detail = "  ".join(f"{row[name]:+7.3f}" for name in METRICS)
    print(f"    {seed_label:>12s}  {detail}")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--set", action="append", required=True, metavar="LABEL=PATH")
  ap.add_argument("--pair", action="append", default=[], metavar="LABEL_A:LABEL_B")
  ap.add_argument(
    "--pair-within",
    action="append",
    default=[],
    metavar="LABEL:CAP_A:CAP_B",
    help="Paired cap contrast inside one set at each shared episode length.",
  )
  ap.add_argument(
    "--pair-seeds",
    nargs=2,
    action="append",
    default=[],
    metavar=("LABELS_A", "LABELS_B"),
    help=(
      "Comma-separated per-training-seed labels on each side, paired by "
      "position; reports the mean delta and a CI across seeds."
    ),
  )
  ap.add_argument("--bootstrap", type=int, default=2000)
  ap.add_argument("--seed", type=int, default=1234)
  args = ap.parse_args()

  rng = np.random.default_rng(args.seed)
  sets = _load_sets(args.set)
  grouped = {label: _group(rows) for label, rows in sets.items()}

  print("Per-condition means (95% percentile bootstrap CI over paired episodes):")
  print("set             T     cap    n   success [CI]          R_energy [CI]              R_smooth [CI]")
  for label, groups in grouped.items():
    for (length, cap), rows in sorted(groups.items()):
      cells = []
      for name in METRICS:
        vals = np.array([_metric(r, name) for r in rows])
        lo, hi = _ci(vals, rng, args.bootstrap)
        cells.append(f"{vals.mean():7.3f} [{lo:7.3f},{hi:7.3f}]")
      print(
        f"{label:14s} {length:4.1f}s {cap:4.2f}  {len(rows):3d}  "
        f"{'  '.join(cells)}"
      )

  print("\nCross-policy correlation of condition means (one point per set/cap):")
  by_length: dict[float, list[tuple[str, float, np.ndarray]]] = defaultdict(list)
  for label, groups in grouped.items():
    for (length, cap), rows in groups.items():
      means = np.array([np.mean([_metric(r, n) for r in rows]) for n in METRICS])
      by_length[length].append((label, cap, means))
  for length, points in sorted(by_length.items()):
    if len(points) < 3 or len({label for label, _, _ in points}) < 2:
      continue  # need >=3 conditions from >=2 checkpoint families
    arr = np.stack([point[2] for point in points])
    detail = ", ".join(f"{label}@{cap:.2f}" for label, cap, _ in points)
    for (i, j) in combinations(range(len(METRICS)), 2):
      if np.std(arr[:, i]) == 0 or np.std(arr[:, j]) == 0:
        continue  # correlation undefined for a constant condition mean
      corr = np.corrcoef(arr[:, i], arr[:, j])[0, 1]
      print(f"T={length:.0f}s {METRICS[i]:8s}-{METRICS[j]:8s} rho={corr:+.3f}  [{detail}]")

  print("\nPaired deltas (B - A) at matched cap/length/seed/env:")
  for spec in args.pair:
    label_a, label_b = spec.split(":", 1)
    if label_a not in grouped or label_b not in grouped:
      raise ValueError(f"unknown pair label: {spec}")
    for length, cap in sorted(
      set(grouped[label_a]) & set(grouped[label_b])
    ):
      map_a = {(r["seed"], r["env"]): r for r in grouped[label_a][(length, cap)]}
      map_b = {(r["seed"], r["env"]): r for r in grouped[label_b][(length, cap)]}
      _print_delta(
        f"{label_a}->{label_b} cap={cap:.2f}",
        length,
        map_a,
        map_b,
        rng,
        args.bootstrap,
      )

  if args.pair_seeds:
    print(
      "\nSeed-level paired deltas (B - A; training seed is the unit of analysis):"
    )
    for labels_a, labels_b in args.pair_seeds:
      seeds_a = labels_a.split(",")
      seeds_b = labels_b.split(",")
      if len(seeds_a) != len(seeds_b):
        raise ValueError(
          f"--pair-seeds needs equal-length sides, got {labels_a} and {labels_b}"
        )
      for label in seeds_a + seeds_b:
        if label not in grouped:
          raise ValueError(f"unknown pair-seeds label: {label}")
      common = set.intersection(
        *[set(grouped[label]) for label in seeds_a + seeds_b]
      )
      for length, cap in sorted(common):
        maps_a = [
          {(r["seed"], r["env"]): r for r in grouped[label][(length, cap)]}
          for label in seeds_a
        ]
        maps_b = [
          {(r["seed"], r["env"]): r for r in grouped[label][(length, cap)]}
          for label in seeds_b
        ]
        _print_seed_delta(
          f"{labels_a}->{labels_b} cap={cap:.2f}",
          seeds_a,
          length,
          maps_a,
          maps_b,
          rng,
          args.bootstrap,
        )

  if args.pair_within:
    print("\nWithin-set paired cap deltas (CAP_B - CAP_A), same policy/seeds:")
    for spec in args.pair_within:
      label, cap_a, cap_b = spec.split(":")
      cap_a, cap_b = float(cap_a), float(cap_b)
      if label not in grouped:
        raise ValueError(f"unknown pair-within label: {label}")
      lengths = {length for length, cap in grouped[label] if cap in (cap_a, cap_b)}
      for length in sorted(lengths):
        rows_a = grouped[label].get((length, cap_a))
        rows_b = grouped[label].get((length, cap_b))
        if rows_a is None or rows_b is None:
          continue
        map_a = {(r["seed"], r["env"]): r for r in rows_a}
        map_b = {(r["seed"], r["env"]): r for r in rows_b}
        _print_delta(
          f"{label} {cap_a:.2f}->{cap_b:.2f}",
          length,
          map_a,
          map_b,
          rng,
          args.bootstrap,
        )


if __name__ == "__main__":
  main()
