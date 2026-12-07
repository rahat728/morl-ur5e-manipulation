"""Matched-iteration λ contrast on existing checkpoints. No training.

Diagnostic, not a new experiment: it evaluates an interior-λ checkpoint and a
success-only λ=(1,0,0) checkpoint that were trained with the same recipe, and
compares them at the *same iteration* on the same held-out episodes. The v1
contrast in docs/RECORD.md §27.18 was confounded by comparing control @199
with interior @50; this script removes that confound.

Pre-registered criterion (docs/RECORD.md §27.23, written before the run):

    PASS requires all three, on the paired held-out episodes:
      1. the interior arm uses at least 0.74 less effort than the control
         (the energy noise band measured in §27.19),
      2. |Δsuccess| <= 0.02,
      3. both arms reach success >= 0.90.

    Consequence of failure: the λ-specific effort effect stays below the
    perturbation noise band at this scale, F6 remains "not established", and
    the next question is preference conditioning / sample scale, not the task.

The confidence intervals here resample evaluation episodes. That measures
episode-to-episode variability only; one pair is one training seed, so this
cannot replace independent seeds and is reported as a diagnostic.

Run from sim/ur5e_mjlab/:

    UV_HTTP_TIMEOUT=300 PYTHONPATH=. uv run --with mjlab python \
        matched_lambda_contrast.py \
        --label gate_seed42_it50 \
        --interior /home/rahat/log/rsl_rl/ur5e_morl_e2/20261207_011433/gate_060_025_015_seed42_rad0.5_p0.5_w100/model_50.pt \
        --control  /home/rahat/log/rsl_rl/ur5e_morl_e2/20261207_013417/gate_100_seed42_rad0.5_p0.5_w100/model_50.pt \
        --residual-max-delta 0.5 \
        --json-out /home/rahat/log/rsl_rl/ur5e_eval/matched_lambda_gate_seed42_it50.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_bc_sweep import _evaluate

EFFORT_BAND = 0.74
SMOOTH_BAND = 13.12
SUCCESS_TOL = 0.02
SUCCESS_FLOOR = 0.90


def _index(rows: list[dict]) -> dict[tuple[int, int], dict]:
  return {(int(r["seed"]), int(r["env"])): r for r in rows}


def _paired(
  interior: dict[tuple[int, int], dict],
  control: dict[tuple[int, int], dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
  keys = sorted(set(interior) & set(control))
  if not keys:
    raise RuntimeError("no paired (seed, env) episodes between the two arms")
  i_success = np.array([float(interior[k]["success"]) for k in keys])
  c_success = np.array([float(control[k]["success"]) for k in keys])
  i_energy = np.array([float(interior[k]["returns"]["energy"]) for k in keys])
  c_energy = np.array([float(control[k]["returns"]["energy"]) for k in keys])
  i_smooth = np.array([float(interior[k]["returns"]["smooth"]) for k in keys])
  c_smooth = np.array([float(control[k]["returns"]["smooth"]) for k in keys])
  return i_success, c_success, i_energy, c_energy, i_smooth, c_smooth


def _ci(deltas: np.ndarray, resamples: int, seed: int) -> tuple[float, float]:
  rng = np.random.default_rng(seed)
  idx = rng.integers(0, deltas.size, size=(resamples, deltas.size))
  means = deltas[idx].mean(axis=1)
  lo, hi = np.percentile(means, [2.5, 97.5])
  return float(lo), float(hi)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--label", required=True, help="Name for this pair, used in the JSON.")
  ap.add_argument("--interior", type=Path, required=True)
  ap.add_argument("--control", type=Path, required=True)
  ap.add_argument("--cap", type=float, default=0.3)
  ap.add_argument("--episode-length", type=float, default=10.0)
  ap.add_argument("--num-envs", type=int, default=16)
  ap.add_argument("--seeds", nargs="+", type=int, default=[50, 51, 52, 53, 54, 55, 56, 57])
  ap.add_argument("--device", default="cpu")
  ap.add_argument(
    "--residual-max-delta",
    type=float,
    default=0.5,
    help="Rebuild the bounded residual actor used by both v1 and v3 runs.",
  )
  ap.add_argument("--bootstrap", type=int, default=2000)
  ap.add_argument("--bootstrap-seed", type=int, default=0)
  ap.add_argument("--json-out", type=Path, required=True)
  args = ap.parse_args()

  common = dict(
    cap=args.cap,
    episode_length_s=args.episode_length,
    num_envs=args.num_envs,
    seeds=args.seeds,
    device=args.device,
    residual_max_delta=args.residual_max_delta,
  )
  print(f"[{args.label}] interior: {args.interior}", flush=True)
  interior_rows = _evaluate(args.interior, **common)
  print(f"[{args.label}] control:  {args.control}", flush=True)
  control_rows = _evaluate(args.control, **common)

  (i_success, c_success, i_energy, c_energy,
   i_smooth, c_smooth) = _paired(_index(interior_rows), _index(control_rows))

  # interior - control. Positive effort delta = interior uses LESS effort.
  d_success = i_success - c_success
  d_energy = i_energy - c_energy
  d_smooth = i_smooth - c_smooth

  results = {
    "label": args.label,
    "interior_checkpoint": str(args.interior),
    "control_checkpoint": str(args.control),
    "cap_rad_s": args.cap,
    "episode_length_s": args.episode_length,
    "num_envs": args.num_envs,
    "seeds": args.seeds,
    "n_pairs": int(d_energy.size),
    "success_interior": float(i_success.mean()),
    "success_control": float(c_success.mean()),
    "effort_interior": float(i_energy.mean()),
    "effort_control": float(c_energy.mean()),
    "smooth_interior": float(i_smooth.mean()),
    "smooth_control": float(c_smooth.mean()),
    "delta_success": {
      "mean": float(d_success.mean()),
      "ci": _ci(d_success, args.bootstrap, args.bootstrap_seed),
    },
    "delta_effort": {
      "mean": float(d_energy.mean()),
      "ci": _ci(d_energy, args.bootstrap, args.bootstrap_seed),
    },
    "delta_smooth": {
      "mean": float(d_smooth.mean()),
      "ci": _ci(d_smooth, args.bootstrap, args.bootstrap_seed),
    },
  }

  crit = {
    "effort_gain_gt_band": results["delta_effort"]["mean"] > EFFORT_BAND,
    "success_within_tol": abs(results["delta_success"]["mean"]) <= SUCCESS_TOL,
    "both_success_ge_floor": (
      results["success_interior"] >= SUCCESS_FLOOR
      and results["success_control"] >= SUCCESS_FLOOR
    ),
  }
  results["criterion"] = {
    "effort_band": EFFORT_BAND,
    "smooth_band": SMOOTH_BAND,
    "success_tolerance": SUCCESS_TOL,
    "success_floor": SUCCESS_FLOOR,
    **crit,
    "pass": all(crit.values()),
  }

  args.json_out.parent.mkdir(parents=True, exist_ok=True)
  args.json_out.write_text(json.dumps({"summary": results, "rows": {
    "interior": interior_rows, "control": control_rows,
  }}, indent=2))
  print(json.dumps(results, indent=2))


if __name__ == "__main__":
  main()
