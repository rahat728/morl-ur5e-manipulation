"""Extract per-iteration critic diagnostics from `train_morl.py` stdout logs.

The trainer writes every `Learning iteration` block to a log file, but the
per-head explained variance is not stored in the checkpoint or the tensorboard
file in a form the static site can read. This script parses the plain-text logs
once and writes `site/data/train-diagnostics.json`, which `build_data.py` then
merges into `site-data.json`.

Run from anywhere:

    python3 site/scripts/extract_train_diagnostics.py

It is only needed when a new training run is added to the record; the generated
JSON is committed. Missing logs are skipped with a warning, so the script is
safe to rerun on another machine (it keeps the previously extracted runs).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "site" / "data" / "train-diagnostics.json"
LOG_ROOT = Path("/home/rahat/log/rsl_rl/ur5e_eval")

# id -> (label, log path relative to LOG_ROOT)
RUNS = {
  "v3-interior-gated-s42": (
    "v3 interior λ + gate, seed 42",
    "2026-12-07/v3_060_025_015_rad0.5_p0.5_w100_seed42.log",
  ),
  "v3-control-gated-s42": (
    "v3 λ = (1,0,0) + gate, seed 42",
    "2026-12-07/v3_100_rad0.5_p0.5_w100_seed42.log",
  ),
  "v1-interior-ungated-s42": (
    "v1 interior λ, ungated, seed 42",
    "2026-12-04/e2_interior_060_025_015_seed42_train.log",
  ),
  "rad006-ungated-s42": (
    "RAD 0.006, ungated, seed 42",
    "2026-12-05/e2_interior_060_025_015_rad0.006_seed42_train.log",
  ),
}

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
_MEAN = re.compile(r"^\s*Mean ([\w./]+):\s+(-?[0-9.]+(?:e[-+]?\d+)?)\s*$")
KEYS = ("explained_variance_success", "explained_variance_energy", "explained_variance_smooth")


def parse(text: str) -> list[dict[str, float]]:
  rows: list[dict[str, float]] = []
  current: dict[str, float] | None = None
  for line in _ANSI.sub("", text).splitlines():
    match = _ITER.search(line)
    if match:
      current = {"iteration": float(match.group(1))}
      rows.append(current)
      continue
    if current is None:
      continue
    mean = _MEAN.match(line)
    if mean:
      current[mean.group(1)] = float(mean.group(2))
  return rows


def main() -> None:
  previous = json.loads(OUT.read_text()) if OUT.exists() else {"runs": []}
  known = {run["id"]: run for run in previous.get("runs", [])}
  runs = []
  for run_id, (label, rel) in RUNS.items():
    path = LOG_ROOT / rel
    if not path.exists():
      if run_id in known:
        print(f"warning: {path} missing, keeping the previous extraction")
        runs.append(known[run_id])
      else:
        print(f"warning: {path} missing, skipping {run_id}")
      continue
    points = [
      {
        "iteration": int(row["iteration"]),
        **{k.replace("explained_variance_", "ev_"): round(row[k], 4)
           for k in KEYS if k in row},
      }
      for row in parse(path.read_text(errors="replace"))
    ]
    if not points:
      raise SystemExit(f"no 'Learning iteration' blocks in {path}")
    runs.append(
      {
        "id": run_id,
        "label": label,
        "log": str(path),
        "points": points,
        "final": points[-1],
      }
    )
    print(f"{run_id:26s} {len(points):4d} iterations  final ev_success {points[-1].get('ev_success'):+.4f}")

  OUT.parent.mkdir(parents=True, exist_ok=True)
  OUT.write_text(
    json.dumps(
      {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "log_root": str(LOG_ROOT),
        "runs": runs,
      },
      indent=2,
    )
    + "\n"
  )
  print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
  main()
