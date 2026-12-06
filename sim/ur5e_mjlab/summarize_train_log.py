"""Summarize a `train_morl.py` stdout log into per-iteration metrics.

The trainer prints an ANSI-coloured block per `Learning iteration N/M` with
`Mean <key>: <value>` lines, so the interesting quantities (per-head explained
variance, value losses, reward means) are only reachable by parsing the log.

Run from `sim/ur5e_mjlab/`:

    UV_OFFLINE=1 uv run --with mjlab python summarize_train_log.py LOG \
        --keys explained_variance_success,explained_variance_energy

    # final iteration only, JSON for the record
    ... summarize_train_log.py LOG --last --json-out /tmp/opencode/train_summary.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
_MEAN = re.compile(r"^\s*Mean ([\w./]+):\s+(-?[0-9.]+(?:e[-+]?\d+)?)\s*$")


def parse_log(text: str) -> list[dict[str, float]]:
  """Return one `{metric: value}` dict per `Learning iteration` block."""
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


def _fmt(value: float) -> str:
  return f"{value:+.4f}" if abs(value) < 100 else f"{value:+.2f}"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("log", type=Path)
  ap.add_argument(
    "--keys",
    default="explained_variance_success,explained_variance_energy,explained_variance_smooth",
    help="Comma-separated `Mean ...` keys to tabulate.",
  )
  ap.add_argument(
    "--every",
    type=int,
    default=25,
    help="Print every Nth iteration (the last row is always printed).",
  )
  ap.add_argument("--last", action="store_true", help="Print only the last row.")
  ap.add_argument("--json-out", type=Path, default=None)
  args = ap.parse_args()

  rows = parse_log(args.log.read_text(errors="replace"))
  if not rows:
    raise SystemExit(f"no 'Learning iteration' blocks found in {args.log}")
  keys = [k.strip() for k in args.keys.split(",") if k.strip()]

  header = "iter   " + "  ".join(f"{k.replace('explained_variance_', 'ev_')[:12]:>12s}" for k in keys)
  print(header)
  missing = sorted({k for k in keys for row in rows if k not in row})
  if missing:
    print(f"(missing from log: {', '.join(missing)})")
  for i, row in enumerate(rows):
    last = i == len(rows) - 1
    if args.last and not last:
      continue
    if not args.last and not last and int(row["iteration"]) % args.every:
      continue
    cells = "  ".join(f"{_fmt(row[k]):>12s}" if k in row else f"{'-':>12s}" for k in keys)
    print(f"{int(row['iteration']):5d}  {cells}")

  if args.json_out is not None:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
      "log": str(args.log),
      "iterations": rows,
      "last": rows[-1],
      "keys": keys,
    }
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.json_out}")


if __name__ == "__main__":
  main()
