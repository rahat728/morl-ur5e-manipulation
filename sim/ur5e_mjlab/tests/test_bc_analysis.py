"""Seed-level paired aggregation for `analyze_bc_baselines.py`."""

from __future__ import annotations

import numpy as np

from analyze_bc_baselines import _print_seed_delta, _seed_delta_rows


def _row(success: bool, energy: float, smooth: float) -> dict:
  return {
    "success": success,
    "returns": {"energy": energy, "smooth": smooth},
  }


def test_seed_delta_rows_average_within_seed_first() -> None:
  # Seed A: energy {0, 2} -> 1; seed B: energy {10, 10} -> 10. Delta = +9.
  map_a = {(0, 0): _row(True, 0.0, -1.0), (0, 1): _row(True, 2.0, -3.0)}
  map_b = {(0, 0): _row(True, 10.0, -5.0), (0, 1): _row(True, 10.0, -7.0)}
  rows = _seed_delta_rows([map_a], [map_b])
  assert len(rows) == 1
  assert rows[0]["energy"] == 9.0
  assert rows[0]["success"] == 0.0
  assert rows[0]["smooth"] == -4.0


def test_seed_delta_rows_require_shared_episodes() -> None:
  map_a = {(0, 0): _row(True, 0.0, 0.0)}
  map_b = {(1, 0): _row(True, 0.0, 0.0)}
  assert _seed_delta_rows([map_a], [map_b]) == []


def test_print_seed_delta_weights_seeds_equally(capsys) -> None:
  # Seed 1 has two episodes (delta 10 each), seed 2 has one episode (delta 0).
  # The reported mean must be 5 (mean of seed means), not 20/3.
  map_a = [
    {(0, 0): _row(True, 0.0, 0.0), (0, 1): _row(True, 0.0, 0.0)},
    {(0, 0): _row(True, 0.0, 0.0)},
  ]
  map_b = [
    {(0, 0): _row(True, 10.0, 0.0), (0, 1): _row(True, 10.0, 0.0)},
    {(0, 0): _row(True, 0.0, 0.0)},
  ]
  _print_seed_delta("a->b", ["s1", "s2"], 10.0, map_a, map_b, np.random.default_rng(0), 200)
  out = capsys.readouterr().out
  assert "seeds=2" in out
  assert "+5.000" in out
  assert "+10.000" in out  # per-seed detail for s1
  assert "+0.000" in out  # per-seed detail for s2
