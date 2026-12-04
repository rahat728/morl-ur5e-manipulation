from pathlib import Path

from select_checkpoint import checkpoint_iter, select


def test_checkpoint_iter_parses_run_names():
  assert checkpoint_iter(Path("e2_interior_060_025_015_seed42_m150_64.json")) == 150
  assert checkpoint_iter(Path("e2_interior_060_025_015_seed42_m50_64.json")) == 50


def test_select_takes_first_pass():
  selected, rows = select([(50, 0.5, 64), (100, 0.91, 64), (150, 0.95, 64)])
  assert selected == 100
  assert [r["reason"] for r in rows] == ["below_threshold", "selected", "after_stop"]


def test_select_stops_at_first_later_drop():
  selected, rows = select([(50, 0.85, 64), (100, 0.93, 64), (150, 0.88, 64), (199, 0.99, 64)])
  assert selected == 100
  assert rows[2]["reason"] == "stop"
  assert rows[3]["reason"] == "after_stop"
  assert not rows[3]["eligible"]


def test_select_none_when_never_reached():
  selected, rows = select([(50, 0.2, 64), (100, 0.6, 64)])
  assert selected is None
  assert all(not r["eligible"] for r in rows)


def test_select_threshold_is_inclusive():
  selected, _ = select([(50, 0.90, 64)])
  assert selected == 50
