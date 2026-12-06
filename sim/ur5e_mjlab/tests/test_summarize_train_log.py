"""Tests for the training-log summarizer.

Run from `sim/ur5e_mjlab/`:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_summarize_train_log.py -q
"""

from __future__ import annotations

from summarize_train_log import parse_log

SAMPLE = "\x1b[1m                            Learning iteration 0/200                            \x1b[0m\n"
SAMPLE += """
                               Run name: demo
                     Mean value_success loss: 0.1210
                      Mean explained_variance_success: -0.0012
         Mean explained_variance_energy: 1.5e-05
"""
SAMPLE += "################################################################################\n"
SAMPLE += "\x1b[1m                            Learning iteration 50/200                            \x1b[0m\n"
SAMPLE += """
                      Mean explained_variance_success: 0.4210
                       Mean explained_variance_energy: -0.0300
"""


def test_parse_log_collects_blocks_in_order() -> None:
  rows = parse_log(SAMPLE)
  assert [int(row["iteration"]) for row in rows] == [0, 50]
  assert rows[0]["explained_variance_success"] == -0.0012
  assert rows[0]["explained_variance_energy"] == 1.5e-05
  assert rows[1]["explained_variance_success"] == 0.4210
  # A key omitted from a block is simply absent, never carried over.
  assert "explained_variance_smooth" not in rows[1]


def test_parse_log_ignores_prose_before_first_block() -> None:
  rows = parse_log("Mean explained_variance_success: 9.9\n" + SAMPLE)
  assert rows[0]["iteration"] == 0
  assert rows[0]["explained_variance_success"] == -0.0012
