"""Generate the data and figures used by the companion site.

Reads the evaluator JSON rows written by `evaluate_bc_sweep.py`, computes the
same statistics the paper reports (paired percentile bootstrap CIs, n=2000, the
protocol used by `analyze_bc_baselines.py`), renders the figures, copies the
rollout media, and writes `site/data/site-data.json`.

Run from the repository root or from `site/`:

    python3 site/scripts/build_data.py

Only system Python is required (`numpy`, `matplotlib`, `PIL`); no mjlab, no
simulator, no GPU. Everything is idempotent: rerun it after new evaluations and
commit the regenerated `site/data`, `site/public/figures` and `site/public/media`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
SITE = REPO / "site"
EVAL_ROOT = Path("/home/rahat/log/rsl_rl/ur5e_eval")
VISUALS = REPO / "docs" / "visuals" / "2026-12-07-v3-gate"
FIG_DIR = SITE / "public" / "figures"
MEDIA_DIR = SITE / "public" / "media"
DATA_FILE = SITE / "data" / "site-data.json"
TRAIN_DIAGNOSTICS = SITE / "data" / "train-diagnostics.json"

BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
GATE_M = 0.05
DATE_DIRS = ("2026-12-03", "2026-12-04", "2026-12-05", "2026-12-07")

C = {
  "oracle": "#1f4e79",
  "interior": "#7b3fa0",
  "control": "#c26a00",
  "noise": "#7a7a7a",
  "rad": "#2f7d6d",
  "gate": "#c62828",
  "ink": "#1d2327",
  "muted": "#5b6570",
  "grid": "#d7dde3",
  "pass": "#1a7f37",
  "fail": "#c62828",
}


# --------------------------------------------------------------------------- #
# data helpers
# --------------------------------------------------------------------------- #
def eval_path(name: str) -> Path:
  """Resolve `name` against every date directory, newest last."""
  for date in DATE_DIRS:
    candidate = EVAL_ROOT / date / f"{name}.json"
    if candidate.exists():
      return candidate
  raise FileNotFoundError(f"no evaluation JSON named {name}")


def load(name: str) -> list[dict]:
  return json.loads(eval_path(name).read_text())


def _arr(rows: list[dict], key: str) -> np.ndarray:
  if key == "success":
    return np.array([float(bool(r["success"])) for r in rows])
  return np.array([float(r["returns"][key]) for r in rows])


def _ci(values: np.ndarray, rng: np.random.Generator) -> dict:
  idx = rng.integers(0, len(values), size=(BOOTSTRAP, len(values)))
  lo, hi = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
  return {"mean": round(float(values.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def describe(name: str, label: str, gate: bool | None = None) -> dict:
  rows = load(name)
  rng = np.random.default_rng(BOOTSTRAP_SEED)
  out = {
    "key": name,
    "label": label,
    "n": len(rows),
    "seeds": sorted({int(r["seed"]) for r in rows}),
    "cap_rad_s": rows[0].get("cap_rad_s"),
    "episode_length_s": rows[0].get("episode_length_s"),
    "success_gate_window_steps": rows[0].get("success_gate_window_steps"),
    "success": round(float(_arr(rows, "success").mean()), 4),
    "success_ci": None,
    "final_error_mean": round(float(np.mean([r["final_error"] for r in rows])), 5),
    "final_error_p95": round(float(np.percentile([r["final_error"] for r in rows], 95)), 5),
    "final_error_max": round(float(max(r["final_error"] for r in rows)), 5),
    "returns": {},
  }
  succ = _arr(rows, "success")
  out["success_ci"] = _ci(succ, rng)
  for key in ("energy", "smooth"):
    out["returns"][key] = _ci(_arr(rows, key), rng)
  out["returns"]["success"] = _ci(_arr(rows, "success"), rng)
  per_seed: dict[int, list[bool]] = {}
  for r in rows:
    per_seed.setdefault(int(r["seed"]), []).append(bool(r["success"]))
  out["per_seed"] = [
    {"seed": seed, "n": len(vals), "success": round(float(np.mean(vals)), 4)}
    for seed, vals in sorted(per_seed.items())
  ]
  if gate is not None:
    out["gated"] = gate
  return out


def paired(a: list[dict], b: list[dict]) -> tuple[list[dict], list[dict]]:
  """Align two rolls on (seed, env); both must cover the same cells."""
  index_b = {(int(r["seed"]), int(r["env"])): r for r in b}
  aa, bb = [], []
  for r in a:
    key = (int(r["seed"]), int(r["env"]))
    if key in index_b:
      aa.append(r)
      bb.append(index_b[key])
  if len(aa) != len(index_b) or len(aa) == 0:
    raise ValueError(f"pairing failed: {len(aa)} of {len(a)} / {len(b)}")
  return aa, bb


def delta(a_name: str, b_name: str, label: str) -> dict:
  a, b = paired(load(a_name), load(b_name))
  rng = np.random.default_rng(BOOTSTRAP_SEED)
  out = {"label": label, "a": a_name, "b": b_name, "n": len(a)}
  for key in ("success", "energy", "smooth"):
    diff = _arr(b, key) - _arr(a, key)
    out[key] = _ci(diff, rng)
  return out


def success_rate(rows: list[dict]) -> float:
  return float(np.mean([bool(r["success"]) for r in rows]))


def curve(run_id: str, label: str, colour: str, files: list[str]) -> dict:
  points = []
  for path in files:
    rows = load(path)
    match = Path(path).name.split("_m")[-1].split("_")[0]
    points.append(
      {
        "iteration": int(match),
        "success": round(success_rate(rows), 4),
        "final_error_mean": round(float(np.mean([r["final_error"] for r in rows])), 5),
        "n": len(rows),
        "file": path,
      }
    )
  return {"id": run_id, "label": label, "colour": colour, "points": points}


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def style_axes(ax):
  ax.grid(axis="y", color=C["grid"], lw=0.8, alpha=0.9)
  ax.set_axisbelow(True)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color("#9aa4ad")
  ax.tick_params(colors=C["muted"], labelsize=9)


def save(fig, name):
  FIG_DIR.mkdir(parents=True, exist_ok=True)
  fig.tight_layout()
  fig.savefig(FIG_DIR / name, dpi=150)
  plt.close(fig)


def fig_strip(sets, name="final_error_strip.png"):
  fig, ax = plt.subplots(figsize=(8.4, 4.4))
  rng = np.random.default_rng(0)
  for i, s in enumerate(sets):
    rows = load(s["key"])
    err = np.array([r["final_error"] for r in rows]) * 100
    x = i + rng.uniform(-0.13, 0.13, len(err))
    inside = err < GATE_M * 100
    ax.scatter(x[inside], err[inside], s=14, color=C["pass"], alpha=0.55, lw=0)
    ax.scatter(x[~inside], err[~inside], s=14, color=C["fail"], alpha=0.6, lw=0)
    ax.hlines(err.mean(), i - 0.24, i + 0.24, color=C["ink"], lw=2)
    ax.text(i, err.max() + 0.35, f"{100 * s['success']:.1f}%", ha="center",
            fontsize=9, color=C["ink"], fontweight="bold")
  ax.axhline(GATE_M * 100, color=C["gate"], ls="--", lw=1.1)
  ax.text(len(sets) - 0.55, GATE_M * 100 + 0.18, "5 cm success gate",
          color=C["gate"], fontsize=8, ha="right")
  ax.set_xticks(range(len(sets)))
  ax.set_xticklabels([s["short"] for s in sets], fontsize=9)
  ax.set_ylabel("final position error [cm]", color=C["muted"], fontsize=9)
  ax.set_title("Every evaluated episode, one dot each  (green inside the gate, red outside)",
               fontsize=11, color=C["ink"], loc="left")
  ax.set_ylim(0, max(11, ax.get_ylim()[1]))
  style_axes(ax)
  save(fig, name)


def fig_curves(curves, name="success_vs_iteration.png", figsize=(8.4, 4.2)):
  fig, ax = plt.subplots(figsize=figsize)
  for c in curves:
    xs = [p["iteration"] for p in c["points"]]
    ys = [100 * p["success"] for p in c["points"]]
    ax.plot(xs, ys, marker="o", ms=4.5, lw=1.6, color=c["colour"], label=c["label"])
  ax.axhline(90, color=C["gate"], ls="--", lw=1.1)
  ax.text(48, 91.5, "pre-registered selection rule: success ≥ 90%",
          color=C["gate"], fontsize=8)
  ax.set_xlabel("training iteration", color=C["muted"], fontsize=9)
  ax.set_ylabel("validation success [%]", color=C["muted"], fontsize=9)
  ax.set_ylim(-3, 106)
  ax.set_title("Checkpoint trajectories on validation seeds 42–45 (64 episodes each)",
               fontsize=11, color=C["ink"], loc="left")
  style_axes(ax)
  ax.legend(fontsize=7.5, frameon=False, ncol=1, loc="lower left")
  save(fig, name)


def fig_forest(deltas, name="paired_deltas.png"):
  metrics = [
    ("success", "success (fraction of episodes)", 0.02),
    ("energy", "R_energy (points, less negative = better)", 1.0),
    ("smooth", "R_smooth (points, less negative = better)", 13.0),
  ]
  fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.9),
                           gridspec_kw={"width_ratios": [1, 1, 1]})
  colours = [C["interior"], C["control"], C["muted"]]
  for ax, (key, title, tol) in zip(axes, metrics):
    ys = list(range(len(deltas)))[::-1]
    for y, d, colour in zip(ys, deltas, colours):
      s = d[key]
      ax.plot([s["lo"], s["hi"]], [y, y], color=colour, lw=2.4, solid_capstyle="round")
      ax.plot([s["mean"]], [y], "o", color=colour, ms=6)
    ax.axvline(0, color=C["ink"], lw=1.0)
    if key != "success":
      ax.axvspan(-tol, tol, color=C["grid"], alpha=0.55, lw=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([d["label"] for d in deltas], fontsize=7.5)
    ax.set_title(title, fontsize=8.5, color=C["muted"])
    ax.grid(axis="x", color=C["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
    ax.tick_params(colors=C["muted"], labelsize=7.5)
  fig.suptitle("Paired held-out deltas (B − A), 95% percentile bootstrap CI, n = 128",
               fontsize=10.5, color=C["ink"], x=0.01, ha="left")
  fig.text(0.01, 0.015,
           "Grey band: the noise band measured by injecting 0.00489 rad of oracle jitter "
           "(±0.74 energy, ±13.1 smooth).",
           fontsize=7, color=C["muted"])
  save(fig, name)


def fig_plane(sets, noise, name="objective_plane.png"):
  fig, ax = plt.subplots(figsize=(7.2, 4.6))
  oracle = sets[0]
  e0 = oracle["returns"]["energy"]["mean"]
  s0 = oracle["returns"]["smooth"]["mean"]
  ax.add_patch(
    plt.Rectangle((e0 - noise["energy"], s0 - noise["smooth"]),
                  2 * noise["energy"], 2 * noise["smooth"],
                  facecolor=C["grid"], alpha=0.75, lw=0, zorder=0))
  ax.text(e0, s0 + noise["smooth"] + 1.5, "oracle ± noise band", ha="center",
          fontsize=7.5, color=C["muted"])
  for s in sets:
    e = s["returns"]["energy"]["mean"]
    sm = s["returns"]["smooth"]["mean"]
    colour = s.get("colour", C["ink"])
    ax.scatter(e, sm, s=70, color=colour, zorder=3, edgecolor="white", lw=1.2)
    ax.annotate(s["short"], (e, sm), textcoords="offset points", xytext=(7, 6),
                fontsize=7.5, color=colour)
  ax.scatter([e0], [s0], marker="*", s=220, color=C["oracle"], zorder=4,
             edgecolor="white", lw=0.8)
  ax.set_xlabel("mean R_energy  (less negative = less motor effort)", color=C["muted"], fontsize=9)
  ax.set_ylabel("mean R_smooth  (less negative = less jerky)", color=C["muted"], fontsize=9)
  ax.set_title("Held-out objective means against the measured noise band",
               fontsize=11, color=C["ink"], loc="left")
  style_axes(ax)
  ax.grid(axis="x", color=C["grid"], lw=0.8)
  save(fig, name)


def fig_residual(name="residual_bound.png"):
  values = [
    ("one rate-limited step (0.3 rad/s × 0.02 s)", 0.006, C["gate"]),
    ("measured residual drift, iters 50→100", 0.00489, C["rad"]),
    ("RAD = 0.006 (safe, but no learning)", 0.006, C["muted"]),
    ("RAD = 0.5 (first setting, collapsed)", 0.5, C["interior"]),
  ]
  fig, ax = plt.subplots(figsize=(8.4, 2.7))
  for i, (label, value, colour) in enumerate(values):
    ax.plot([0.002, 1.0], [i, i], color="#e8edf1", lw=6, solid_capstyle="round", zorder=0)
    ax.plot([value], [i], "o", color=colour, ms=9, zorder=3)
    ax.text(value * 1.15, i + 0.22, f"{value:.3g} rad", fontsize=8, color=colour)
  ax.set_xscale("log")
  ax.set_xlim(0.002, 1.2)
  ax.set_yticks(range(len(values)))
  ax.set_yticklabels([v[0] for v in values], fontsize=8)
  ax.set_xlabel("action correction size [rad] (log scale)", color=C["muted"], fontsize=9)
  ax.set_title("The residual bound is ~80× larger than one legal step; the learned drift is one step",
               fontsize=10.5, color=C["ink"], loc="left")
  ax.grid(axis="x", which="major", color=C["grid"], lw=0.8)
  for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
  ax.tick_params(colors=C["muted"], labelsize=8)
  save(fig, name)


def _green_target_box(frame: Image.Image):
  """Locate the green target sphere by colour, return (cx, cy, radius) or None."""
  rgb = np.asarray(frame.convert("RGB")).astype(int)
  mask = (rgb[..., 1] > 110) & (rgb[..., 0] < 110) & (rgb[..., 2] < 110)
  if mask.sum() < 25:
    return None
  ys, xs = np.nonzero(mask)
  return float(xs.mean()), float(ys.mean()), float(max(np.ptp(xs), np.ptp(ys)) / 2 + 6)


def fig_task_frames(name="task_frames.png"):
  start = Image.open(VISUALS / "oracle" / "frame_000.png").convert("RGB")
  end = Image.open(VISUALS / "oracle" / "frame_498.png").convert("RGB")
  box = _green_target_box(end)
  if box:
    draw = ImageDraw.Draw(end)
    cx, cy, r = box
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=C["gate"], width=2)
    draw.line((cx + r, cy - r, cx + r + 18, cy - r - 16), fill=C["gate"], width=2)
    draw.text((min(cx + r + 22, end.width - 58), max(cy - r - 26, 4)), "target",
              fill=C["gate"])
  scale = 2
  w, h = start.size
  canvas = Image.new("RGB", (w * 2 * scale + 24, h * scale + 34), "white")
  for i, (frame, caption) in enumerate(((start, "t = 0 s: start pose"), (end, "t = 10 s: settled"))):
    frame = frame.resize((w * scale, h * scale), Image.LANCZOS)
    canvas.paste(frame, (i * (w * scale + 24), 26))
    ImageDraw.Draw(canvas).text((i * (w * scale + 24) + 6, 6), caption, fill=C["ink"])
  canvas.save(FIG_DIR / name)


def fig_reward_budget(name="success_kernel.png"):
  """The real success kernel from `mdp/rewards.py` + `morl/config.py`.

  reward = 0.5*(exp(-d^2/0.5^2) + exp(-d^2/0.1^2)) - 0.1*d, d in metres.
  """
  d = np.linspace(0.0, 0.30, 600)
  kernel = 0.5 * (np.exp(-(d / 0.5) ** 2) + np.exp(-(d / 0.1) ** 2)) - 0.1 * d
  fig, ax = plt.subplots(figsize=(8.4, 3.6))
  ax.plot(d * 100, kernel, color=C["oracle"], lw=2.0)
  for cm, colour in ((2.0, C["pass"]), (5.0, C["gate"])):
    value = 0.5 * (np.exp(-((cm / 100) / 0.5) ** 2) + np.exp(-((cm / 100) / 0.1) ** 2)) - 0.1 * cm / 100
    ax.plot([cm, cm], [0, value], color=colour, ls="--", lw=1.0)
    ax.scatter([cm], [value], color=colour, zorder=4, s=40)
    ax.annotate(f"{cm:.0f} cm → {value:.3f}", (cm, value), textcoords="offset points",
                xytext=(8, 4), color=colour, fontsize=9)
  ax.axvspan(0, 5, color=C["pass"], alpha=0.07, lw=0)
  ax.set_xlabel("tool-tip distance to target [cm]", color=C["muted"], fontsize=9)
  ax.set_ylabel("per-step success reward", color=C["muted"], fontsize=9)
  ax.set_title("The success kernel barely distinguishes 5 cm from 2 cm: 0.88 vs 0.98 per step",
               fontsize=10.5, color=C["ink"], loc="left")
  ax.set_ylim(0, 1.05)
  style_axes(ax)
  save(fig, name)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--skip-media", action="store_true")
  args = ap.parse_args()

  FIG_DIR.mkdir(parents=True, exist_ok=True)

  # ---- held-out evaluation sets ------------------------------------------
  holdout = [
    {
      "id": "oracle",
      "short": "oracle BC",
      "key": "v3_oracle_rad_na_p0.5_w100_holdout128",
      "label": "IK-oracle behaviour cloning, success reference",
      "colour": C["oracle"],
      "n": 128,
    },
    {
      "id": "interior50",
      "short": "interior λ @50",
      "key": "v3_060_025_015_rad0.5_p0.5_w100_seed42_m50_holdout128",
      "label": "λ = (0.6, 0.25, 0.15), gate, iteration 50 (rule pick)",
      "colour": C["interior"],
      "n": 128,
    },
    {
      "id": "control150",
      "short": "control (1,0,0) @150",
      "key": "v3_100_rad0.5_p0.5_w100_seed42_m150_holdout128",
      "label": "λ = (1, 0, 0), gate, iteration 150 (rule pick)",
      "colour": C["control"],
      "n": 128,
    },
    {
      "id": "v1s42",
      "short": "v1 interior @50",
      "key": "e2_interior_060_025_015_seed42_m50_holdout128",
      "label": "λ = (0.6, 0.25, 0.15), ungated, seed 42, iteration 50",
      "colour": "#a97fc4",
      "n": 128,
    },
    {
      "id": "v1s43",
      "short": "v1 interior s43",
      "key": "e2_interior_060_025_015_seed43_m50_holdout128",
      "label": "λ = (0.6, 0.25, 0.15), ungated, seed 43, iteration 50",
      "colour": "#a97fc4",
      "n": 128,
    },
    {
      "id": "v1s44",
      "short": "v1 interior s44",
      "key": "e2_interior_060_025_015_seed44_m50_holdout128",
      "label": "λ = (0.6, 0.25, 0.15), ungated, seed 44, iteration 50",
      "colour": "#a97fc4",
      "n": 128,
    },
    {
      "id": "rad006",
      "short": "RAD 0.006 @50",
      "key": "e2_interior_060_025_015_rad0.006_seed42_m50_holdout128",
      "label": "λ interior, residual authority 0.006 rad, iteration 50",
      "colour": C["rad"],
      "n": 128,
    },
    {
      "id": "noise",
      "short": "oracle + noise",
      "key": "bc_oracle_03_noise00489_holdout128",
      "label": "oracle with 0.00489 rad action noise (noise-band control)",
      "colour": C["noise"],
      "n": 128,
    },
  ]
  sets = []
  for item in holdout:
    described = describe(item["key"], item["label"])
    described.update({k: item[k] for k in ("id", "short", "colour")})
    sets.append(described)

  # ---- paired deltas ------------------------------------------------------
  deltas = [
    delta("v3_oracle_rad_na_p0.5_w100_holdout128",
          "v3_060_025_015_rad0.5_p0.5_w100_seed42_m50_holdout128",
          "interior − oracle"),
    delta("v3_oracle_rad_na_p0.5_w100_holdout128",
          "v3_100_rad0.5_p0.5_w100_seed42_m150_holdout128",
          "control − oracle"),
    delta("v3_060_025_015_rad0.5_p0.5_w100_seed42_m50_holdout128",
          "v3_100_rad0.5_p0.5_w100_seed42_m150_holdout128",
          "control − interior"),
    delta("bc_oracle_03_e2_holdout128",
          "bc_oracle_03_noise00489_holdout128",
          "noise − oracle"),
    delta("bc_oracle_03_e2_holdout128",
          "e2_interior_060_025_015_rad0.006_seed42_m50_holdout128",
          "RAD 0.006 − oracle"),
  ]

  noise_rows = paired(load("bc_oracle_03_e2_holdout128"), load("bc_oracle_03_noise00489_holdout128"))
  noise_band = {
    "energy": round(abs(float(_arr(noise_rows[1], "energy").mean() - _arr(noise_rows[0], "energy").mean())), 3),
    "smooth": round(abs(float(_arr(noise_rows[1], "smooth").mean() - _arr(noise_rows[0], "smooth").mean())), 2),
    "std_rad": 0.00489,
  }

  # ---- gate wiring check --------------------------------------------------
  def mean_success_return(name: str) -> float:
    return round(float(np.mean([r["returns"]["success"] for r in load(name)])), 2)

  gate_check = {
    "n_oracle": 128,
    "n_interior": 64,
    "oracle_ungated": mean_success_return("bc_oracle_03_e2_holdout128"),
    "oracle_gated": mean_success_return("v3_oracle_rad_na_p0.5_w100_holdout128"),
    "interior_ungated": mean_success_return("e2_interior_060_025_015_seed42_m100_64"),
    "interior_gated": mean_success_return("v3_060_025_015_rad0.5_p0.5_w100_seed42_m100_64"),
  }
  gate_check["oracle_delta_per_episode"] = round(
    (gate_check["oracle_gated"] - gate_check["oracle_ungated"]) / gate_check["n_oracle"], 4)
  gate_check["interior_delta_per_episode"] = round(
    (gate_check["interior_gated"] - gate_check["interior_ungated"]) / gate_check["n_interior"], 2)

  # ---- checkpoint curves --------------------------------------------------
  curves = [
    curve("v1-interior-s42",
          "v1 interior λ, seed 42 (ungated)", C["interior"],
          [f"e2_interior_060_025_015_seed42_m{m}_64" for m in (50, 100, 150, 199)]),
    curve("v1-interior-s43",
          "v1 interior λ, seed 43 (ungated)", "#a97fc4",
          [f"e2_interior_060_025_015_seed43_m{m}_64" for m in (50, 100)]),
    curve("v1-interior-s44",
          "v1 interior λ, seed 44 (ungated)", "#cbb3dd",
          [f"e2_interior_060_025_015_seed44_m{m}_64" for m in (50, 100)]),
    curve("v1-control-s42",
          "v1 λ = (1,0,0), seed 42 (ungated)", C["control"],
          [f"e2_interior_100_000_000_seed42_m{m}_64" for m in (50, 100, 150, 199)]),
    curve("rad006-s42",
          "RAD 0.006, seed 42", C["rad"],
          [f"e2_interior_060_025_015_rad0.006_seed42_m{m}_64" for m in (50, 100, 150, 199)]),
    curve("v3-interior-s42",
          "v3 interior λ + gate, seed 42", "#5c2a7d",
          [f"v3_060_025_015_rad0.5_p0.5_w100_seed42_m{m}_64" for m in (50, 100)]),
    curve("v3-control-s42",
          "v3 λ = (1,0,0) + gate, seed 42", "#8a4b00",
          [f"v3_100_rad0.5_p0.5_w100_seed42_m{m}_64" for m in (50, 100, 150, 199)]),
  ]

  # ---- critic diagnostics -------------------------------------------------
  # Parsed from the training stdout logs by extract_train_diagnostics.py; the
  # checkpoint rule reads ev_success at 50/100/150/199, so the site reports the
  # same iterations rather than only the final value.
  diag_raw = json.loads(TRAIN_DIAGNOSTICS.read_text())
  diag_runs = {run["id"]: run for run in diag_raw["runs"]}
  checkpoints = (50, 100, 150, 199)

  def ev_success(run_id: str, label: str) -> dict:
    run = diag_runs[run_id]
    values = {int(p["iteration"]): p.get("ev_success") for p in run["points"]}
    return {
      "label": label,
      "log": run["log"],
      "final": round(float(run["final"]["ev_success"]), 4),
      "per_checkpoint": {
        str(iteration): (round(float(values[iteration]), 4) if values.get(iteration) is not None else None)
        for iteration in checkpoints
      },
    }

  diagnostics = {
    "generated_at": diag_raw["generated_at"],
    "checkpoints": list(checkpoints),
    "ev_success": {
      "interior_gated": ev_success("v3-interior-gated-s42", "interior λ + gate, seed 42"),
      "control_gated": ev_success("v3-control-gated-s42", "λ = (1,0,0) + gate, seed 42"),
      "interior_ungated": ev_success("v1-interior-ungated-s42", "interior λ, ungated, seed 42"),
      "ungated_comparator": ev_success(
        "rad006-ungated-s42", "RAD 0.006, ungated (the §27.20 comparator)"),
    },
  }

  # ---- figures ------------------------------------------------------------
  strip_sets = [next(s for s in sets if s["id"] == i) for i in ("oracle", "interior50", "control150", "noise")]
  fig_strip(strip_sets)
  fig_curves(curves)
  fig_forest(deltas)
  plane_sets = [next(s for s in sets if s["id"] == i)
                for i in ("oracle", "interior50", "control150", "v1s42", "v1s43", "v1s44", "rad006")]
  fig_plane(plane_sets, noise_band)
  fig_residual()
  fig_task_frames()
  fig_reward_budget()

  # ---- media --------------------------------------------------------------
  policies = []
  if not args.skip_media and VISUALS.exists():
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((VISUALS / "summary.json").read_text())
    for label, rel in (
      ("oracle", "oracle"),
      ("interior_lambda_iter50", "interior_lambda_iter50"),
      ("interior_lambda_iter100", "interior_lambda_iter100"),
      ("control_1_0_0_iter150", "control_1_0_0_iter150"),
    ):
      src = VISUALS / rel
      dst = MEDIA_DIR / "v3-gate" / rel
      dst.mkdir(parents=True, exist_ok=True)
      for name in ("reach.mp4", "final_zoom.png", "frame_000.png",
                   "frame_124.png", "frame_249.png", "frame_373.png", "frame_498.png"):
        if (src / name).exists():
          shutil.copy2(src / name, dst / name)
      row = summary.get(label, {})
      policies.append(
        {
          "id": rel,
          "label": label.replace("_", " "),
          "video": f"media/v3-gate/{rel}/reach.mp4",
          "zoom": f"media/v3-gate/{rel}/final_zoom.png",
          "final_error": round(float(row.get("final_error", 0.0)), 5),
          "min_error": round(float(row.get("min_error", 0.0)), 5),
          "success": bool(row.get("final_success", False)),
        }
      )
    for name in ("contact_sheet.png", "error_vs_time.png", "trajectory_2d.png"):
      if (VISUALS / name).exists():
        shutil.copy2(VISUALS / name, MEDIA_DIR / "v3-gate" / name)
    policies.sort(key=lambda p: {"oracle": 0, "interior_lambda_iter50": 1,
                                 "interior_lambda_iter100": 2,
                                 "control_1_0_0_iter150": 3}[p["id"]])

  # ---- write JSON ---------------------------------------------------------
  commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
  data = {
    "meta": {
      "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
      "commit": commit,
      "bootstrap": BOOTSTRAP,
      "bootstrap_seed": BOOTSTRAP_SEED,
      "eval_root": str(EVAL_ROOT),
      "visuals_root": str(VISUALS.relative_to(REPO)),
    },
    "task": {
      "episode_length_s": 10.0,
      "step_dt": 0.02,
      "steps": 500,
      "cap_rad_s": 0.3,
      "cap_step_rad": 0.006,
      "success_gate_m": GATE_M,
      "dwell_steps": 20,
      "action_dim": 6,
      "obs_dim": 27,
    },
    "sets": sets,
    "deltas": deltas,
    "curves": curves,
    "noise_band": noise_band,
    "gate_check": gate_check,
    "diagnostics": diagnostics,
    "policies": policies,
    "figures": sorted(p.name for p in FIG_DIR.glob("*.png")),
  }
  DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
  DATA_FILE.write_text(json.dumps(data, indent=2) + "\n")

  print(f"wrote {DATA_FILE.relative_to(REPO)}")
  for name in data["figures"]:
    print(f"  figure {name}")
  print(f"  {len(policies)} rollout policies")
  print(f"  noise band: energy {noise_band['energy']}, smooth {noise_band['smooth']}")


if __name__ == "__main__":
  main()
