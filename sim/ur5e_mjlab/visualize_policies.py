"""Side-by-side visual check of several reaching policies.

Builds one rollout per `--policy LABEL=CHECKPOINT[:RAD]`, renders every step,
and writes a comparison page: a contact sheet, a position-error trace against
the 5 cm success gate, a 3D end-effector path, one MP4 per policy, and an
`index.html` that puts them on one page.

`RAD` enables the bounded residual actor (`pi = BC + RAD * tanh(delta)`) before
loading, which is required for checkpoints trained with `--residual-max-delta`.

Run from `sim/ur5e_mjlab/`:

    UV_OFFLINE=1 uv run --with mjlab python visualize_policies.py \
        --policy oracle=$HOME/log/rsl_rl/ur5e_bc/random_target_lr03/model_0.pt \
        --policy interior50=RUN/model_50.pt:0.5 \
        --policy interior100=RUN/model_100.pt:0.5 \
        --lambda 0.6 0.25 0.15 --cap 0.3 --out-dir ../../docs/visuals/v3_gate \
        --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy as media
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from PIL import Image, ImageDraw
from tensordict import TensorDict

from morl import (
  MoVecEnvWrapper,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)
from reaching_env_cfg import COMMAND_NAME, EE_SITE

SUCCESS_GATE_M = 0.05
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _parse_policy(spec: str) -> tuple[str, Path, float | None]:
  label, rest = spec.split("=", 1)
  ckpt, _, rad = rest.partition(":")
  return label, Path(ckpt), (float(rad) if rad else None)


def _rollout(
  checkpoint: Path,
  rad: float | None,
  lam: tuple[float, float, float],
  cap: float,
  episode_length_s: float,
  seed: int,
  device: str,
  frames_dir: Path,
  fps: int,
):
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(
      1,
      play=True,
      fixed_lambda=lam,
      action_rate_limit_rad_s=cap,
      success_mode="final",
      episode_length_s=episode_length_s,
    ),
    device=device,
    render_mode="rgb_array",
  )
  env.seed(seed)
  vec = MoVecEnvWrapper(env)

  runner = make_morl_runner(
    vec,
    make_morl_runner_cfg(
      seed=seed,
      steps_per_env=24,
      iterations=1,
      init_std=0.05,
      entropy_coef=0.0,
      experiment_name="ur5e_visual",
    ),
    frames_dir / "runner",
    device,
    reward_weights=lam,
    use_preferences=False,
  )
  if rad is not None:
    runner.alg.enable_residual(rad)
  runner.load(
    str(checkpoint),
    load_cfg={"actor": True},
    strict=True,
    map_location=device,
  )
  actor = runner.alg._raw_actor
  actor.eval()

  command = env.command_manager.get_term(COMMAND_NAME)
  robot = env.scene["robot"]
  ee_ids = robot.find_sites(EE_SITE)[0]

  obs, _ = vec.reset()
  target = command.target_pos[0].detach().cpu().numpy().copy()
  frames: list[np.ndarray] = []
  errors: list[float] = []
  ee_path: list[np.ndarray] = []
  with torch.no_grad():
    for _ in range(int(round(episode_length_s / env.step_dt))):
      td = TensorDict(
        {"actor": obs["actor"]}, batch_size=[env.num_envs], device=env.device
      )
      obs, _, dones, _ = vec.step(actor(td))
      if bool(torch.any(dones)):
        break
      frames.append(np.asarray(env.render()))
      errors.append(float(command.metrics["position_error"][0].item()))
      ee_path.append(
        robot.data.site_pos_w[0, ee_ids].squeeze(0).detach().cpu().numpy().copy()
      )
  vec.close()

  selected = sorted({min(int(f * (len(frames) - 1)), len(frames) - 1) for f in FRACTIONS})
  paths = []
  for index in selected:
    path = frames_dir / f"frame_{index:03d}.png"
    media.write_image(str(path), frames[index])
    paths.append(path)
  media.write_video(str(frames_dir / "reach.mp4"), frames, fps=fps)

  # Central crop of the final frame, upscaled, so the tip-to-target gap is
  # readable at the 320x240 render resolution.
  last = Image.fromarray(frames[-1])
  w, h = last.size
  box = (int(w * 0.25), int(h * 0.20), int(w * 0.75), int(h * 0.80))
  crop = last.crop(box)
  zoom = frames_dir / "final_zoom.png"
  crop.resize((crop.width * 3, crop.height * 3), Image.NEAREST).save(zoom)

  return {
    "frames": [str(p) for p in paths],
    "frame_indices": selected,
    "video": str(frames_dir / "reach.mp4"),
    "steps": len(frames),
    "dt": float(env.step_dt),
    "target": target.tolist(),
    "final_error": errors[-1],
    "min_error": float(min(errors)),
    "final_success": bool(errors[-1] < SUCCESS_GATE_M),
    "errors": errors,
    "ee_path": np.asarray(ee_path).tolist(),
    "lam": list(lam),
    "cap": cap,
  }


def _contact_sheet(rows: list[tuple[str, dict]], out: Path) -> None:
  tiles = [Image.open(row["frames"][0]) for _, row in rows]
  w, h = tiles[0].size
  pad, head = 8, 34
  sheet = Image.new("RGB", (len(FRACTIONS) * w + pad * (len(FRACTIONS) + 1),
                            len(rows) * (h + head) + pad), "white")
  draw = ImageDraw.Draw(sheet)
  for r, (label, row) in enumerate(rows):
    y = pad + r * (h + head)
    for c, path in enumerate(row["frames"]):
      x = pad + c * (w + pad)
      sheet.paste(Image.open(path), (x, y + head))
      t = row["frame_indices"][c] * row["dt"]
      draw.text((x + 4, y + head - 14), f"{t:.1f}s", fill="black")
    draw.text(
      (pad, y + 4),
      f"{label}: final error {row['final_error'] * 100:.1f} cm "
      f"({'success' if row['final_success'] else 'FAIL'}, gate 5 cm)",
      fill="black",
    )
  sheet.save(out)


def _error_plot(rows: list[tuple[str, dict]], out: Path) -> None:
  fig, ax = plt.subplots(figsize=(8, 4), dpi=140)
  for label, row in rows:
    t = np.arange(row["steps"]) * row["dt"]
    ax.plot(t, np.asarray(row["errors"]) * 100, label=label, lw=1.6)
  ax.axhline(SUCCESS_GATE_M * 100, color="crimson", ls="--", lw=1.2,
             label="success gate (5 cm)")
  ax.set_xlabel("time in episode [s]")
  ax.set_ylabel("position error [cm]")
  ax.set_title("Tool-tip distance to target (lower is better)")
  ax.grid(alpha=0.25)
  ax.legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(out)
  plt.close(fig)


def _trajectory_plot(rows: list[tuple[str, dict]], out: Path) -> None:
  """2D projections of the tool-tip path (mplot3d is not installed here)."""
  fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=140)
  for ax, (i, j, names) in zip(axes, ((0, 2, "x-z"), (0, 1, "x-y"))):
    for label, row in rows:
      path = np.asarray(row["ee_path"])
      ax.plot(path[:, i], path[:, j], label=label, lw=1.4)
    if rows:
      target = np.asarray(rows[0][1]["target"])
      ax.scatter(target[i], target[j], marker="*", s=150, color="crimson",
                 label="target", zorder=5)
    ax.set_xlabel(f"{names[0]} [m]")
    ax.set_ylabel(f"{names[1]} [m]")
    ax.set_title(f"Tool-tip path, {names} plane")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
  fig.tight_layout()
  fig.savefig(out)
  plt.close(fig)


def _index(rows: list[tuple[str, dict]], out: Path, args) -> None:
  blocks = []
  zooms = []
  for label, row in rows:
    verdict = "SUCCESS" if row["final_success"] else "FAIL"
    colour = "#1a7f37" if row["final_success"] else "#c62828"
    zooms.append(
      f'<figure style="display:inline-block;margin:6px;text-align:center">'
      f'<img src="{label}/final_zoom.png" width="270">'
      f'<figcaption style="font-size:13px">{label}<br>'
      f'<b style="color:{colour}">{row["final_error"] * 100:.1f} cm — {verdict}</b>'
      f"</figcaption></figure>"
    )
    blocks.append(
      f"<section><h2>{label} — {verdict}</h2>"
      f"<p>final error <b>{row['final_error'] * 100:.1f} cm</b>, "
      f"best {row['min_error'] * 100:.1f} cm, {row['steps']} steps</p>"
      f'<video src="{label}/reach.mp4" controls width="480"></video>'
      f"</section>"
    )
  extra = ""
  for name in ("final_error_strip.png", "checkpoint_trajectories.png"):
    if (out.parent / name).exists():
      title = "All paired episodes" if "strip" in name else "Checkpoint trajectories"
      extra += f'<h2>{title}</h2><img src="{name}" style="width:100%">'

  html = f"""<!doctype html><meta charset="utf-8"><title>policy comparison</title>
<body style="font-family:system-ui,sans-serif;max-width:1000px;margin:2em auto">
<h1>Reaching policies, cap {args.cap} rad/s, seed {args.seed}</h1>
<p>Same seed and target for every row, same 5 cm gate as the paper experiments.
The zoom is the final frame, cropped and enlarged: the red star side is the
target, so the visible gap is the final error.</p>
<h2>Final frame, zoomed</h2>
{''.join(zooms)}
<img src="contact_sheet.png" style="width:100%">
<img src="error_vs_time.png" style="width:100%">
<img src="trajectory_2d.png" style="width:90%">
{extra}
{''.join(blocks)}
</body>"""
  out.write_text(html)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--policy", action="append", required=True, metavar="LABEL=CKPT[:RAD]")
  ap.add_argument("--lambda", dest="lam", nargs=3, type=float, default=[1.0, 0.0, 0.0])
  ap.add_argument("--cap", type=float, default=0.3)
  ap.add_argument("--episode-length-s", type=float, default=10.0)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--fps", type=int, default=50)
  ap.add_argument("--device", default="cpu")
  ap.add_argument(
    "--out-dir",
    type=Path,
    default=Path(__file__).resolve().parent.parent / "docs" / "visuals" / "policy_comparison",
    help="Defaults to a durable folder inside the repo, not /tmp.",
  )
  args = ap.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  lam = tuple(args.lam)
  rows: list[tuple[str, dict]] = []
  for spec in args.policy:
    label, checkpoint, rad = _parse_policy(spec)
    frames_dir = args.out_dir / label
    frames_dir.mkdir(parents=True, exist_ok=True)
    row = _rollout(
      checkpoint, rad, lam, args.cap, args.episode_length_s,
      args.seed, args.device, frames_dir, args.fps,
    )
    row["checkpoint"] = str(checkpoint)
    row["residual_max_delta"] = rad
    rows.append((label, row))
    print(
      f"{label:>14s}: steps={row['steps']:3d} final={row['final_error']*100:5.1f} cm "
      f"min={row['min_error']*100:5.1f} cm success={row['final_success']}",
      flush=True,
    )

  _contact_sheet(rows, args.out_dir / "contact_sheet.png")
  _error_plot(rows, args.out_dir / "error_vs_time.png")
  _trajectory_plot(rows, args.out_dir / "trajectory_2d.png")
  _index(rows, args.out_dir / "index.html", args)
  (args.out_dir / "summary.json").write_text(
    json.dumps({label: {k: v for k, v in row.items() if k != "ee_path"}
                for label, row in rows}, indent=2) + "\n"
  )
  print(f"\nOpen {args.out_dir / 'index.html'}")


if __name__ == "__main__":
  main()
