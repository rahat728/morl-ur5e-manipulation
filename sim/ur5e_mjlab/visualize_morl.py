"""Render a visual check for a λ-conditioned MORL checkpoint.

Produces a real-time MP4 of the UR5e reaching its target, selected frames, a
contact sheet, a metrics plot, a 3D trajectory projection, and (optionally) the
fixed-preference evaluation table. Also writes an `index.html` that puts the
artifacts on one page, so the check is a browser tab rather than a folder of
loose files.

Run from `sim/ur5e_mjlab/`:

    PYTHONPATH=. uv run --with mjlab python visualize_morl.py \
        --checkpoint ~/log/rsl_rl/ur5e_bc/random_target_large/model_0_lambda.pt \
        --lambda 1 0 0 --out-dir /tmp/opencode/morl_visuals

Then open `/tmp/opencode/morl_visuals/index.html`, or serve the directory:

    python3 -m http.server 8081 --directory /tmp/opencode/morl_visuals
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

import mdp as ur5e_mdp
from evaluate_morl import DEFAULT_LAMBDAS, _evaluate
from morl import (
  MoVecEnvWrapper,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)
from reaching_env_cfg import (
  COMMAND_NAME,
  EE_SITE,
  PREFERENCE_COMMAND_NAME,
  SELF_COLLISION_SENSOR,
)


def _load_actor(
  vec: MoVecEnvWrapper,
  checkpoint: Path,
  lam: tuple[float, float, float],
  out_dir: Path,
  device: str,
):
  runner_cfg = make_morl_runner_cfg(
    seed=42,
    steps_per_env=24,
    iterations=1,
    init_std=0.05,
    entropy_coef=0.001,
    experiment_name="ur5e_morl_visual",
  )
  runner = make_morl_runner(
    vec,
    runner_cfg,
    out_dir / "runner",
    device,
    reward_weights=lam,
    use_preferences=True,
  )
  runner.load(
    str(checkpoint),
    load_cfg={"actor": True},
    strict=True,
    map_location=device,
  )
  actor = runner.alg._raw_actor
  actor.eval()
  return actor


def _lambda_weight_norm(actor) -> float:
  """L1 norm of the actor input columns that receive λ (the last three)."""
  first = next(m for m in actor.modules() if isinstance(m, torch.nn.Linear))
  return float(first.weight[:, -3:].abs().sum().item())


def _frame_array(frame) -> np.ndarray:
  arr = np.asarray(frame)
  if arr.ndim == 4:
    arr = arr[0]
  if arr.dtype != np.uint8:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
  return arr


def _record_video(
  env: MoVecEnvWrapper,
  actor,
  lam: tuple[float, float, float],
  steps: int,
  fps: int,
  out_dir: Path,
) -> dict:
  command = env.unwrapped.command_manager.get_term(COMMAND_NAME)
  preference = env.unwrapped.command_manager.get_term(PREFERENCE_COMMAND_NAME)
  robot = env.unwrapped.scene["robot"]
  ee_ids = robot.find_sites(EE_SITE)[0]

  preference.set_fixed_lambda(lam)
  obs, _ = env.reset()

  frames: list[np.ndarray] = []
  errors: list[float] = []
  speeds: list[float] = []
  self_collisions: list[float] = []
  ee_positions: list[np.ndarray] = []
  returns = torch.zeros(3)
  cumulative_returns: list[np.ndarray] = []

  for _ in range(steps):
    td = TensorDict(
      {"actor": obs["actor"]},
      batch_size=[env.num_envs],
      device=env.device,
    )
    with torch.no_grad():
      actions = actor(td)
    obs, _, dones, _ = env.step(actions)

    # A timeout auto-resets inside `env.step`, so the returned frame/metrics
    # describe the next episode. Drop that transition; the last recorded frame
    # is then the real end of the reach, not the reset pose.
    if bool(torch.any(dones)):
      break

    frame = env.unwrapped.render()
    if frame is not None:
      frames.append(_frame_array(frame))
    errors.append(float(command.metrics["position_error"][0].item()))
    speeds.append(
      float(
        torch.norm(
          robot.data.site_lin_vel_w[0, ee_ids].squeeze(0)
        ).item()
      )
    )
    self_collisions.append(
      float(
        ur5e_mdp.r_self_collision(env.unwrapped, SELF_COLLISION_SENSOR, 5.0)[
          0
        ].item()
      )
    )
    ee_positions.append(
      robot.data.site_pos_w[0, ee_ids].squeeze(0).detach().cpu().numpy().copy()
    )
    terms = ur5e_mdp.get_reward_vector(env.unwrapped)[0].detach().cpu()
    returns += terms
    cumulative_returns.append(returns.numpy().copy())

  if not frames:
    raise RuntimeError("no frames captured; create the env with render_mode='rgb_array'")

  steps = len(frames)
  video_path = out_dir / "reach.mp4"
  media.write_video(str(video_path), frames, fps=fps)

  selected = {
    0: "start",
    min(30, steps - 1): "approach",
    min(steps // 2, steps - 1): "mid",
    min(int(0.75 * steps), steps - 1): "near",
    steps - 1: "final",
  }
  frame_paths = []
  for index, label in selected.items():
    path = out_dir / f"frame_{index:03d}_{label}.png"
    media.write_image(str(path), frames[index])
    frame_paths.append(path)

  target = command.target_pos[0].detach().cpu().numpy().copy()
  data = {
    "lambda": list(lam),
    "steps": steps,
    "fps": fps,
    "target": target.tolist(),
    "min_error": float(np.min(errors)),
    "final_error": float(errors[-1]),
    "ee_speed_max": float(np.max(speeds)),
    "ee_speed_p95": float(np.quantile(speeds, 0.95)),
    "collision_steps": int(np.count_nonzero(np.asarray(self_collisions) > 0)),
    "returns": {
      name: float(cumulative_returns[-1][i])
      for i, name in enumerate(("success", "energy", "smooth"))
    },
    "ee_positions": np.stack(ee_positions).tolist(),
    "errors": errors,
    "speeds": speeds,
    "cumulative_returns": np.stack(cumulative_returns).tolist(),
    "frames": [str(path.name) for path in frame_paths],
    "video": video_path.name,
  }
  (out_dir / "rollout.json").write_text(json.dumps(data, indent=2) + "\n")
  return data


def _contact_sheet(frame_paths: list[Path], out_path: Path) -> None:
  images = [Image.open(path).convert("RGB") for path in frame_paths]
  width, height = images[0].size
  label_h = 22
  sheet = Image.new("RGB", (width * len(images), height + label_h), "white")
  draw = ImageDraw.Draw(sheet)
  for i, (path, image) in enumerate(zip(frame_paths, images)):
    sheet.paste(image, (i * width, label_h))
    draw.text((i * width + 6, 4), path.stem.replace("frame_", "t="), fill="black")
  sheet.save(out_path)


def _plot_rollout(data: dict, out_path: Path) -> None:
  errors = np.asarray(data["errors"])
  speeds = np.asarray(data["speeds"])
  returns = np.asarray(data["cumulative_returns"])
  positions = np.asarray(data["ee_positions"])
  target = np.asarray(data["target"])
  t = np.arange(len(errors)) * 0.02

  fig, axes = plt.subplots(2, 3, figsize=(15, 8))
  axes[0, 0].plot(t, errors)
  axes[0, 0].axhline(0.05, ls="--", c="r", alpha=0.6, label="0.05 m gate")
  axes[0, 0].set_title("EE position error")
  axes[0, 0].set_xlabel("time (s)")
  axes[0, 0].set_ylabel("m")
  axes[0, 0].legend()

  axes[0, 1].plot(t, speeds)
  axes[0, 1].axhline(0.43, ls="--", c="r", alpha=0.6, label="0.43 m/s ref")
  axes[0, 1].set_title("EE speed")
  axes[0, 1].set_xlabel("time (s)")
  axes[0, 1].set_ylabel("m/s")
  axes[0, 1].legend()

  for i, name in enumerate(("success", "energy", "smooth")):
    axes[0, 2].plot(t, returns[:, i], label=name)
  axes[0, 2].set_title("Cumulative reward components")
  axes[0, 2].set_xlabel("time (s)")
  axes[0, 2].legend()

  pairs = ((0, 1, "x", "y", "top (xy)"), (0, 2, "x", "z", "front (xz)"), (1, 2, "y", "z", "side (yz)"))
  for ax, (i, j, xlabel, ylabel, title) in zip(axes[1, :], pairs):
    ax.plot(positions[:, i], positions[:, j], label="EE path")
    ax.scatter(positions[0, i], positions[0, j], c="g", marker="o", label="start")
    ax.scatter(positions[-1, i], positions[-1, j], c="b", marker="s", label="end")
    ax.scatter(target[i], target[j], c="r", marker="*", s=160, label="target")
    ax.set_title(title)
    ax.set_xlabel(f"{xlabel} (m)")
    ax.set_ylabel(f"{ylabel} (m)")
    ax.axis("equal")
    ax.legend(fontsize=8)

  fig.suptitle(
    f"λ=({data['lambda'][0]:.2f}, {data['lambda'][1]:.2f}, "
    f"{data['lambda'][2]:.2f}) — min error {data['min_error']:.4f} m, "
    f"p95 speed {data['ee_speed_p95']:.2f} m/s"
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=150)
  plt.close(fig)


def _plot_eval(rows: list[dict], out_path: Path) -> None:
  labels = ["(" + ",".join(f"{x:.2f}" for x in row["lambda"]) + ")" for row in rows]
  x = np.arange(len(rows))
  fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
  axes[0].bar(x, [row["success_rate"] for row in rows])
  axes[0].set_title("Success rate")
  axes[0].set_ylim(0, 1.05)
  axes[0].axhline(1.0, ls="--", c="r", alpha=0.5)

  axes[1].bar(x, [row["min_error_mean"] for row in rows])
  axes[1].set_title("Min position error")
  axes[1].axhline(0.05, ls="--", c="r", alpha=0.6, label="0.05 m gate")
  axes[1].legend()

  width = 0.26
  for i, name in enumerate(("success", "energy", "smooth")):
    values = [row["returns"][name] for row in rows]
    axes[2].bar(x + (i - 1) * width, values, width, label=name)
  axes[2].set_title("Cumulative returns")
  axes[2].legend()
  for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
  fig.tight_layout()
  fig.savefig(out_path, dpi=150)
  plt.close(fig)


def _html(data: dict, rows: list[dict], lam_weight_norm: float, out_path: Path) -> None:
  table_rows = []
  for row in rows:
    lam = "(" + ", ".join(f"{x:.3f}" for x in row["lambda"]) + ")"
    table_rows.append(
      "<tr>"
      f"<td>{lam}</td>"
      f"<td>{row['success_rate']:.3f}</td>"
      f"<td>{row['min_error_mean']:.4f}</td>"
      f"<td>{row['min_error_max']:.4f}</td>"
      f"<td>{row['ee_speed_max']:.3f}</td>"
      f"<td>{row['ee_speed_p95']:.3f}</td>"
      f"<td>{row['self_collision_frac']:.3f}</td>"
      f"<td>{row['returns']['success']:.2f}</td>"
      f"<td>{row['returns']['energy']:.2f}</td>"
      f"<td>{row['returns']['smooth']:.2f}</td>"
      "</tr>"
    )

  sensitivity = (
    "The converted BC actor has zero λ input columns, so every λ row is "
    "identical by construction. This check verifies the pipeline and the "
    "success behaviour, not preference conditioning."
    if lam_weight_norm == 0.0
    else f"λ input-column L1 norm is {lam_weight_norm:.4f}, so the actor can respond to λ."
  )

  html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>UR5e MORL visual check</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 1400px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; }}
  h1 {{ margin-bottom: .2rem; }}
  .muted {{ color: #666; }}
  .callout {{ border-left: 4px solid #d97706; background: #fffbeb; padding: .75rem 1rem; margin: 1rem 0; }}
  video, img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
  th, td {{ border: 1px solid #ddd; padding: .35rem .5rem; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f3f4f6; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 1rem; }}
  code {{ background: #f3f4f6; padding: .1rem .3rem; border-radius: 3px; }}
</style>
</head>
<body>
<h1>UR5e MORL visual check</h1>
<p class="muted">Checkpoint: <code>{out_path.parent.name}</code> · λ=({data['lambda'][0]:.2f}, {data['lambda'][1]:.2f}, {data['lambda'][2]:.2f}) · {data['steps']} steps at 50 Hz</p>

<div class="callout">{sensitivity}</div>

<h2>Live rollout video</h2>
<video controls autoplay loop muted src="{data['video']}"></video>

<h2>Rollout metrics</h2>
<div class="grid">
  <img src="rollout_metrics.png" alt="rollout metrics">
  <img src="eval_summary.png" alt="fixed-preference evaluation">
</div>

<h2>Contact sheet</h2>
<img src="contact_sheet.png" alt="contact sheet">

<h2>Fixed-preference evaluation</h2>
<p class="muted">Full 300-step episodes, fixed target, 4 envs. The success gate is latched episode success plus minimum position error &lt; 0.05 m.</p>
<table>
<thead><tr>
  <th>λ</th><th>success</th><th>min err mean</th><th>min err max</th>
  <th>EE v max</th><th>EE v p95</th><th>collision</th>
  <th>R success</th><th>R energy</th><th>R smooth</th>
</tr></thead>
<tbody>
{''.join(table_rows)}
</tbody>
</table>

<h2>Reproduce</h2>
<pre><code>cd sim/ur5e_mjlab
PYTHONPATH=. uv run --with mjlab python visualize_morl.py \\
  --checkpoint {data.get('checkpoint', '<checkpoint>')} \\
  --lambda {data['lambda'][0]} {data['lambda'][1]} {data['lambda'][2]} \\
  --out-dir {out_path.parent}</code></pre>
</body>
</html>
"""
  out_path.write_text(html)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--lambda", dest="lam", nargs=3, type=float, default=[1.0, 0.0, 0.0])
  ap.add_argument("--steps", type=int, default=300)
  ap.add_argument("--fps", type=int, default=50)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--out-dir", type=Path, default=Path("/tmp/opencode/morl_visuals"))
  ap.add_argument("--eval-num-envs", type=int, default=4)
  ap.add_argument("--eval-lambdas", nargs="+", action="append", type=float, default=None)
  ap.add_argument("--no-eval", action="store_true")
  ap.add_argument("--random-target", action="store_true")
  ap.add_argument(
    "--action-rate-limit",
    type=float,
    default=None,
    metavar="RAD_S",
    help="Cap the applied joint-target speed in rad/s (None = unlimited).",
  )
  ap.add_argument(
    "--success-mode",
    choices=("ever", "final", "dwell"),
    default="final",
  )
  ap.add_argument("--success-dwell-steps", type=int, default=20)
  args = ap.parse_args()

  lam = tuple(args.lam)
  args.out_dir.mkdir(parents=True, exist_ok=True)
  if args.eval_lambdas is not None:
    eval_lambdas = [tuple(row) for row in args.eval_lambdas]
    if any(len(row) != 3 for row in eval_lambdas):
      ap.error("--eval-lambdas needs three values per occurrence")
  else:
    eval_lambdas = list(DEFAULT_LAMBDAS)

  fixed_target = not args.random_target
  env = ManagerBasedRlEnv(
    cfg=make_morl_env_cfg(
      1,
      play=True,
      preference=True,
      fixed_lambda=lam,
      fixed_target=fixed_target,
      action_rate_limit_rad_s=args.action_rate_limit,
      success_mode=args.success_mode,
      success_dwell_steps=args.success_dwell_steps,
    ),
    device=args.device,
    render_mode="rgb_array",
  )
  env.seed(42)
  vec = MoVecEnvWrapper(env)
  actor = _load_actor(vec, args.checkpoint, lam, args.out_dir, args.device)
  weight_norm = _lambda_weight_norm(actor)

  video_data = _record_video(vec, actor, lam, args.steps, args.fps, args.out_dir)
  video_data["checkpoint"] = str(args.checkpoint)
  (args.out_dir / "rollout.json").write_text(json.dumps(video_data, indent=2) + "\n")
  _contact_sheet(
    [args.out_dir / name for name in video_data["frames"]],
    args.out_dir / "contact_sheet.png",
  )
  _plot_rollout(video_data, args.out_dir / "rollout_metrics.png")
  vec.close()

  rows: list[dict] = []
  if not args.no_eval:
    eval_env = ManagerBasedRlEnv(
      cfg=make_morl_env_cfg(
        args.eval_num_envs,
        play=True,
        preference=True,
        fixed_target=fixed_target,
        action_rate_limit_rad_s=args.action_rate_limit,
        success_mode=args.success_mode,
        success_dwell_steps=args.success_dwell_steps,
      ),
      device=args.device,
    )
    eval_env.seed(42)
    eval_vec = MoVecEnvWrapper(eval_env)
    eval_actor = _load_actor(
      eval_vec, args.checkpoint, eval_lambdas[0], args.out_dir / "eval", args.device
    )
    for eval_lam in eval_lambdas:
      rows.append(_evaluate(eval_vec, eval_actor, eval_env, eval_lam, 300, args.device))
    eval_vec.close()

  if rows:
    (args.out_dir / "eval_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    _plot_eval(rows, args.out_dir / "eval_summary.png")
  else:
    # Keep the HTML valid when evaluation is skipped.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 2))
    FigureCanvasAgg(fig)
    fig.text(0.5, 0.5, "Evaluation skipped (--no-eval)", ha="center", va="center")
    fig.savefig(args.out_dir / "eval_summary.png", dpi=150)

  _html(video_data, rows, weight_norm, args.out_dir / "index.html")

  print(f"Wrote {args.out_dir / 'index.html'}")
  print(f"Video: {args.out_dir / 'reach.mp4'}")
  print(f"λ input-column L1 norm: {weight_norm:.6f}")
  for row in rows:
    print(
      f"λ={tuple(round(x, 3) for x in row['lambda'])} "
      f"success={row['success_rate']:.3f} "
      f"min_err={row['min_error_mean']:.4f} m "
      f"p95_speed={row['ee_speed_p95']:.3f} m/s"
    )


if __name__ == "__main__":
  main()
