"""Live 3D view of the UR5e reaching policy in the viser web viewer.

Unlike TensorBoard curves, this shows the actual robot moving toward a green
target sphere. It loads a checkpoint from the success-only run and exposes a
checkpoint selector in the viewer GUI, so you can watch later checkpoints as
training continues.

Run from sim/ur5e_mjlab/:

    uv run --with mjlab python view_policy.py \
        --checkpoint-dir /home/rahat/log/rsl_rl/ur5e_success_only/<run>

Then open http://localhost:8080 in your browser.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import viser
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import (
  MjlabOnPolicyRunner,
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
  RslRlVecEnvWrapper,
)
from mjlab.viewer import ViserPlayViewer
from mjlab.viewer.viser.viewer import CheckpointManager, format_time_ago

from reaching_env_cfg import COMMAND_NAME, make_ur5e_reaching_env_cfg


def latest_checkpoint(ckpt_dir: Path) -> Path:
  ckpts = sorted(
    ckpt_dir.glob("model_*.pt"),
    key=lambda p: int(p.stem.split("_")[1]) if p.stem.split("_")[-1].isdigit() else 0,
  )
  if not ckpts:
    raise FileNotFoundError(f"No model_*.pt checkpoints in {ckpt_dir}")
  return ckpts[-1]


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint-dir", type=Path, required=True)
  ap.add_argument("--checkpoint", type=Path, default=None)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--port", type=int, default=8080)
  ap.add_argument("--random-target", action="store_true",
                  help="Resample a new target each episode instead of one fixed target.")
  ap.add_argument("--action-rate-limit", type=float, default=None, metavar="RAD_S",
                  help="Cap the applied joint-target speed in rad/s (None = unlimited).")
  ap.add_argument("--success-mode", choices=("ever", "final", "dwell"),
                  default="final")
  ap.add_argument("--success-dwell-steps", type=int, default=20)
  args = ap.parse_args()

  ckpt_dir = args.checkpoint_dir.resolve()
  ckpt = (args.checkpoint or latest_checkpoint(ckpt_dir)).resolve()
  print(f"Loading checkpoint: {ckpt}", flush=True)

  # Same config as the validated success-only gate, but one env and no
  # observation noise for a clean, repeatable visual.
  cfg = make_ur5e_reaching_env_cfg(
    num_envs=1,
    play=True,
    action_rate_limit_rad_s=args.action_rate_limit,
    success_mode=args.success_mode,
    success_dwell_steps=args.success_dwell_steps,
  )
  cfg.scale_rewards_by_dt = False
  cfg.rewards = {"success": cfg.rewards["success"]}
  cfg.rewards["success"].params["std_fine"] = 0.1
  cfg.rewards["success"].params["distance_weight"] = 0.1
  # One fixed green ball is easier to follow; use --random-target for variety.
  if not args.random_target:
    command = cfg.commands[COMMAND_NAME]
    command.difficulty = "fixed"
    command.fixed_target = (0.4, 0.0, 0.3)

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env = RslRlVecEnvWrapper(env)

  # Reuse the exact agent config from training so the actor weights load.
  agent = RslRlOnPolicyRunnerCfg(
    seed=42,
    num_steps_per_env=24,
    max_iterations=300,
    save_interval=50,
    experiment_name="ur5e_success_only",
    run_name=args.device,
    logger="tensorboard",
    upload_model=False,
    actor=RslRlModelCfg(
      hidden_dims=(128, 128),
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.3,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(hidden_dims=(128, 128)),
    algorithm=RslRlPpoAlgorithmCfg(
      learning_rate=3e-4,
      num_learning_epochs=5,
      num_mini_batches=4,
      gamma=0.99,
      lam=0.95,
      entropy_coef=0.001,
    ),
  )

  runner = MjlabOnPolicyRunner(env, asdict(agent), str(ckpt_dir), args.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  # GUI selector lets you hot-swap checkpoints while training is still running.
  def reload_policy(path: str):
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location=args.device)
    return runner.get_inference_policy(device=args.device)

  def fetch_available():
    import time

    now = time.time()
    entries = []
    for f in ckpt_dir.glob("model_*.pt"):
      try:
        step = int(f.stem.split("_")[1])
      except (IndexError, ValueError):
        step = 0
      entries.append((f.name, format_time_ago(int(now - f.stat().st_mtime)), step))
    entries.sort(key=lambda e: e[2])
    return [(name, ago) for name, ago, _ in entries]

  loaded_name = [ckpt.name]

  def load_named(name: str):
    policy = reload_policy(str(ckpt_dir / name))
    loaded_name[0] = name
    return policy

  def load_latest() -> None:
    newest = latest_checkpoint(ckpt_dir)
    load_named(newest.name)
    ckpt_manager.current_name = newest.name
    print(f"Switched viewer to {newest.name}", flush=True)

  ckpt_manager = CheckpointManager(
    current_name=ckpt.name,
    fetch_available=fetch_available,
    load_checkpoint=load_named,
  )

  server = viser.ViserServer(port=args.port, label="ur5e-reaching")

  load_latest_button = server.gui.add_button("Load latest checkpoint")
  load_latest_button.on_click(lambda _: load_latest())

  print(f"Open http://localhost:{args.port} in your browser.", flush=True)
  viewer = ViserPlayViewer(env, policy, viser_server=server, checkpoint_manager=ckpt_manager)

  # The built-in "Faster" button is a button group: clicking it twice does not
  # fire twice. Add a real slider so speed can be set directly, defaulting to 4x.
  speed_slider = server.gui.add_slider(
    "Playback speed",
    min=0,
    max=8,
    step=1,
    initial_value=7,  # index 7 == 4.0x in BaseViewer.SPEED_MULTIPLIERS
  )

  @speed_slider.on_update
  def _on_speed(event) -> None:
    idx = int(event.target.value)
    viewer._speed_index = idx
    viewer._time_multiplier = viewer.SPEED_MULTIPLIERS[idx]

  viewer.run()
  env.close()


if __name__ == "__main__":
  main()
