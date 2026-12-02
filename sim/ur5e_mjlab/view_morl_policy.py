"""Live 3D view of a λ-conditioned MORL checkpoint in the viser viewer.

This is the visual counterpart to `evaluate_morl.py`: it shows the actual
UR5e moving toward the green target sphere while the actor receives λ as its
last three observation dims. The GUI buttons switch λ without reloading the
checkpoint, so a conditioned policy can be inspected at vertices and in the
simplex interior.

Run from `sim/ur5e_mjlab/`:

    uv run --with mjlab python view_morl_policy.py \
        --checkpoint ~/log/rsl_rl/ur5e_bc/random_target_large/model_0_lambda.pt

Then open http://localhost:8080 in your browser.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import viser
from mjlab.envs import ManagerBasedRlEnv
from mjlab.viewer import ViserPlayViewer
from tensordict import TensorDict

from morl import (
  MoVecEnvWrapper,
  make_morl_env_cfg,
  make_morl_runner,
  make_morl_runner_cfg,
)
from reaching_env_cfg import PREFERENCE_COMMAND_NAME

PRESETS: tuple[tuple[str, tuple[float, float, float]], ...] = (
  ("λ success (1,0,0)", (1.0, 0.0, 0.0)),
  ("λ energy (0,1,0)", (0.0, 1.0, 0.0)),
  ("λ smooth (0,0,1)", (0.0, 0.0, 1.0)),
  ("λ uniform", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
)


def _status_text(lam: tuple[float, float, float], weight_norm: float) -> str:
  note = (
    "**Note:** this checkpoint is the converted BC actor. Its λ input columns "
    "are zero, so switching λ will not change the motion. This viewer confirms "
    "the observation/action pipeline, not preference conditioning."
    if weight_norm == 0.0
    else f"λ input-column L1 norm: `{weight_norm:.4f}` (actor can respond to λ)."
  )
  return (
    f"**Current λ:** `({lam[0]:.3f}, {lam[1]:.3f}, {lam[2]:.3f})`\n\n"
    f"{note}"
  )


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--lambda", dest="lam", nargs=3, type=float, default=[1.0, 0.0, 0.0])
  ap.add_argument("--port", type=int, default=8080)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--random-target", action="store_true",
                  help="Resample the target each episode instead of one fixed target.")
  ap.add_argument("--action-rate-limit", type=float, default=None, metavar="RAD_S",
                  help="Cap the applied joint-target speed in rad/s (None = unlimited).")
  ap.add_argument("--success-mode", choices=("ever", "final", "dwell"),
                  default="final")
  ap.add_argument("--success-dwell-steps", type=int, default=20)
  args = ap.parse_args()

  ckpt = args.checkpoint.resolve()
  print(f"Loading checkpoint: {ckpt}", flush=True)

  env = MoVecEnvWrapper(
    ManagerBasedRlEnv(
      cfg=make_morl_env_cfg(
        1,
        play=True,
        preference=True,
        fixed_lambda=tuple(args.lam),
        fixed_target=not args.random_target,
        action_rate_limit_rad_s=args.action_rate_limit,
        success_mode=args.success_mode,
        success_dwell_steps=args.success_dwell_steps,
      ),
      device=args.device,
      render_mode=None,
    )
  )
  env.seed(42)

  runner_cfg = make_morl_runner_cfg(
    seed=42,
    steps_per_env=24,
    iterations=1,
    init_std=0.05,
    entropy_coef=0.001,
    experiment_name="ur5e_morl_view",
  )
  log_dir = Path("/tmp/opencode/morl_view")
  log_dir.mkdir(parents=True, exist_ok=True)
  runner = make_morl_runner(
    env, runner_cfg, log_dir, args.device,
    reward_weights=args.lam, use_preferences=True,
  )
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=args.device)
  actor = runner.alg._raw_actor
  actor.eval()
  first_linear = next(m for m in actor.modules() if isinstance(m, torch.nn.Linear))
  lambda_weight_norm = float(first_linear.weight[:, -3:].abs().sum().item())

  def policy(obs: TensorDict) -> torch.Tensor:
    return actor(TensorDict({"actor": obs["actor"]}, batch_size=[env.num_envs])).detach()

  preference = env.unwrapped.command_manager.get_term(PREFERENCE_COMMAND_NAME)

  server = viser.ViserServer(port=args.port, label="ur5e-morl")
  status = server.gui.add_markdown(_status_text(args.lam, lambda_weight_norm))
  for label, lam in PRESETS:
    button = server.gui.add_button(label)

    @button.on_click
    def _on_click(_, value=lam, name=label) -> None:
      preference.set_fixed_lambda(value)
      status.content = _status_text(value, lambda_weight_norm)
      print(f"Switched λ to {name}", flush=True)

  speed_slider = server.gui.add_slider(
    "Playback speed", min=0, max=8, step=1, initial_value=7
  )

  @speed_slider.on_update
  def _on_speed(event) -> None:
    viewer._speed_index = int(event.target.value)
    viewer._time_multiplier = viewer.SPEED_MULTIPLIERS[viewer._speed_index]

  print(f"Open http://localhost:{args.port} in your browser.", flush=True)
  viewer = ViserPlayViewer(env, policy, viser_server=server)
  viewer.run()
  env.close()


if __name__ == "__main__":
  main()
