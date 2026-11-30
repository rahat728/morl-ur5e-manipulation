"""Smoke test for the UR5e reaching env. Run from sim/ur5e_mjlab/:

    uv run --with mjlab python smoke_test_env.py                 # GPU
    uv run --with mjlab python smoke_test_env.py --device cpu    # if GPU is busy

Checks (each prints PASS/FAIL):
  1. env builds and resets
  2. reward terms are exactly [success, energy, smooth]
  3. get_reward_vector(env) has shape [num_envs, 3] and is finite
  4. vector.sum(-1) == env.reward_buf   (the multi-head critic gets the same
     reward the scalar path would have seen)
  5. hold-home actions give ~0 smooth/energy penalty; random actions do not
Then prints per-component statistics so reward scales can be judged.
"""

from __future__ import annotations

import argparse

import torch

from mjlab.envs import ManagerBasedRlEnv

from mdp import get_reward_vector
from reaching_env_cfg import COMMAND_NAME, make_ur5e_reaching_env_cfg

FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
  print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
  if not ok:
    FAILED.append(name)


def stats(label: str, vec: torch.Tensor, names: list[str]) -> None:
  print(f"\n{label}: per-component reward over all envs/steps")
  print(f"  {'term':<10}{'mean':>12}{'min':>12}{'max':>12}")
  for i, n in enumerate(names):
    c = vec[..., i]
    print(f"  {n:<10}{c.mean().item():>12.4e}{c.min().item():>12.4e}{c.max().item():>12.4e}")


def rollout(env: ManagerBasedRlEnv, steps: int, random: bool) -> tuple[torch.Tensor, float]:
  adim = env.action_manager.total_action_dim
  vecs, max_gap = [], 0.0
  for _ in range(steps):
    act = (
      torch.randn(env.num_envs, adim, device=env.device)
      if random
      else torch.zeros(env.num_envs, adim, device=env.device)
    )
    _, rew, _, _, _ = env.step(act)
    v = get_reward_vector(env)
    max_gap = max(max_gap, (v.sum(-1) - rew).abs().max().item())
    vecs.append(v.clone())
  return torch.stack(vecs), max_gap


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--num-envs", type=int, default=8)
  ap.add_argument("--steps", type=int, default=100)
  args = ap.parse_args()

  env = ManagerBasedRlEnv(cfg=make_ur5e_reaching_env_cfg(args.num_envs), device=args.device)
  obs, _ = env.reset()
  check("env builds and resets", True)

  names = list(env.reward_manager.active_terms)
  check("terms == [success, energy, smooth]", names == ["success", "energy", "smooth"], str(names))

  print("\nobservation groups:")
  for k, v in obs.items():
    print(f"  {k}: {tuple(v.shape) if hasattr(v, 'shape') else type(v)}")

  cmd = env.command_manager.get_term(COMMAND_NAME)
  err0 = cmd.metrics["position_error"]
  print(f"\nstart-of-episode EE->target distance: mean {err0.mean():.3f} m "
        f"(expected ~0.76; r_success with std=0.5 should be ~0.1 here)")

  hold, gap_hold = rollout(env, args.steps, random=False)
  check("vector shape [steps, num_envs, 3]", tuple(hold.shape) == (args.steps, args.num_envs, 3), str(tuple(hold.shape)))
  check("rewards finite", bool(torch.isfinite(hold).all()))
  check("vector.sum(-1) == reward_buf", gap_hold < 1e-5, f"max gap {gap_hold:.2e}")
  stats("HOLD-HOME (zero actions)", hold, names)

  rand, gap_rand = rollout(env, args.steps, random=True)
  check("random-action vector.sum(-1) == reward_buf", gap_rand < 1e-5, f"max gap {gap_rand:.2e}")
  check("random actions are penalised more than holding home (energy & smooth)",
        bool((rand[..., 1].mean() < hold[..., 1].mean()) and (rand[..., 2].mean() < hold[..., 2].mean())))
  stats("RANDOM ACTIONS", rand, names)

  print("\n" + ("ALL CHECKS PASSED" if not FAILED else f"FAILED: {FAILED}"))
  raise SystemExit(1 if FAILED else 0)


if __name__ == "__main__":
  main()
