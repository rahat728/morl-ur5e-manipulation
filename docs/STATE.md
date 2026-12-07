# State

> **This file is a snapshot, not a log.** Rewrite it when the state changes; never append.
> Move superseded detail into `docs/RECORD.md` or `docs/FALSIFIED.md`.
> Last rewritten: 2026-12-07.

## What is proven

- **Env.** mjlab UR5e reaching MOMDP: 3 reward terms (success / energy / smooth), vector-reward
  helper with `sum(vector) == reward_buf`, action-rate limiter, self-collision sensor, viewers.
- **Single-objective gates.** Success, energy, and smooth gates all passed (RECORD §4–§6).
- **MORL plumbing.** Steps 1–5 done (RECORD §27.1–§27.9): `MoVecEnvWrapper`, vector GAE,
  multi-head storage/PPO, preference command + λ injection (24→27), PCGrad, per-head
  explained-variance logging, `evaluate_morl.py` / `visualize_morl.py`.
- **Success baseline (the number that matters).** IK-oracle BC, `0.6 rad/s` cap, 16 envs × 300
  steps, seeds 42–46: final error **0.0186 m**, final/dwell success **0.9625**, EE p95
  **0.39 m/s** (rig bound `0.43`), zero self-collisions. The 3/80 misses are far targets that
  time out under the cap. Do not claim 100%.
- **E2 objectives are valid.** Force-squared energy, joint-acceleration smoothness; oracle BC is
  `success=1.000` at 128 paired episodes. E1 numbers are superseded — see `FALSIFIED.md`.
- **Tests.** `45 passed` (last recorded 2026-12-07).

## What is falsified — do not retry on CPU

See [`FALSIFIED.md`](FALSIFIED.md) for evidence and the pre-registered criterion each one failed.
Short version: E1 objective set, `RAD=0.006` residual bound, gate-aligned success penalty, and
λ ordering of the energy/smooth axes. **CPU residual finetuning is closed by pre-registered rule**,
not by preference. No hypervolume exists and none may be derived from any run so far.

## What is blocked

- **No CUDA device in this environment.** The plan's route requires 1024–2048 envs; CPU runs are
  8 envs × 24 steps ≈ 192 transitions/iter, which is sample starvation. Blaming the reward
  before fixing this is a known failure mode (RECORD §24).
- Not started, in plan order: interior-λ / Pareto front, hypervolume + baselines, CMDP safety,
  DP3 vision, real-robot transfer.

## Next action

**Decide the compute route — this is the only open decision.**

1. **GPU route (plan's primary).** Secure a GPU, then run the M2 W3/W4 contract verbatim:
   [`RECORD §26.7`](RECORD.md). Pass criteria there include per-head `ev > 0.8`,
   `λ=(1,0,0)` success `≥ 0.95` from BC init, and `HV(multihead+PCGrad) ≥ HV(scalarized)`.
2. **CPU-only route.** Re-scope: drop the Pareto-front claim, publish plumbing + gates +
   negative results. Do not restart λ grid sweeps — they are already falsified at this scale.
3. **Staged curriculum** (success head first, then unfreeze energy/smooth) is CPU-viable but
   **not yet pre-registered**; write the pre-registration before running it.

## Housekeeping before the next run

- Uncommitted `site/` edits (Tailwind restyle) and untracked `.claude/`,
  `docs/site-presentation-prompt-2026-12-07.md` are in the tree. Commit or stash before
  starting an experiment so the run's diff is clean.
- The docs re-tiering (STATE / INDEX / FALSIFIED / RECORD) and the removal of the committed
  `docs/site/` build are staged but **not committed**. Verify and commit as one change:
  `git diff --stat`, then `git commit -m "Split working docs from the record; drop committed site build"`.

## How to verify this state

```bash
cd sim/ur5e_mjlab
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests -q
uv run --with mjlab python smoke_test_env.py --device cpu
```

## Where to look next

[`INDEX.md`](INDEX.md) routes any question to the file and section that answers it.
