# State

> **This file is a snapshot, not a log.** Rewrite it when the state changes; never append.
> Move superseded detail into `docs/RECORD.md` or `docs/FALSIFIED.md`.
> Last rewritten: 2026-12-07.

## What is proven

- **Env.** mjlab UR5e reaching MOMDP: 3 reward terms (success / effort / smooth), vector-reward
  helper with `sum(vector) == reward_buf`, action-rate limiter, self-collision sensor, viewers.
- **Single-objective gates.** Success, effort, and smoothness gates all passed (RECORD §4–§6).
- **MORL plumbing.** Steps 1–5 done (RECORD §27.1–§27.9): `MoVecEnvWrapper`, vector GAE,
  multi-head storage/PPO, preference command + λ injection (24→27), PCGrad, per-head
  explained-variance logging, `evaluate_morl.py` / `visualize_morl.py`.
- **Success baseline (the number that matters).** IK-oracle BC, `0.6 rad/s` cap, 16 envs × 300
  steps, seeds 42–46: final error **0.0186 m**, final/dwell success **0.9625**, EE p95
  **0.39 m/s** (rig bound `0.43`), zero self-collisions. The 3/80 misses are far targets that
  time out under the cap. Do not claim 100%.
- **E2 objectives are valid.** Force-squared effort proxy, measured joint acceleration; oracle BC
  is `success=1.000` at 128 paired episodes. E1 numbers are superseded — see `FALSIFIED.md`.
- **Metric accounting audited (2026-12-07).** Training and evaluation both sum the same weighted
  vector; returns are negative costs so higher is better; `R_energy` is the effort proxy, not
  mechanical work. Protocol confirmed: 128 episodes = 8 held-out seeds × 16 envs from one training
  run, paired by `(seed, env)`, bootstrap averages within training seed first.
- **Tests.** `45 passed` (last recorded 2026-12-07).

## What is falsified — do not retry on CPU

See [`FALSIFIED.md`](FALSIFIED.md) for evidence and the pre-registered criterion each one failed.
Short version: E1 objective set, `RAD=0.006` residual bound, gate-aligned success penalty, and
**λ ordering of the effort/smoothness axes is not established at `n=3`** (v3's λ-specific increments
`+0.55` / `−11.6` sit inside the `0.74` / `13.12` noise bands). Not established is weaker than
falsified: the matched-iteration pairs move in the λ direction, and three training seeds cannot
separate an effect from seed variance. **CPU residual finetuning is closed by pre-registered rule**,
not by preference. No hypervolume exists and none may be derived from any run so far.

## What is blocked

- **No CUDA device in this environment.** The plan's route requires 1024–2048 envs; CPU runs are
  8 envs × 24 steps ≈ 192 transitions/iter, which is sample starvation.
- Not started, in plan order: interior-λ / Pareto front, hypervolume + baselines, CMDP safety,
  DP3 vision, real-robot transfer.

## Next action

**Two CPU diagnostics before any GPU decision. No new PPO training.**

1. **Matched-iteration λ contrast** (`matched_lambda_contrast.py`, existing checkpoints only).
   Pass: interior beats control on effort by `> 0.74` with success within `0.02` and both `≥ 0.90`.
   Diagnostic, not definitive — repeated episodes are not independent training seeds.
2. **Scripted IK posture census** (`ik_posture_census.py`). Does the redundant arm admit feasible
   postures for the same target with meaningfully different effort? Pass: effort spread across
   feasible postures exceeds the `0.74` noise band and yields a non-dominated pair.

Decision table: both pass → GPU-scale preference training is justified; contrast fails → investigate
preference conditioning; census fails → revisit task/objective design before scaling. A failed CPU
experiment is not a reason to buy a GPU, and a passing diagnostic is not proof GPU training works.

## Housekeeping before the next run

- Site claim prose and the docs corrections ship together; `site/**` deploys on push.
- Untracked in the tree: `.shots/`, `docs/site-presentation-prompt-2026-12-07.md`,
  `docs/site-reorg-review-prompt-2026-12-07.md`. Commit or delete before an experiment.

## How to verify this state

```bash
cd sim/ur5e_mjlab
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests -q
uv run --with mjlab python smoke_test_env.py --device cpu
```

## Where to look next

[`INDEX.md`](INDEX.md) routes any question to the file and section that answers it.
