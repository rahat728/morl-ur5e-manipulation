# State

> **This file is a snapshot, not a log.** Rewrite it when the state changes; never append.
> Move superseded detail into `docs/RECORD.md` or `docs/FALSIFIED.md`.
> Last rewritten: 2026-12-08.

## What is proven

- **Env.** mjlab UR5e reaching MOMDP: 3 reward terms (success / effort / smooth), vector-reward
  helper with `sum(vector) == reward_buf`, action-rate limiter, self-collision sensor, viewers.
- **Single-objective gates.** Success, effort, and smoothness gates all passed (RECORD §4–§6).
- **MORL plumbing.** Steps 1–5 done (RECORD §27.1–§27.9): `MoVecEnvWrapper`, vector GAE,
  multi-head storage/PPO, preference command + λ injection (24→27), PCGrad, per-head
  explained-variance logging, `evaluate_morl.py` / `visualize_morl.py`.
- **Success baseline (the number that matters).** IK-oracle BC, `0.6 rad/s` cap, 16 envs × 300
  steps, seeds 42–46: final error **0.0186 m**, final/dwell success **0.9625**, EE p95
  **0.39 m/s** (rig bound `0.43`), zero self-collisions. Do not claim 100%.
- **E2 objectives are valid.** Force-squared effort proxy, measured joint acceleration; oracle BC
  is `success=1.000` at 128 paired episodes. E1 numbers are superseded.
- **The arm has a real effort/smoothness trade-off** (posture census, 2026-12-08, RECORD §27.24).
  Four targets, six feasible postures each, all at 5–9 mm final error and success `1.00`: effort
  spreads `55–122` units against the `0.74` band, `11–14` non-dominated pairs per target. The task
  is not the reason CPU MORL failed.
- **Metric accounting audited (2026-12-07).** Training and evaluation sum the same weighted vector;
  returns are negative costs so higher is better; `R_energy` is the effort proxy. Protocol: 128
  episodes = 8 held-out seeds × 16 envs from one training run, paired by `(seed, env)`; the
  bootstrap averages within training seed first.
- **Tests.** `45 passed` (last recorded 2026-12-07).

## What is falsified — do not retry on CPU

See [`FALSIFIED.md`](FALSIFIED.md) for the pre-registered criterion each one failed. Short version:
E1 objective set, `RAD=0.006` residual bound, gate-aligned success penalty. **λ ordering of the
effort/smoothness axes is not established** (v3 λ-specific increments `+0.55` / `−11.6` inside the
`0.74` / `13.12` bands). Do not retry a same-iteration contrast either: at iteration 50 the
control is still at `0.695` success, so that pair measures competence, not preference (§27.24).
**CPU residual finetuning is closed by pre-registered rule.** No hypervolume exists.

## What is blocked

- **No CUDA device in this environment.** The plan's route requires 1024–2048 envs; CPU runs are
  8 envs × 24 steps ≈ 192 transitions/iter, which is sample starvation.
- **Disk.** Root is effectively full (~120 MB free); the only large reclaimable item is
  `~/.cache/uv` (≈ 6.8 GB, regenerable but re-downloaded on next use).
- Not started, in plan order: interior-λ / Pareto front, hypervolume + baselines, CMDP safety,
  DP3 vision, real-robot transfer.

## Next action

**One CPU experiment remains worth running: a success-matched λ contrast.** Pick the control
checkpoint whose validation success is closest to the interior arm's (`~0.96`), evaluate both on
H50–H57, and report the training-iteration gap as a confound. Criterion: interior effort gain
`> 0.74` with `|Δsuccess| <= 0.02`, and the age gap stated. If no control checkpoint reaches `0.90`
before collapse, the honest conclusion is that this recipe cannot produce a competence-matched
contrast — which is itself the reason to change the recipe, not to buy a GPU.

Decision state: census **passes**, λ steering **unestablished**. GPU-scale preference training is
not yet justified; a passing diagnostic is not proof that scale fixes the collapse.

## Housekeeping

- Raw JSONs for both diagnostics: `/home/rahat/log/rsl_rl/ur5e_eval/2026-12-08/`.
- Untracked: `.shots/`, `docs/site-presentation-prompt-2026-12-07.md`,
  `docs/site-reorg-review-prompt-2026-12-07.md`.
- `uv run --with mjlab` re-resolves to a newer torch and fails on a full disk; pin
  `--with torch==2.14.1` to reuse the cached environment.

## How to verify this state

```bash
cd sim/ur5e_mjlab
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests -q
PYTHONPATH=. uv run --with mjlab --with torch==2.14.1 python ik_posture_census.py --targets 4
```

## Where to look next

[`INDEX.md`](INDEX.md) routes any question to the file and section that answers it.
