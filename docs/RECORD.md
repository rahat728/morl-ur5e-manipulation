# Vision-Guided MORL for UR5e Manipulation

4-month fast-track: DP3 point-cloud encoder → multi-head MO critic (GCR-PPO-style) → preference-conditioned diffusion policy → UR5e, CMDP safety.

This README records **what has been built so far, how it works, what was measured, and what is deliberately still deferred**.

**Companion site (visual record):** <https://rahat728.github.io/morl-ur5e-manipulation/> — the
same results as a public, data-generated site: task, pipeline, timeline, the four
falsifications, rollout clips and the evidence tables. Source in `site/`, built and deployed by
CI on push (no committed build); regenerate the data with `python3 site/scripts/build_data.py`.

---

## 1. Current status

| Stage | Status |
| --- | --- |
| 4-month plan (`docs/4-month-plan.md`) | Added (user-provided, paper-validated; committed on request) |
| Design spec (`docs/momdp_spec.md`) | Done |
| Vendored GCR-PPO implementation (`algorithms/rsl_rl_gcr_ppo/`) | Done, **not yet wired into mjlab** |
| UR5e entity / MJCF / viewers in mjlab | Done |
| Reaching MOMDP env with 3 reward terms + vector-reward helper | Done |
| Single-objective **success** learnability gate | **Passed** (IK → BC baseline) |
| Single-objective **energy** learnability gate | Passed (expected near-still optimum) |
| Single-objective **smooth** learnability gate | Passed after reward rescaling |
| MORL plumbing: `MoVecEnvWrapper` + vector GAE helpers + tests | **Step 1 done** (4 tests pass) |
| Multi-head storage/PPO + fixed reward scales + training entry point | **Step 2 done** (7 tests pass) |
| Preference command + λ conditioning + BC converter | **Step 3 done** (12 tests pass) |
| Multi-head GCR-PPO with PCGrad + per-head TensorBoard logging | **Step 4 done** (16 tests pass) |
| Fixed-λ evaluation + EE-speed logging + visual check (`evaluate_morl.py`, `visualize_morl.py`) | **Step 5 done** (MP4/HTML report + live viewer) |
| Stricter success gate + joint-target rate limiter (pre-MORL fixes) | **Done** (24 tests pass; `0.6 rad/s` cap selected) |
| Regenerated capped BC baseline + objective correlation | **Done** (`0.9625` final/dwell success, `0.0186 m`) |
| Fixed-λ vertex sweep (CPU, 200 iterations × 4 vertices) | **Done, preliminary** (25 tests pass; BC-anchor needed; front degenerate) |
| External review + adaptive-LR diagnosis + BC speed sweep | **Done** (`bb646d3`; fixed schedule preserves success; 29 tests pass) |
| Objective redesign (force-squared energy, action-rate smooth) | **Done** (independence gate passed per-step; §27.13) |
| IK-oracle BC baselines under E1 objectives (128 paired episodes) | **Done** (success `1.000`; policy-level energy/smooth trade-off; §27.14) |
| Hypervolume grid / baselines; safety (CMDP) | Next (interior-λ E1 runs first; HV only after controlled λ sweep) |
| CMDP safety constraints | Deferred (Month 3) |
| Vision / DP3 point-cloud policy | Deferred (after MORL baseline) |

Git history:

```text
435badb  Add CLI, tensor-shape, lifecycle, and GCR-PPO integration detail to README
29669bc  Expand README with deep implementation and reproduction details
a52bfab  Rewrite README with detailed implementation and results log
e39387e  Validate energy/smooth gates and fix reward-vector scaling
4f020cc  Add UR5e single-objective reaching gate
5dc470d  Add UR5e reaching env: ReachingCommand, observations, MO reward-vector helper, smoke test
606c32d  Add UR5e mjlab entity, viewers, joint-motion script and mesh assets
9eb41f9  Add UR5e MOMDP reward terms (success/energy/smooth), matching mjlab conventions
0bf63db  Add MOMDP spec: objectives, reward formulas, preference space, CMDP bounds
74f395e  Vendor rsl_rl from GCR-PPO (BSD-3-Clause, attribution preserved)
e8b3c50  Initial repo structure: calibration, configs, gitignore
```

Working tree is clean. Logs and checkpoints live under `/home/rahat/log/rsl_rl/` and are gitignored.

---

## 2. Repo structure

```text
algorithms/rsl_rl_gcr_ppo/   Vendored GCR-PPO (multi-head critic, vector returns) — for MORL stage
docs/
  momdp_spec.md              Objectives, preference simplex Ω, CMDP bounds, implementation notes
  4-month-plan.md            User-provided paper-validated 4-month schedule (Part A validation + Part B phases)
sim/ur5e_mjlab/              All current simulation/training/eval code
  reaching_env_cfg.py        ManagerBasedRlEnvCfg for the reaching task
  ur5e_constants.py          UR5e entity config
  assets/.../ur5e.xml        UR5e MJCF (joint limits tuned)
  mdp/
    commands.py              ReachingCommand / target geometry / success metrics
    preferences.py           PreferenceCommand: per-episode λ on the 3-simplex
    observations.py          target_pos_b, ee_to_target_b
    rewards.py               r_success, r_self_collision, r_energy, r_smooth
    mo_utils.py              get_reward_vector(env) for the future multi-head critic
  morl/
    vec_env.py               MoVecEnvWrapper: scalar reward_buf + extras["reward_vec"]
    gae.py                   Vector-reward GAE helpers (per-head, timeout bootstrap)
    storage.py               MultiHeadRolloutStorage: [T,E,3] rewards/values/returns/advantages
    ppo.py                   MultiHeadPPO: multi-head critic, λ weights, PCGrad
    runner.py                MorlOnPolicyRunner: Metrics/explained_variance logging
    config.py                Fixed reward scales, MORL env cfg, runner cfg/builder
  tests/
    test_morl_gae.py         GAE invariants + wrapper vector/scalar consistency
    test_morl_ppo.py         Storage/generator + fixed-scale env + 1-iteration PPO smoke
    test_morl_preferences.py PreferenceCommand, λ observations, BC converter, λ weights
    test_morl_pcgrad.py      PCGrad projection + explained-variance TensorBoard routing
    test_evaluate_morl.py    fixed-target flag + evaluator row fields
  single_objective_setup.py  Shared env/runner config for all gate runs
  generate_ik_demos.py       Closed-loop IK expert → (obs, action) dataset
  behavior_clone.py          BC pretraining → PPO-compatible checkpoint
  convert_bc_checkpoint.py   Offline 24→27 actor conversion (λ columns zero-init)
  train_single_objective.py  Stock rsl_rl PPO on one objective at a time
  train_morl.py              Multi-head MORL training (fixed weights / λ-conditioned)
  evaluate_policy.py         Success-gate deterministic evaluator
  evaluate_objective.py      Any-objective deterministic evaluator (+ EE speed)
  evaluate_morl.py           Fixed-λ MORL evaluator: success, returns, EE speed
  visualize_morl.py          MP4 + contact sheet + metrics/trajectory + HTML report
  view_policy.py             Viser live 3D viewer
  view_morl_policy.py        Viser viewer with λ preset buttons + sensitivity note
  smoke_test_env.py          Env + vector-reward consistency checks
calibration/                 Real-robot calibration (not used in this sim stage)
configs/, scripts/           Utility/launch directories (not used in this sim stage)
```

Machines: laptop = real UR5e control (ROS 2 Jazzy / MoveIt); lab PC = training. All work so far runs on **CPU** with `uv run --with mjlab`.

---

## 3. Environment that was built

`sim/ur5e_mjlab/reaching_env_cfg.py` defines a **static reaching** task.

### 3.1 Robot and physics

- UR5e from `ur5e_constants.py` / `assets/.../ur5e.xml`.
- Physics dt `0.005 s`, policy step `0.02 s`, episode length `6 s`.
- Joint-position control on all 6 joints, around the home keyframe:
  `target = default_joint_pos + ACTION_SCALE * action`, with `ACTION_SCALE = 1.0 rad`.
  The tiny mjlab default (~0.019 rad from the YAM rule) could not cover the target workspace, so it was raised to 1.0.
- MJCF joint limits were tightened for the gate:
  - `elbow_joint`: `0.3 … 2.8 rad` (was implicit)
  - `wrist_1_joint`: `-2.4 … 1.2 rad` (was implicit)
  These changes discourage the folded posture that caused self-collisions.

### 3.2 Commands

`ReachingCommand` (`mdp/commands.py`):

- `difficulty="random_per_episode"` by default: a target is sampled once per episode from a workspace box and held for the whole episode.
  - Exact box, relative to each env origin: `x ∈ [0.3, 0.5] m`, `y ∈ [-0.2, 0.2] m`, `z ∈ [0.2, 0.4] m`.
  - All 8 corners were checked reachable from the UR5e home pose with position-only IK (collision and EE orientation ignored, so this is a necessary but not sufficient reachability check).
  - The sampled local target is offset by `env_origins[env_ids]` before being stored as `target_pos`.
- Timer is `60 s` (10× episode length), so resampling never happens mid-episode. This is the **static** reaching task; a target that moves *within* an episode is explicitly a later benchmark variant and is not implemented.
- `difficulty="fixed"` uses `(0.4, 0.0, 0.3)` m for deterministic debugging and the original fixed-target experiments.
- Publishes `position_error = ||p_ee - p_target||`, `at_goal = (position_error < 0.05)`, `at_goal_steps`, and `episode_success`. `episode_success` is reset on every command resample.
- `success_mode="final"` is the default: `episode_success` is the **current** in-goal indicator, so the evaluator reads the terminal error on the last step before timeout. A high-speed fly-through that leaves the ball does not count.
- `success_mode="ever"` preserves the old sticky `max over steps(at_goal)` behaviour for backward comparison.
- `success_mode="dwell"` requires `success_dwell_steps` consecutive in-goal steps (default 20, i.e. 0.4 s at `dt=0.02 s`). This is the strictest "arrived and stayed" gate.
- Debug visualisation draws a semi-transparent green sphere of radius `0.03 m` at the target (visible in the viewer).

### 3.3 Observations

Actor and critic both receive the same **proprioceptive-only** 24-dim observation:

| Term | Dim | Noise during training |
| --- | --- | --- |
| `joint_pos` (relative to home) | 6 | uniform ±0.01 rad |
| `joint_vel` (relative) | 6 | uniform ±1.5 rad/s |
| `target_pos_b` (target in base frame) | 3 | none |
| `ee_to_target_b` (EE→target in base frame) | 3 | uniform ±0.01 m |
| `actions` (last action) | 6 | none |

The two custom terms are needed because mjlab's built-in `target_position` observation only supports `LiftingCommand`/`MultiCubeLiftingCommand`, not a free-floating reaching target. Both are expressed in the robot base frame:

```text
target_pos_b  = quat_apply(quat_inv(root_link_quat_w), target_pos_w - root_link_pos_w)
ee_to_target_b = quat_apply(quat_inv(root_link_quat_w), target_pos_w - ee_pos_w)
```

Since the UR5e base is fixed, this is a stable frame independent of EE orientation.

`play=True` disables corruption, which is what all deterministic evals and viewers use. During training, actor observations are corrupted; critic observations are always clean. Vision/DP3 is explicitly a later stage.

### 3.4 Reward terms (`mdp/rewards.py`)

All terms are written as **maximise** signals, matching the MORL vector-reward convention.

**`r_success`** — coarse + fine Gaussian kernels plus a dense distance term:

```text
r_success = 0.5 * [ exp(-d²/std²) + exp(-d²/std_fine²) ] - distance_weight * d
d = ||p_ee - p_target||
```

Gate values: `std=0.5`, `std_fine=0.1`, `distance_weight=0.1`.

Numeric sanity check from `smoke_test_env.py`: at episode start the home-pose EE is ~`0.76 m` from a random target, so the coarse kernel alone gives `exp(-0.76²/0.5²) ≈ 0.10` while the fine kernel gives `≈1e-16`. At the 5 cm threshold the coarse kernel is `≈0.99` and the fine kernel `≈0.78`, so the average is `≈0.89`. That is why a two-scale kernel is needed: the coarse term provides far-field gradient, the fine term keeps gradient near the goal, and `-0.1*d` prevents the mid-field plateau. The original single coarse kernel left PPO stalled around 0.35–0.43 m after 300 iterations.

**`r_energy`**:

```text
r_energy = -sum_i |actuator_force_i * joint_vel_i|
```

Uses `actuator_force`, not `joint_torques`, because mjlab does not implement `joint_torques` for this actuation. This is valid here: the MJCF has one direct position actuator per joint, so actuator space and joint space align 1:1.

**`r_smooth`**:

```text
r_smooth = -sum_i qddot_i² / acc_scale
```

`acc_scale = 1e4`, set in `reaching_env_cfg.py`. Despite the docstring saying "jerk/acceleration", the implemented signal is joint **acceleration** (`robot.data.joint_acc`), not jerk. Raw measurements from the same env:

| Action source | mean abs `qddot` | mean `sum(qddot²)` |
| --- | --- | --- |
| Zero actions | `0.017 rad/s²` | `0.03` |
| Random actions (`N(0,0.2)`) | `104.94 rad/s²` | `140944` |
| BC success policy | `7.48 rad/s²` | — |

So the unscaled term was `~1e5` per step and made PPO's value target ~`-1e7` with value loss in the trillions. Dividing by `1e4` brings it into the same range as success (≈0–1) and energy (≈−1 to −10). The scaled gate policy ended at mean abs `qddot = 1.80 rad/s²` and `sum(qddot²) = 1412`.

**`r_self_collision`** — not one of the three MORL objectives, but a gate-time safety signal. A `ContactSensor` watches contacts *inside the robot subtree* (not ground contacts), using `subtree` match mode on `base` for both primary and secondary. With force history enabled, `force_history` has shape `[B, N, H, 3]`; the term computes `norm(..., dim=-1)`, marks any contact above `5 N`, and sums over the `H` history substeps, returning a non-negative count. The success gate adds it with weight `-0.5` because PPO found a posture pushing `upper_arm_link` through `wrist_2_link` in 281/300 steps. This is a penalty only — we deliberately did **not** add an early termination for it.

Terminations: only `time_out`. CMDP safety terminations are deliberately not faked yet.

### 3.5 Vector rewards for MORL

`mdp/mo_utils.get_reward_vector(env)` returns `[num_envs, 3]` in the order `success, energy, smooth`.

Older mjlab versions store only `_step_reward`, which is the **unscaled** rate (`raw_value * weight`). It was being multiplied by `dt` even when `scale_rewards_by_dt=False`. This was fixed:

- if `_scale_by_dt` exists → multiply by `env.step_dt` only when true,
- else if legacy `_scale` exists → use that,
- else fall back to `env.step_dt`.

The installed mjlab `RewardManager.compute(dt)` makes this concrete:

```text
scale = dt if scale_by_dt else 1
value = raw_term * weight * scale
reward_buf += value
_step_reward[:, i] = value / scale      # always the unscaled rate
```

So the helper must reapply `scale` only when `scale_by_dt` is true; multiplying by `dt` unconditionally (the old bug) made the vector `dt` times too small in gate configs.

`smoke_test_env.py --device cpu` now asserts `get_reward_vector(env).sum(-1) == env.reward_buf` (max gap `0.00e+00`) for both scaled and unscaled configs, checks shape `[steps, num_envs, 3]` and finiteness, and verifies that random actions are penalised more than holding home. Example per-term means under the default dt-scaled config:

| Rollout | `success` | `energy` | `smooth` |
| --- | --- | --- | --- |
| Hold home (zero actions) | `2.48e-3` | `-2.57e-3` | `-7.48e-8` |
| Random actions | `2.69e-3` | `-2.11e1` | `-5.00e-1` |

This correctness is a prerequisite for the multi-head critic.

---

## 4. Single-objective gate pipeline

All gate configs are created by `single_objective_setup.py:make_env_cfg`, which:

1. builds the base reaching env;
2. sets `scale_rewards_by_dt = False` so raw signals are readable;
3. optionally switches to the fixed target;
4. keeps **one** reward term (`cfg.rewards = {objective: ...}`), except success which also gets the self-collision penalty;
5. uses identical 128×128 actor/critic MLPs across IK, BC, PPO, eval, and viewer runs.

`make_runner_cfg` is stock rsl_rl PPO: `γ=0.99`, `λ=0.95`, `entropy_coef=0.001`, 5 learning epochs, 4 mini-batches, learning rate `3e-4` (all overridable from the CLI).

### 4.1 Why IK pretraining was needed

Plain PPO from scratch plateaued at ~0.35–0.43 m on the fixed target. The success objective alone did not consistently close the last few centimetres. The workaround is IK imitation pretraining, then optional PPO fine-tuning.

### 4.2 Step 1 — closed-loop IK demonstrations

`generate_ik_demos.py` implements a damped least-squares position IK solver on a standalone MuJoCo UR5e model:

- Jacobian from `attachment_site` computed on a standalone compiled MuJoCo model;
- solve `(J Jᵀ + λ²I) Δq = Jᵀ e`, with `damping=0.05`, `max_iters=25`, `tol=1e-4`;
- null-space bias toward home with `posture_gain=0.02` to avoid folded configurations:
  `Δq += posture_gain * (I - J⁺J)(q_home - q)`;
- clip each step to `±0.2 rad`, then clamp to the same 90%-of-range joint limits mjlab uses (unlimited joints stay unlimited);
- wrap each solved angle to the `2π` branch nearest the current `q` before clamping, so IK does not jump to an equivalent folded solution.

At **every policy step**, the expert re-solves IK from the robot's *current* joint state to the *current* target (closed loop), converts the joint goal to an action via `(q_goal - q_home) / ACTION_SCALE`, steps the real env, and discards samples where `r_self_collision > 0`.

Saved payload: `obs`, `actions`, `target_pos_b`, `joint_pos`, `expert_joint_goal`, `ik_error`, plus metadata (action scale, fixed/random target, skipped collision steps).

Typical run:

```bash
cd sim/ur5e_mjlab
uv run --with mjlab python generate_ik_demos.py \
  --episodes 12 --steps-per-episode 120 --num-envs 8 \
  --fixed-target \
  --output /home/rahat/log/rsl_rl/ur5e_demos/fixed_target.pt
```

Drop `--fixed-target` for the random workspace box (this is what produced the passing baseline demonstrations).

Defaults if omitted: 20 episodes × 120 steps × 16 envs, seed 42, output `/home/rahat/log/rsl_rl/ur5e_demos/random_target.pt`. During generation the script prints per-episode mean IK error, mean tracking error, and the running `skipped/total` collision count, then saves `meta.skipped_collision_steps` alongside the data.

### 4.3 Step 2 — behavior cloning

`behavior_clone.py`:

- loads demos and makes a seeded 90/10 shuffled train/validation split (`n_val = max(1, N // 10)`);
- optimises the **PPO actor only** with Adam (`lr=1e-3`, `weight_decay=1e-5`) on MSE `(pred_action - expert_action)²`;
- gradient-norm clip `1.0`;
- default 25 epochs, batch size 256, evaluated once per epoch on the held-out split and printed every 5 epochs (plus epoch 1);
- writes the actor's distribution std as `--bc-std` (default `0.05`) so later PPO exploration is small but non-zero;
- saves `model_0.pt` in exactly the rsl_rl runner format (same keys actor/critic/optimizer), so `--resume` works;
- runs a deterministic rollout of `--eval-steps` (default 150) using the same `play=True` env as the eval scripts, then writes `bc_history.json` containing `{args, history, eval}`;
- if `--output-dir` is omitted, defaults to `/home/rahat/log/rsl_rl/ur5e_bc/<timestamp>/`.

```bash
uv run --with mjlab python behavior_clone.py \
  --demos /home/rahat/log/rsl_rl/ur5e_demos/fixed_target.pt \
  --output-dir /home/rahat/log/rsl_rl/ur5e_bc/fixed_target \
  --epochs 25
```

### 4.4 Step 3 — PPO fine-tuning (and what we learned)

```bash
uv run --with mjlab python train_single_objective.py \
  --objective success --fixed-target \
  --resume /home/rahat/log/rsl_rl/ur5e_bc/fixed_target/model_0.pt \
  --iterations 300 --num-envs 8 --steps-per-env 24 --device cpu
```

Runner architecture and defaults (shared with IK/BC/eval/viewer):

- actor and critic: MLP `(128, 128)` with ELU activations;
- actor output: 6-dim Gaussian with a **scalar** learned log-std, initialised by `--init-std` (default `0.3` for from-scratch PPO);
- critic output: 1 scalar per objective in the single-objective gate;
- PPO: `γ=0.99`, `λ=0.95`, `entropy_coef=0.001`, 5 learning epochs, 4 mini-batches, `lr=3e-4`;
- logger: TensorBoard (`run_name="cpu"`, `experiment_name="ur5e_<objective>_only"`), `save_interval=50`, `upload_model=False`.

CLI knobs added for the conservative sweep: `--learning-rate`, `--num-learning-epochs`, `--num-mini-batches`, `--init-std`, `--entropy-coef`, `--std-fine`, `--distance-weight`, `--self-collision-weight`, `--success-mode`, `--success-dwell-steps`, `--action-rate-limit`. `--iterations` is the **target total** iteration count; with `--resume`, only `max(0, iterations - current_learning_iteration)` iterations are run. Resume loads the full runner (actor, critic, optimiser), not just weights.

Result: **fine-tuning regressed**. Both the older v7 finetune (`lr=3e-4`, large initial std) and a conservative run (`lr=3e-5`, 1 epoch, 4 minibatches, `init_std=0.05`, `entropy_coef=0.0`) were worse than pure BC. Therefore the **BC checkpoint is the success-gate baseline**, not PPO.

### 4.5 Deterministic evaluation

`evaluate_policy.py` (success) and `evaluate_objective.py` (any objective):

- load only the actor, set `eval()`, disable observation corruption via `play=True`;
- run deterministic actions for 150 steps;
- report final `position_error`, `episode_success` under the selected `--success-mode`, self-collision fraction, reward, and physical magnitudes.

`evaluate_objective.py` additionally reports mean absolute action, joint velocity, joint acceleration, `mean ||qddot||²`, and the per-term reward vector.

Protocol details:

- checkpoint is loaded with `load_cfg={"actor": True}`, `strict=True`, `map_location=<device>`;
- actions come from `actor(TensorDict({"actor": obs["actor"]}))`, i.e. the actor's deterministic mean (no sampling);
- the loop breaks early if **any** env returns `done`, but with a 300-step timeout and 150 eval steps this normally does not trigger;
- `episode_success` defaults to the final-frame criterion (`--success-mode final`), not the running max. Use `--success-mode ever` for the old sticky metric or `dwell` for a 20-step hold;
- self-collision is recomputed explicitly with the same `5 N` threshold at every step, independent of whether a collision penalty was in the training reward;
- the 5-seed BC sweep raw output is saved at `/tmp/opencode/eval_sweep.json`.

Success sweep command pattern (16 envs, 150 steps, seeds 42–46):

```bash
for seed in 42 43 44 45 46; do
  uv run --with mjlab python evaluate_policy.py \
    --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0.pt \
    --random-target --num-envs 16 --steps 150 --seed $seed
done
```

### 4.6 Live visual confirmation

`view_policy.py` starts a Viser server showing the green target and the robot. It has a checkpoint selector (hot-swap within a run directory) and a playback-speed slider (default 4×).

Viewer sessions were started on request at these URLs/ports, but the three background processes were cancelled by an OpenCode server restart on 2026-12-01. They are **not currently running**; use the commands below to restart them.

| Policy | URL | Checkpoint |
| --- | --- | --- |
| BC success | http://localhost:8080 | `ur5e_bc/random_target_large/model_0.pt` |
| Energy-only | http://localhost:8081 | `ur5e_energy_only/20261201_180209/model_99.pt` |
| Smooth-only | http://localhost:8082 | `ur5e_smooth_only/20261201_183707/model_99.pt` |

Example:

```bash
uv run --with mjlab python view_policy.py \
  --checkpoint-dir /home/rahat/log/rsl_rl/ur5e_bc/random_target_large \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0.pt \
  --random-target --device cpu --port 8080
```

Viewer internals:

- `viser.ViserServer(port=<port>, label="ur5e-reaching")` plus mjlab's `ViserPlayViewer`;
- the GUI `CheckpointManager` lists `model_*.pt` files in `--checkpoint-dir` with a human-readable age via `format_time_ago`, and a "Load latest checkpoint" button;
- the added playback slider writes directly to `viewer._speed_index` / `viewer._time_multiplier`; index `7` corresponds to `4.0x`;
- the viewer uses `num_envs=1`, `play=True`, no observation corruption, and a success-only reward config so the target sphere is visible even for energy/smooth checkpoints;
- logs: `/tmp/opencode/viewer_success.log`, `viewer_energy.log`, `viewer_smooth.log`.

Expected visuals: BC reaches the moving target; energy-only stays almost still; smooth-only moves slowly with low acceleration. The latter two ignore the target because their single-objective rewards contain no success term.

To stop a restarted viewer, kill its `uv run ... view_policy.py` process. The ports are free again after the restart.

### 4.7 Visual check for the λ-conditioned policy

`visualize_morl.py` produces a self-contained report for one 27-D checkpoint:

```bash
cd sim/ur5e_mjlab
PYTHONPATH=. uv run --with mjlab python visualize_morl.py \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0_lambda.pt \
  --lambda 1 0 0 \
  --out-dir /tmp/opencode/morl_visuals
```

It writes:

- `reach.mp4` — real-time (50 fps) offscreen render of the full episode;
- `contact_sheet.png` — start / approach / mid / near / final frames;
- `rollout_metrics.png` — EE error, EE speed, cumulative returns, and xy/xz/yz EE trajectories against the target;
- `eval_summary.png` + `eval_rows.json` — fixed-λ success/error/returns/speed table and JSON for the hypervolume grid;
- `index.html` — all of the above on one page.

`view_morl_policy.py` is the live counterpart:

```bash
PYTHONPATH=. uv run --with mjlab python view_morl_policy.py \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0_lambda.pt \
  --port 8080
```

The GUI has λ preset buttons and a current-λ readout. For the converted BC checkpoint it also displays that the λ input columns are zero, because the actor then ignores λ by construction. This is expected: step 3 only widened the 24-D BC actor, so the visual check confirms the observation/action path and the success behaviour; it cannot demonstrate preference conditioning until a λ-conditioned policy is actually trained.

The episode recorder deliberately stops before the timeout auto-reset. mjlab resets inside `vec.step`, so the returned frame and metrics otherwise describe the *next* episode; dropping that transition keeps the last video frame and final error at the real end of the reach.

Generated fixed-target run for the converted BC checkpoint at λ=(1,0,0): **299 frames**, min position error **0.0116 m**, final error **0.0116 m**, EE speed max **4.02 m/s**, p95 **0.97 m/s**, zero self-collisions. The 4-row fixed-λ table is identical across λ for the reason above.

---

## 5. Results so far

### 5.1 Success gate — **passed**

Baseline checkpoint: `/home/rahat/log/rsl_rl/ur5e_bc/random_target_large_lr06/model_0.pt`

Protocol: random targets, 16 envs × 300 steps (full 6 s episode), seeds 42–46, `--action-rate-limit 0.6 --success-mode final`.

| Metric | Mean |
| --- | --- |
| Final `position_error` | **0.0186 m** |
| Final success (`error < 0.05 m`) | **0.9625** |
| `episode_success` (dwell-20) | **0.9625** |
| Time to first goal (reached envs) | **3.04 s** |
| EE speed max / p95 | **0.58 / 0.39 m/s** |
| Self-collision fraction | **0.00** |

The three failures are far targets that the `0.6 rad/s` target cap cannot reach before the 6 s timeout (3/80 env-episodes across the five seeds). Final and dwell-20 success are identical because the failures never enter the goal, so there is nothing for dwell to recover. This is the honest limited baseline: it is slower than the unlimited BC but stays inside the rig speed bound.

Comparisons that motivated choosing BC:

| Policy | Final error | Final / episode success | Self-collision |
| --- | --- | --- | --- |
| Limited BC (`random_target_large_lr06`), 5-seed mean | 0.0186 m | 0.9625 / 0.9625 | 0.00 |
| Unlimited BC (`random_target_large`), 16×150 protocol | 0.0125 m | 1.00 / 1.00 | 0.00 |
| Old PPO finetune `.../20261201_133326/model_99.pt` | 0.0969 m | 0.00 / 0.00 | 0.00 |
| Conservative PPO finetune `.../20261201_172514/model_119.pt` | 0.0423 m | 0.75 / 0.8125 | 0.00 |
| Conservative PPO finetune, 5-seed mean | 0.0445 m | 0.713 / 0.788 | 0.00 |

The old finetune was trained with `init_std=0.3`-era exploration and 300 iterations on top of BC; the conservative one used `lr=3e-5`, `num_learning_epochs=1`, `num_mini_batches=4`, `init_std=0.05`, `entropy_coef=0.0`, 120 iterations (checkpoint `model_119.pt`). Both moved the arm away from the BC solution without improving the gate.

### 5.2 Energy gate — **learnability passed**

Checkpoint: `/home/rahat/log/rsl_rl/ur5e_energy_only/20261201_180209/model_99.pt`

| Condition | Mean reward | Mean \|joint vel\| | Mean \|power\| |
| --- | --- | --- | --- |
| Trained energy policy | -3.32 | 0.037 rad/s | ~3.3 |
| Random actions | -180.04 | 0.780 rad/s | ~180 |
| Zero actions | -0.128 | 0.0015 rad/s | ~0.13 |

Full deterministic rollout (8 envs, 150 steps, seed 42):

```text
mean step reward:         -3.321371
final position error:     0.8048 m
episode success:          0.0000
self-collision frac:      0.0000
mean abs action:          0.0971
mean abs joint vel:       0.0372 rad/s
mean abs joint acc:       1.5901 rad/s^2
mean ||qddot||^2 / step:  1133.5954
reward[energy]:           -3.321371
```

Interpretation: the signal is clearly learnable, but the energy-only optimum is to almost stop moving. This is expected and is why energy cannot be used alone; it must be combined with success in the MORL objective vector. No self-collisions were observed. `episode_success = 0` because there is no success reward in this gate.

### 5.3 Smooth gate — **passed after rescaling**

Old (unscaled) attempt: `/home/rahat/log/rsl_rl/ur5e_smooth_only/20261201_181116/model_99.pt` produced ~`-1e7`-scale rewards, huge value loss, and did **not** pass.

New (scaled by `acc_scale=1e4`): `/home/rahat/log/rsl_rl/ur5e_smooth_only/20261201_183707/model_99.pt`

| Condition | Mean reward | Mean `sum(qddot²)` |
| --- | --- | --- |
| Trained smooth policy | -0.160 | 1412 |
| Random actions | -16.51 | 140944 |
| Zero actions | ~0.0 | ~0.03 |

Full deterministic rollout for the scaled checkpoint (8 envs, 150 steps, seed 42):

```text
mean step reward:         -0.160213
final position error:     0.8277 m   (min 0.7152 / max 0.9193)
final success frac:       0.0000
episode success:          0.0000
self-collision frac:      0.0000
mean abs action:          0.0778
mean abs joint vel:       0.0406 rad/s
mean abs joint acc:       1.7968 rad/s^2
mean ||qddot||^2 / step:  1412.0030
reward[smooth]:           -0.160213
```

For comparison, the unscaled checkpoint's deterministic rollout had `mean step reward ≈ -91784`, `mean abs action 0.184`, `mean abs joint vel 0.564 rad/s`, `mean abs joint acc 60.29 rad/s²`, and training rewards ranging from about `-2.8e7` to `-5.0e7` with value loss in the trillions.

Interpretation: after scaling, PPO reduced acceleration by ~100× versus random actions with finite rewards and zero self-collisions. Like energy, the smooth-only policy does not pursue the target; that is expected.

---

## 6. Gate criteria used

| Objective | Pass criterion | Current result |
| --- | --- | --- |
| `success` | final `position_error < 0.05 m` and `episode_success > 0` on random-target eval | Pass (limited BC: 0.0186 m, 0.9625 final/dwell over 5 seeds; 3/80 far-target timeouts) |
| `energy` | finite reward with a clear reduction in `\|actuator_force · joint_vel\|` vs random actions; collapse toward zero is acceptable for a *learnability* check | Pass (-3.32 vs -180.04) |
| `smooth` | finite reward with reduced `sum(qddot²)` vs random actions and no self-collision | Pass only after `acc_scale=1e4` (1412 vs 140944) |

These are **learnability gates**, not deployment policies. Only the success objective currently has a task-performance threshold; energy and smooth are checked for a usable optimisation signal.

---

## 7. Checkpoint inventory

All paths are under `/home/rahat/log/rsl_rl/` (gitignored).

| Purpose | Path |
| --- | --- |
| BC demos (random target, `0.6 rad/s` cap) | `ur5e_demos/random_target_large_lr06.pt` |
| **BC success baseline (limited)** | `ur5e_bc/random_target_large_lr06/model_0.pt` |
| Old unlimited BC baseline | `ur5e_bc/random_target_large/model_0.pt` |
| Old PPO finetune (regressed) | `ur5e_success_only/20261201_133326/model_99.pt` |
| Conservative PPO finetune (regressed) | `ur5e_success_only/20261201_172514/model_119.pt` |
| Energy gate checkpoint | `ur5e_energy_only/20261201_180209/model_99.pt` |
| Smooth gate checkpoint (unscaled, failed) | `ur5e_smooth_only/20261201_181116/model_99.pt` |
| **Smooth gate checkpoint (scaled, passed)** | `ur5e_smooth_only/20261201_183707/model_99.pt` |
| Converted 27-D limited BC (`evaluate_morl.py`) | `ur5e_bc/random_target_large_lr06/model_0_lambda.pt` |
| Fixed-λ CPU vertices (anchored, preliminary) | `ur5e_morl_cpu_vertices/20261203_*/model_199.pt` |

---

## 8. Why the design is the way it is

1. **Gaussian success reward instead of the spec's linear sketch.** `docs/momdp_spec.md` had `exp(-d/σ)`; `mdp/rewards.py` uses `exp(-d²/σ²)`, matching mjlab manipulation reward conventions. The spec's *structure* (3 objectives, vector reward, CMDP bounds) is unchanged.
2. **Coarse + fine + distance.** A single kernel gave no usable learning signal at 5 cm. The two-scale kernel plus distance penalty is what made the 0.05 m gate reachable.
3. **IK → BC instead of PPO from scratch.** PPO plateaued around 0.35–0.43 m; closed-loop IK demonstrations plus BC solved the reach reliably.
4. **PPO finetune was tried and rejected.** Two settings were evaluated; both regressed versus BC. BC is the recorded baseline.
5. **Self-collision penalty added during success gate.** The unconstrained policy found a folded, self-colliding posture. A subtree contact sensor with a 5 N threshold now penalises it.
6. **Smooth reward rescaled.** Without `acc_scale=1e4`, PPO saw values ~5 orders of magnitude larger than the other objectives and did not learn stably.
7. **Reward vector helper corrected.** The future multi-head critic needs per-term rewards that sum exactly to the scalar `reward_buf`; this now holds under both scaling modes.

---

## 9. What is deliberately not done yet

- **GCR-PPO integration.** `algorithms/rsl_rl_gcr_ppo/` is vendored but the mjlab gate still uses stock rsl_rl PPO. The vector reward is now available; wiring the multi-head critic and preference conditioning is the immediate next task.
- **Preference conditioning over Ω.** `Ω = {λ ∈ R³ : λᵢ ≥ 0, Σλᵢ = 1}` is specified in `docs/momdp_spec.md` but not yet sampled/conditioned in training.
- **CMDP safety constraints.** EE velocity `< 0.43 m/s`, table clearance `≥ 1 cm`, and `D_safe = 0.05 m` are specified but not enforced as training constraints or terminations.
- **Vision / DP3.** Observations are proprioceptive only. The plan is to build on mjlab's `CameraSensorCfg` after a working MORL baseline.
- **Real UR5e transfer.** No real-robot experiments in this stage.

---

## 10. Recommended next step

Wire the MORL baseline:

1. Replace stock `MjlabOnPolicyRunner` with the vendored GCR-PPO runner.
2. Change the critic output / storage to consume `get_reward_vector(env)` (`[B, 3]`) instead of scalar `reward_buf`.
3. Add preference vector `λ` to observations and train over sampled `Ω`.
4. Evaluate scalarised returns for several fixed preferences and visualise the resulting success/energy/smooth trade-off.
5. Only after that baseline works, add CMDP constraints and then DP3 vision.

---

## 11. Quick command reference

Run everything from `sim/ur5e_mjlab/`.

```bash
# 1. IK demos (random target, 0.6 rad/s cap, full 6 s episodes)
uv run --with mjlab python generate_ik_demos.py \
  --episodes 24 --steps-per-episode 300 --num-envs 8 \
  --action-rate-limit 0.6 \
  --output /home/rahat/log/rsl_rl/ur5e_demos/random_target_large_lr06.pt

# 2. Behavior cloning
uv run --with mjlab python behavior_clone.py \
  --demos /home/rahat/log/rsl_rl/ur5e_demos/random_target_large_lr06.pt \
  --output-dir /home/rahat/log/rsl_rl/ur5e_bc/random_target_large_lr06 \
  --epochs 40 --eval-steps 300 --action-rate-limit 0.6

# 3. Single-objective PPO (used for energy/smooth gates)
uv run --with mjlab python train_single_objective.py \
  --objective smooth --iterations 100 --num-envs 8 \
  --steps-per-env 24 --device cpu --seed 42

# 4. Deterministic eval
uv run --with mjlab python evaluate_objective.py \
  --objective smooth \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_smooth_only/20261201_183707/model_99.pt \
  --steps 150 --num-envs 8 --seed 42

# 4b. Per-step objective correlation under the cap
PYTHONPATH=. uv run --with mjlab python analyze_objective_correlation.py \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large_lr06/model_0.pt \
  --action-rate-limit 0.6

# 4c. Fixed-lambda vertex finetune from BC (CPU smoke; needs a frozen-BC anchor)
PYTHONPATH=. uv run --with mjlab python train_morl.py \
  --preference-mode none --fixed-lambda 1 0 0 \
  --bc-checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large_lr06/model_0.pt \
  --bc-anchor-coef 1000 --iterations 200 --num-envs 8 --steps-per-env 24 \
  --device cpu --learning-rate 1e-5 --num-learning-epochs 1 --init-std 0.02 \
  --action-rate-limit 0.6 --success-mode final \
  --experiment-name ur5e_morl_cpu_vertices --run-name cv_100_anchor1e3_200

# 5. Env / vector-reward consistency check
uv run --with mjlab python smoke_test_env.py --device cpu

# 6. Live viewer (limited success baseline)
uv run --with mjlab python view_policy.py \
  --checkpoint-dir /home/rahat/log/rsl_rl/ur5e_bc/random_target_large_lr06 \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large_lr06/model_0.pt \
  --random-target --device cpu --port 8080 --action-rate-limit 0.6

# 7. MORL visual check + live viewer
PYTHONPATH=. uv run --with mjlab python visualize_morl.py \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0_lambda.pt \
  --lambda 1 0 0 --out-dir /tmp/opencode/morl_visuals
PYTHONPATH=. uv run --with mjlab python view_morl_policy.py \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0_lambda.pt \
  --port 8080
```

---

## 12. Parameter inventory

Every important constant used in the experiments, with its source location.

| Constant | Value | Defined in | Purpose / reason |
| --- | --- | --- | --- |
| `ACTION_SCALE` | `1.0 rad` | `reaching_env_cfg.py` | Joint-position target = home + scale × action. The YAM-derived default (~0.019 rad) could not reach the workspace. |
| `EPISODE_LENGTH_S` | `6.0 s` | `reaching_env_cfg.py` | 300 policy steps at 0.02 s. |
| Physics dt | `0.005 s` | `SimulationCfg` | 4 physics substeps per policy step. |
| Policy step dt | `0.02 s` | `SimulationCfg` | Reward scaling and GAE use this. |
| Target box | `x[0.3,0.5]`, `y[-0.2,0.2]`, `z[0.2,0.4]` m | `mdp/commands.py` | Random-target workspace; 8 corners IK-checked. |
| Fixed target | `(0.4, 0.0, 0.3)` m | `single_objective_setup.py` | Deterministic debugging / original fixed-target runs. |
| `success_threshold` | `0.05 m` | `ReachingCommandCfg` | The literal success gate. |
| `success_mode` | `final` (default) | `ReachingCommandCfg` | `ever` (old sticky), `final` (terminal frame), or `dwell` (20 consecutive steps). |
| `success_dwell_steps` | `20` | `ReachingCommandCfg` | 0.4 s hold at 0.02 s per step for `dwell`. |
| `max_joint_velocity_rad_s` | `None` (default); recommended `0.6` | `RateLimitedJointPositionActionCfg` | Caps applied joint-target motion at `v_max * step_dt`; `0.6` gives BC p95 EE speed `0.41 m/s`. |
| `std` | `0.5` | `reaching_env_cfg.py` | Coarse success kernel width. |
| `std_fine` | `0.1` | `single_objective_setup.py` | Fine success kernel width, gate override. |
| `distance_weight` | `0.1` | `single_objective_setup.py` | Dense mid-field gradient term. |
| `self_collision_weight` | `0.5` (applied as `-0.5`) | `single_objective_setup.py` | Penalty for self-collisions during success gate. |
| `force_threshold` | `5.0 N` | `r_self_collision` call sites | Contact considered a hit above this force. |
| `acc_scale` | `1e4` | `reaching_env_cfg.py` | Divisor for `sum(qddot²)` in `r_smooth`. |
| Actor / critic MLP | `(128, 128)` ELU | `make_runner_cfg` / viewer config | Shared across all stages so checkpoints load. |
| Actor distribution | Gaussian, scalar std | `RslRlModelCfg` | `init_std=0.3` from scratch, `0.05` after BC. |
| PPO `γ` / `λ` | `0.99` / `0.95` | `make_runner_cfg` | Standard rsl_rl defaults. |
| PPO learning rate | `3e-4` (default) | `make_runner_cfg` | Conservative sweep used `3e-5`. |
| PPO epochs / minibatches | `5` / `4` | `make_runner_cfg` | Conservative sweep used `1` / `4`. |
| PPO entropy coef | `0.001` (default) | `make_runner_cfg` | Conservative sweep used `0.0`. |
| `save_interval` | `50` iterations | `make_runner_cfg` | Produces `model_49.pt`, `model_99.pt`, etc. |
| BC Adam lr / weight decay | `1e-3` / `1e-5` | `behavior_clone.py` | Actor-only supervised update. |
| BC epochs / batch size | `25` / `256` | `behavior_clone.py` | 90/10 train/val split. |
| IK damping | `0.05` | `generate_ik_demos.py` | Damped least-squares regulariser. |
| IK max iters / tol | `25` / `1e-4 m` | `generate_ik_demos.py` | Early stop on position error. |
| IK posture gain | `0.02` | `generate_ik_demos.py` | Null-space bias toward home. |
| IK max step | `0.2 rad` | `generate_ik_demos.py` | Per-iteration joint step clip. |
| Eval horizon | `150 steps` | gate eval scripts | `150 × 0.02 s = 3 s`, i.e. half of the 300-step (6 s) episode. **Correction:** this is not ~30 s. Hypervolume/Pareto returns must use full 300-step episodes. |
| Eval envs / seeds | `8` (single) / `16` (sweep), seeds `42–46` | commands | Deterministic eval protocol. |
| Viewer ports | `8080`, `8081`, `8082` | `view_policy.py` | BC / energy / smooth live views. |
| Viewer speed index | `7 → 4.0×` | `view_policy.py` | Default playback multiplier. |

---

## 13. Failure modes observed and the fix applied

| Symptom | Root cause | Fix |
| --- | --- | --- |
| Plain PPO stalled at `0.35–0.43 m` on the fixed target. | A single `exp(-d²/std²)` kernel has almost no far-field gradient and is flat at 5 cm. | Two-scale kernel (`std=0.5`, `std_fine=0.1`) plus `-0.1*d` distance term. |
| Policy reached the target but folded the arm, pushing `upper_arm_link` through `wrist_2_link` in 281/300 steps. | Reward contained no self-collision signal. | Subtree contact sensor (`5 N`) with weight `-0.5`; tighter `elbow` and `wrist_1` MJCF limits. |
| Position actions barely moved the arm. | mjlab YAM action scale (~0.019 rad) was far too small for a 0.2–0.5 m workspace. | `ACTION_SCALE = 1.0 rad`. |
| PPO finetune on top of BC increased error from `0.0135 m` to `0.0969 m` / `0.0423 m`. | Fine-tuning disturbed a solution that was already at the gate threshold; conservative settings still regressed. | Record BC `model_0.pt` as the success baseline; do not fine-tune for the gate. |
| Smooth-only PPO reward was ~`-1e7`, value loss in the trillions, behaviour not smooth. | Raw `sum(qddot²)` is `~1e5` per step under position-controlled random actions. | `acc_scale = 1e4`, giving reward scale similar to success/energy. |
| `get_reward_vector(env).sum(-1)` was `dt × reward_buf` in gate configs. | Helper multiplied `_step_reward` by `dt` even when `scale_by_dt=False`. | Respect `_scale_by_dt` / legacy `_scale`; verified by `smoke_test_env.py`. |
| Energy-only policy almost stops moving (`episode_success = 0`). | Energy minimisation alone has a trivial optimum: zero motion. | Not fixed in the gate. Documented as expected; energy must be combined with success in MORL. |
| Smooth-only / energy-only policies ignore the green target. | Their single-objective rewards contain no success term. | Expected; these are learnability checks, not task policies. |

---

## 14. Reproduction provenance

Which command produced which recorded artifact.

| Artifact / result | Command (run from `sim/ur5e_mjlab/`) | Notes |
| --- | --- | --- |
| `ur5e_demos/random_target_large_lr06.pt` | `generate_ik_demos.py --episodes 24 --steps-per-episode 300 --num-envs 8 --action-rate-limit 0.6 --output .../random_target_large_lr06.pt` | Full-episode data under the chosen cap (57,600 samples, 0 skipped). |
| `ur5e_bc/random_target_large_lr06/model_0.pt` | `behavior_clone.py --demos .../random_target_large_lr06.pt --output-dir .../random_target_large_lr06 --epochs 40 --eval-steps 300 --action-rate-limit 0.6` | **Limited success baseline**; 5-seed gate `0.0186 m` / `0.9625`. |
| `ur5e_demos/random_target.pt` | `generate_ik_demos.py --episodes 12 --steps-per-episode 120 --num-envs 8 --output .../random_target.pt` | Historical unlimited demos; the old BC baseline used the 24-episode `random_target_large.pt` variant. |
| `ur5e_bc/random_target_large/model_0.pt` | `behavior_clone.py --demos .../random_target_large.pt --output-dir .../random_target_large --epochs 40` | Old unlimited BC baseline; superseded by the limited checkpoint. |
| Success sweep, old unlimited BC `0.0125 m` / `1.00` | `evaluate_policy.py --checkpoint .../random_target_large/model_0.pt --random-target --num-envs 16 --steps 150 --seed {42,43,44,45,46}` | Historical 16×150 protocol. |
| Success gate, limited BC `0.0186 m` / `0.9625` | `evaluate_objective.py --objective success --checkpoint .../random_target_large_lr06/model_0.pt --num-envs 16 --steps 300 --action-rate-limit 0.6 --success-mode {final,dwell} --seed {42,43,44,45,46}` | Full 6 s episodes; 3/80 far-target timeouts. |
| Old finetune `20261201_133326/model_99.pt` | `train_single_objective.py --objective success --fixed-target --resume .../fixed_target/model_0.pt --iterations 300 --num-envs 8 --steps-per-env 24 --device cpu` | Regressed to `0.0969 m`. |
| Conservative finetune `20261201_172514/model_119.pt` | same as above plus `--learning-rate 3e-5 --num-learning-epochs 1 --init-std 0.05 --entropy-coef 0.0 --iterations 120` | Regressed to `0.0423 m`; 5-seed mean `0.0445 m`. |
| Energy gate `20261201_180209/model_99.pt` | `train_single_objective.py --objective energy --iterations 100 --num-envs 8 --steps-per-env 24 --device cpu --seed 42` | Mean reward `-3.32` on deterministic eval. |
| Smooth failed `20261201_181116/model_99.pt` | `train_single_objective.py --objective smooth --iterations 100 --num-envs 8 --steps-per-env 24 --device cpu --seed 42` **before** `acc_scale` fix | Unstable `-1e7`-scale rewards. |
| Smooth passed `20261201_183707/model_99.pt` | same command **after** adding `acc_scale=1e4` | Mean reward `-0.160`, `sum(qddot²)=1412`. |
| Reward-vector correctness | `smoke_test_env.py --device cpu` | `vector.sum(-1) == reward_buf`, max gap `0.00e+00`. |
| Visual confirmation | `view_policy.py --checkpoint-dir ... --checkpoint ... --random-target --device cpu --port {8080,8081,8082}` | BC / energy / smooth viewers. |

---

## 15. Logs, TensorBoard, and checkpoint anatomy

Log directories follow:

```text
/home/rahat/log/rsl_rl/<experiment_name>/<YYYYMMDD_HHMMSS>/
  events.out.tfevents.*       TensorBoard scalars
  model_<iter>.pt             rsl_rl checkpoint every 50 iterations
```

`experiment_name` is `ur5e_success_only`, `ur5e_energy_only`, or `ur5e_smooth_only`. BC runs additionally write `bc_history.json`.

To inspect curves:

```bash
tensorboard --logdir /home/rahat/log/rsl_rl
```

Training-log fields and how to read them:

| Field | Meaning |
| --- | --- |
| `Mean reward` | Mean scalarised reward over the rollout batch. For single-objective gates this is just that one term. |
| `Mean value loss` | Critic MSE. It exploding is a reward-scale diagnostic (this is exactly what happened with unscaled `r_smooth`). |
| `Mean surrogate loss` | PPO clipped objective; negative values are normal. |
| `Mean entropy loss` | Exploration regulariser; scaled by `entropy_coef`. |
| `Mean episode length` | Steps before timeout/reset. |
| `Mean action std` | Gaussian policy exploration std. |

Checkpoint loading semantics used by all eval/view scripts:

```python
runner.load(
  str(checkpoint),
  load_cfg={"actor": True},   # critic/optimiser ignored for deterministic eval
  strict=True,
  map_location="cpu",
)
actor = runner.alg._raw_actor
actor.eval()
```

`behavior_clone.py` writes its checkpoint through `runner.save()`, so `model_0.pt` has the same keys as a PPO checkpoint and can be resumed with `train_single_objective.py --resume`.

---

## 16. Glossary

| Term | Meaning here |
| --- | --- |
| EE | End effector, the `attachment_site` on the UR5e. |
| `d` | `||p_ee - p_target||`, Euclidean reach error. |
| `q`, `qd`, `qdd` | Joint position, velocity, acceleration (6-vectors). |
| BC | Behavior cloning from IK demonstrations. |
| PPO | Proximal Policy Optimization; stock rsl_rl version used for gates. |
| GCR-PPO | Vendored multi-head-critic / vector-return PPO; not yet wired in. |
| MORL | Multi-objective RL. |
| MOMDP | Multi-objective Markov decision process; the 3-objective reaching task. |
| Ω | Preference simplex `{λ ∈ R³ : λᵢ ≥ 0, Σλᵢ = 1}`. |
| λ | Preference vector over `(success, energy, smooth)`. |
| CMDP | Constrained MDP; safety bounds from `docs/momdp_spec.md`, not implemented yet. |
| `D_safe` | Planned collision margin `0.05 m`; our design choice, not a paper constant. |
| Viser | Web-based 3D viewer used for live policy confirmation. |
| mjlab | MuJoCo-Warp RL environment stack used for all simulation here. |

---

## 17. Caveats and limitations

- Energy and smooth gates prove a **learnable signal**, not task competence; neither checkpoint reaches the target.
- `episode_success` is not part of the energy/smooth rewards, so their zero success is by design.
- The target is static within an episode; dynamic targets and moving obstacles are not implemented.
- Observations are proprioceptive only; there is no camera, depth, or point-cloud input.
- Safety is only a soft self-collision penalty during the success gate. CMDP velocity/clearance/`D_safe` bounds are specified but unenforced.
- All results are CPU, fixed seeds, and specific mjlab/Warp versions in the `uv` environment; exact floats may shift slightly under a different environment.
- Viewer sessions are transient background processes and must be restarted after a machine reboot.
- The reward vector is now correct, but the multi-head GCR-PPO trainer has not consumed it yet; that integration is the open item.

---

## 18. Exact CLI argument reference

Defaults are from the scripts themselves. Run from `sim/ur5e_mjlab/` with `uv run --with mjlab python <script> ...`.

### `generate_ik_demos.py`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--episodes` | `20` | Number of episodes. |
| `--steps-per-episode` | `120` | Expert steps per episode. |
| `--num-envs` | `16` | Parallel envs. |
| `--device` | `cpu` | Sim device. |
| `--seed` | `42` | Env + sampling seed. |
| `--output` | `/home/rahat/log/rsl_rl/ur5e_demos/random_target.pt` | Output `.pt`. |
| `--fixed-target` | off | Use `(0.4, 0, 0.3)` instead of the random box. |
| `--ik-iters` | `25` | DLS max iterations. |
| `--ik-tol` | `1e-4` | Position-error early-stop tolerance. |
| `--ik-damping` | `0.05` | DLS damping λ. |
| `--posture-gain` | `0.02` | Home-pose null-space bias. |
| `--ik-max-step` | `0.2` | Per-iteration rad clip. |
| `--force-threshold` | `5.0` | Self-collision force threshold. |

### `behavior_clone.py`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--demos` | required | Demo `.pt` from IK generator. |
| `--output-dir` | `/home/rahat/log/rsl_rl/ur5e_bc/<timestamp>` | Where `model_0.pt` and `bc_history.json` go. |
| `--epochs` | `25` | Supervised epochs. |
| `--batch-size` | `256` | Minibatch size. |
| `--lr` | `1e-3` | Adam learning rate. |
| `--weight-decay` | `1e-5` | Adam weight decay. |
| `--device` | `cpu` | Device. |
| `--seed` | `42` | Split/shuffle seed. |
| `--bc-std` | `0.05` | Initial actor log-std written into checkpoint. |
| `--eval-steps` | `150` | Deterministic rollout length after training. |

### `train_single_objective.py`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--objective` | `success` | One of `success`, `energy`, `smooth`. |
| `--iterations` | `100` | **Target total** iterations. |
| `--num-envs` | `8` | Parallel envs. |
| `--steps-per-env` | `24` | Rollout length per env per iteration. |
| `--device` | `cpu` | Device. |
| `--seed` | `42` | Runner/env seed. |
| `--init-std` | `0.3` | Actor Gaussian initial std. |
| `--entropy-coef` | `0.001` | Entropy bonus. |
| `--learning-rate` | `3e-4` | Adam learning rate. |
| `--num-learning-epochs` | `5` | PPO epochs per update. |
| `--num-mini-batches` | `4` | Minibatches per epoch. |
| `--std-fine` | `0.1` | Success fine kernel override. |
| `--distance-weight` | `0.1` | Success distance-term override. |
| `--self-collision-weight` | `0.5` | Collision penalty magnitude. |
| `--fixed-target` | off | Switch command to fixed target. |
| `--resume` | `None` | Full runner checkpoint to resume from. |

### `evaluate_policy.py` / `evaluate_objective.py`

| Flag | Default (`evaluate_policy` / `evaluate_objective`) | Meaning |
| --- | --- | --- |
| `--checkpoint` | required | Checkpoint path. |
| `--objective` | `success` (`evaluate_objective` only) | Which objective's env/reward to load. |
| `--steps` | `150` / `150` | Rollout horizon. |
| `--num-envs` | `4` / `8` | Parallel envs. |
| `--device` | `cpu` / `cpu` | Device. |
| `--seed` | `42` / `42` | Env seed. |
| `--fixed-target` | off / off | Use fixed target instead of random box. |

### `view_policy.py` / `smoke_test_env.py`

| Script / flag | Default | Meaning |
| --- | --- | --- |
| `view_policy.py --checkpoint-dir` | required | Directory scanned by the GUI checkpoint selector. |
| `view_policy.py --checkpoint` | latest in dir | Explicit checkpoint to load at startup. |
| `view_policy.py --device` | `cpu` | Device. |
| `view_policy.py --port` | `8080` | Viser HTTP port. |
| `view_policy.py --random-target` | off | Resample target each episode; without it target is fixed. |
| `smoke_test_env.py --device` | `cuda:0` | Must pass `--device cpu` on this machine. |
| `smoke_test_env.py --num-envs` | `8` | Parallel envs. |
| `smoke_test_env.py --steps` | `100` | Rollout length per condition. |

---

## 19. Tensor shapes through the pipeline

| Stage / object | Shape | Notes |
| --- | --- | --- |
| Actor observation | `[B, 24]` | 6+6+3+3+6 as described in §3.3. |
| Critic observation | `[B, 24]` | Same as actor in the current env; no privileged state. |
| Action | `[B, 6]` | Joint-position offset, scaled by `ACTION_SCALE`. |
| IK demo `obs` | `[N, 24]` | Only collision-free steps are kept. |
| IK demo `actions` | `[N, 6]` | `(q_goal - q_home) / ACTION_SCALE`. |
| IK demo `target_pos_b`, `joint_pos`, `expert_joint_goal` | `[N, 3]`, `[N, 6]`, `[N, 6]` | Saved for debugging/inspection. |
| IK demo `ik_error` | `[N]` | Final position error of the DLS solve. |
| BC DataLoader batch | `[256, 24]` → `[256, 6]` | MSE between actor output and expert action. |
| Gate reward vector | `[B, 1]` | Gate env has one active reward term (success also has collision penalty). |
| Full MOMDP reward vector | `[B, 3]` | Only in `smoke_test_env.py` / future MORL env, order `success, energy, smooth`. |
| Stock PPO rollout rewards | `[T, E, 1]` | `T=24`, `E=8` defaults. |
| GCR-PPO rollout rewards | `[T, E, 3]` | What the vendored runner expects when `multihead=True`. |
| GCR-PPO critic output | `[B, 3]` | One value head per objective. |
| GCR-PPO component advantages | `[T, E, 3]` | Centered and scaled by `kappa`; `advantages` is the normalised sum for legacy paths. |
| Deterministic eval `TensorDict` | `[E, 24]` | Only the `"actor"` group is passed to the policy. |
| Viewer | `[1, 24]` → `[1, 6]` | Single env, clean observations. |

With the gate defaults, one PPO iteration collects `24 × 8 = 192` transitions. The energy/smooth 100-iteration runs therefore used **19,200 transitions**; the 300-iteration success finetune used **57,600**.

---

## 20. Environment step lifecycle

What happens on each `env.reset()` / `env.step(action)`:

1. **Reset events**
   - `reset_base`: root pose/velocity ranges are empty, so each env origin stays fixed.
   - `reset_robot_joints`: joint position and velocity offsets are zero, so the robot starts at the `home` keyframe.
   - `ReachingCommand._resample_command`: clears `episode_success`, samples the target (fixed or uniform box), and offsets it by `env_origins[env_ids]`.
2. **Observation computation**
   - `joint_pos_rel`, `joint_vel_rel`, `target_pos_b`, `ee_to_target_b`, `last_action`.
   - Actor group gets uniform noise during training; critic group never does.
3. **Action application**
   - `RateLimitedJointPositionActionCfg` converts the 6-dim action into a joint position target around `default_joint_pos`, then optionally clamps how far that applied target may move this step: `max_delta = max_joint_velocity_rad_s * step_dt`.
   - The raw policy action is preserved for the `actions` observation; only the applied target is rate-limited.
   - The physics advances 4 substeps of `0.005 s` per `0.02 s` policy step.
4. **Command metrics**
   - `position_error = ||target_pos - site_pos_w||`.
   - `at_goal = error < 0.05`.
   - `episode_success` follows `success_mode`: `ever` (sticky), `final` (default; terminal frame), or `dwell` (20 consecutive in-goal steps).
5. **Reward computation**
   - `RewardManager.compute(dt)` evaluates active terms, applies weight and optional `dt` scaling, sums into `reward_buf`, and writes the unscaled rate into `_step_reward`.
   - Gate configs set `scale_rewards_by_dt=False`, so `reward_buf` equals the raw weighted term.
   - `get_reward_vector(env)` reads `_step_reward` and reapplies the correct scale.
6. **Termination**
   - Only `time_out` at 300 policy steps (6 s). No safety termination.
7. **Eval/viewer difference**
   - `play=True` disables observation corruption and is used for all deterministic checks and visual confirmation.

---

## 21. GCR-PPO integration map (concrete)

The vendored code in `algorithms/rsl_rl_gcr_ppo/` is already multi-head; here is exactly what it expects and what still has to be adapted.

### 21.1 What the vendored runner expects

From `rsl_rl/runners/on_policy_runner.py`:

- construct with `multihead=True`, plus optional `pcgrad=True`, `pcgradfull=False`;
- env must expose either `env.unwrapped.reward_components` or `env.unwrapped.cfg.reward_components` → set to **3**;
- env must expose `reward_component_names` → `["success", "energy", "smooth"]`;
- env must expose `reward_component_task_rew` → `["success"]` so energy/smooth are treated as **penalty** heads in PCGrad;
- `env.step()` must return `rewards` with shape `[B, 3]`. The runner does `rewards.sum(dim=1, keepdim=True)` only when `reward_components == 1`; otherwise it passes the vector through;
- `ActorCritic` is constructed with `num_reward_components=3`, so its critic final layer has 3 outputs while the actor still has 6;
- `compute_returns_multi()` and `update_multihead()` are used instead of the scalar paths.

### 21.2 What the algorithm does with the vector

From `rsl_rl/algorithms/ppo.py` and `storage/rollout_storage.py`:

- per-component GAE:
  `δ_c = r_c + (1-done) γ V_c(s') - V_c(s)`, then `A_c = δ_c + (1-done) γ λ A_c`;
- advantages are centered per component, then multiplied by a scalar
  `kappa = 1 / sqrt(Var(Σ_c X_c))`, preserving the relative scale of the three components;
- per-component surrogate losses are `max(-A_c · ratio, -A_c · clip(ratio))` and summed;
- value loss is summed across the 3 heads;
- with PCGrad, gradients are computed separately for each surrogate head via `torch.autograd.grad`, then:
  - task heads (`success`) are projected against other task heads when gradients conflict (`dot < 0`);
  - penalty heads (`energy`, `smooth`) are projected against task heads only;
  - projected gradients are summed, value and entropy gradients are added separately, then `clip_grad_norm_(..., 1.0)` and AdamW step.

TensorBoard scalars already exist for `Loss/ValueLoss/Component_<name>`, `Loss/SurrogateLoss/Component_<name>`, `Advantage/Head_<name>`, and gradient-norm/angle diagnostics.

### 21.3 Adapter work still required

1. **Vector-reward wrapper.** mjlab's `RslRlVecEnvWrapper` currently returns a scalar reward. Add a thin wrapper that returns `torch.cat([get_reward_vector(env)], dim=-1)` shaped `[B, 3]` as the `rewards` field, while keeping the mjlab env internals untouched.
2. **Config plumbing.** Expose `reward_components`, `reward_component_names`, `reward_component_task_rew`, `multihead`, `pcgrad`, `pcgradfull` in a new MORL runner config builder (do not overload the single-objective `make_runner_cfg`).
3. **Preference conditioning.** The vendored runner has no `λ`. `docs/momdp_spec.md` specifies `Ω` and `I(λ)=λ^p`; we still need to decide whether to:
   - append `λ` to actor+critic observations (`24 → 27`), or
   - condition only the critic, or
   - use a separate learned conditioning module.
   Appending to the actor breaks direct loading of the 24-input BC checkpoint, so either re-run BC with λ-augmented observations or add a zero-initialised projection that maps the old 24-dim actor into the new input space.
4. **Checkpoint compatibility.** The BC actor weights are compatible with the new actor **only if the input dimension stays 24**. The single-objective critic has 1 output and is not compatible with the 3-head critic. Plan to load actor-only and randomly initialise the critic.
5. **Reward-scale sanity.** The GCR `kappa` normalises advantage ratios, but each value head still regresses its own raw reward scale. Keep `acc_scale=1e4` and `scale_rewards_by_dt=False` until curves show a reason to change.
6. **Evaluation.** Add fixed-preference evaluations (e.g. `λ = (1,0,0)`, `(0,1,0)`, `(0,0,1)`, `(1/3,1/3,1/3)`) and report all three objective returns plus the success gate, before claiming a MORL baseline. **Done (2026-12-02):** `evaluate_morl.py` runs exactly this set, logs EE speed and self-collision, and can write JSON rows for hypervolume.

---

## 22. CMDP safety specification detail

From `docs/momdp_spec.md` (specified, **not implemented**):

| Bound | Value | Source status |
| --- | --- | --- |
| EE velocity | `< 0.43 m/s` | Confirmed: Chi et al., RSS 2023, *Diffusion Policy*, arXiv 2303.04137, Appendix D.0.1. |
| Table clearance | `≥ 1 cm above table` | Confirmed: same source. |
| Control rate | `125 Hz EE-space, interpolated from 10 Hz command` | Confirmed: same source. |
| Collision margin `D_safe` | `0.05 m`, static v1 | **Our own design choice**, not from a cited paper. |

`D_safe` rationale from the spec:

- POVNav (Pushp et al.) defines the constraint only symbolically as `d(s_t, O_t) ≥ D_safe` and computes the margin at runtime from robot geometry/camera parameters; it does **not** contain a fixed numeric constant.
- The D456 camera's stated depth accuracy is `< 2%` at `4 m`; inside the UR5e workspace (< 1 m) noise is only a few millimetres, so sensor noise is not the binding constraint.
- `0.05 m` is a conservative starting point with headroom above noise.
- Planned refinement: `D_safe(v) = D_min + k·v` after real stopping-distance measurements; this should be flagged in the paper as **our contribution**, not inherited.

Current implementation status: only the soft self-collision penalty exists. No EE-velocity constraint, table-clearance constraint, or `D_safe` margin is enforced in training or evaluation.

---

## 23. Attribution and design-provenance notes

- `algorithms/rsl_rl_gcr_ppo/` is vendored from rsl_rl (ETH Zurich / NVIDIA), BSD-3-Clause, with `LICENSE` and `NOTICE.md` preserved.
- The multi-head critic, vector-return storage, and PCGrad code are from that vendored implementation; we have **not** authored or modified those algorithms yet.
- Reward formulas in `mdp/rewards.py` are explicitly our design, following mjlab manipulation reward conventions. `docs/momdp_spec.md` labels them "proposed, not yet paper-verified" and says to sanity-check them against de Heuvel et al. (IROS 2025) and He et al. (PRC-CMORL, Neurocomputing 2023) before finalising.
- The preference-simplex convention matches MORL-Baselines / de Heuvel et al.; the power transform `I(λ)=λ^p` is our empirical choice, not paper-derived.
- `D_safe = 0.05 m` is our own design choice; cited velocity/clearance bounds are from Diffusion Policy.

---

## 24. Open decisions before the MORL baseline

| Decision | Revised leaning (after external review) | Why it matters |
| --- | --- | --- |
| Preference sampling | Dirichlet `α≈0.5`, ~10% vertex/edge samples, sampled per env at reset by a `PreferenceCommand`; HER-over-preferences later. | `α=1` rarely visits simplex extremes; per-reset sampling puts λ into observations automatically. |
| Power transform `p` in `I(λ)=λ^p` | `p=1` first. Label it as **our on-policy adaptation**; the paper's form is a Q-learning interpolator. Defer angle loss to M3. | Avoid misattributing the transform to PD-MORL when used in actor-critic. |
| Where to inject `λ` | **Actor and critic, 24→27.** Zero-initialise the new first-layer λ columns so the BC checkpoint still loads and behaves identically at step 0. | A critic-only actor cannot see λ, so it is one policy and cannot produce a Pareto front. |
| Per-head loss weights | Normalise each head's advantage first, then weight by `w_c = λ_c^p / Σλ^p`, then apply `kappa` to the weighted sum. | Vendored GCR-PPO sums head surrogates with equal weights and has no λ at all. |
| Task vs penalty heads | `success` task; `energy`, `smooth` penalties. | Matches PCGrad `reward_component_task_rew` semantics. |
| Reward scaling | Measure the BC policy's 3-vector return and rescale each objective to O(1) at that operating point; keep `acc_scale=1e4`, `scale_rewards_by_dt=False`. | Random-action energy ≈ −180/step and smooth ≈ −16 while success ≤ 1; `kappa` preserves ratios, so energy would dominate the gradient. Same bug class as `acc_scale`. |
| Training throughput | Move to cloud GPU with 2048+ envs before blaming the reward. 8×24=192 transitions/iter (~19k per 100 iters) is sample starvation on CPU. | mjlab/Warp is built for thousands of GPU envs. |
| BC→PPO regression diagnosis | Test a critic warm-up with the actor frozen for ~50 iters; a randomly initialised critic may be corrupting the actor. | The earlier "BC solution is already good" explanation is not the only candidate. |
| Safety | Defer Lagrangian to M3. Do **not** add collision as a 4th head; fold the `-0.5` penalty into the success component and log violations as a separate cost signal. | A fourth head would pollute hypervolume; the separate cost can feed M3's constraint. |
| Evaluation | 15-point simplex grid at step 0.25, 5 fixed seeds, ≥64 full-length episodes per λ; HV normalised by nadir/ideal. Log success rate, 3 returns, HV, violation rate. | Four λ's are a sanity check, not a front. `150` steps is 3 s, not a full episode. |
| Baseline set | Replace Envelope (DQN/discrete in MORL-Baselines, incompatible with 6-D continuous actions) with CAPQL if available, plus a scalarized-PPO λ-grid. Keep PGMORL with a gym/numpy vector-reward wrapper. | Envelope cannot run on continuous joint targets. |
| Implementation API | Subclass the **installed** rsl_rl/mjlab classes; do not emulate the vendored `ActorCritic` API. | Installed side is TensorDict/`RslRlModelCfg`; vendored side is older `ActorCritic`. |
| Ordering | GPU MLP MORL static → dynamic target → obstacle/table → vision. Benchmark `CameraSensorCfg` depth throughput at 256 envs first; if infeasible, distil a state teacher into a DP3 student. | Keeps the MLP fallback viable and decides vision feasibility empirically. |
| Real-robot risk | Measure BC's EE speed against `0.43 m/s` now; `ACTION_SCALE=1.0 rad` implies large per-step joint jumps. Add a rate limiter/servo-speed cap before deployment. | Likely violates the cited safety bound despite zero self-collisions in sim. |

---

## 25. Mapping this work to the 4-month plan

The user-provided plan now lives at `docs/4-month-plan.md` and is committed to the repo (it was previously matched by a `.gitignore` personal-notes rule; that rule is now overridden for this file at the user's request). It is the authoritative schedule; `docs/momdp_spec.md` is the technical companion for objectives/preferences/safety. Here is where the current checkout actually stands against it.

| Plan phase / week | Planned deliverable | Current status in this repo |
| --- | --- | --- |
| **M1 W1** (sim) | Clone GCR-PPO fork; load UR5 + RGB-D; verify joint control + rendering | **Partial (sim only).** GCR-PPO vendored (`74f395e`), UR5 entity/MJCF + Viser rendering + joint control working. No RGB-D camera. |
| **M1 W1** (real) | Bring up real UR5 + RGB-D, E-stop check | Not started in this checkout. |
| **M1 W2** (sim/real) | Camera-to-robot calibration + hand-eye | Not started. |
| **M1 W3** (sim/real) | Depth → point cloud → FPS 512 pts → DP3 forward pass | Not started; observations are proprioceptive only. |
| **M1 W4** | Visual PPO >90% success; first real deployment | Not started. The success gate we passed is **proprioceptive IK→BC**, not visual PPO. |
| **M2 W1** | Define MOMDP, vector rewards, Ω, CMDP safety bounds | **Done on paper + sim.** `docs/momdp_spec.md`, 3 reward terms, vector-reward helper, Ω specified. CMDP values specified but not enforced. |
| **M2 W2** | Reward functions learnable by single-objective PPO; dynamic variants; real trajectories | **Sim gates done; dynamic/real missing.** Success/energy/smooth learnability validated (§5). No moving-obstacle/moving-target variant; no real trajectory recording. |
| **M2 W2** (demo fallback) | Scripted / auto-generated trajectories | **Done in sim.** Closed-loop IK demo generation replaces teleop and is the documented fallback under the plan's demo-bottleneck guardrail. |
| **M2 W3** | Multi-head critic + component-wise GAE + ratio-preserving advantage normalisation | **Code vendored, not integrated.** `compute_returns_multi`, `kappa`, and `update_multihead` exist in `algorithms/rsl_rl_gcr_ppo/`; adapter plan in §21. No per-head convergence curve yet. |
| **M2 W4** | Asymmetric PCGrad; compare vs scalarized-PPO on hypervolume | **Code vendored, not integrated.** `apply_pcgrad` and task/penalty masks exist; no hypervolume evaluation yet. Scalarized-PPO comparison so far is only the single-objective gate sweep. |
| **M3 W1** | Preference conditioning with `I(λ)=λ^p` + angle loss | Not started; open decisions in §24. |
| **M3 W2** | Preference-conditioned diffusion policy, DP3 backbone, receding horizon | Not started. MLP actor is the only policy backbone so far. |
| **M3 W3** | CMDP safety layer (collision/velocity/workspace) | Not started; only the soft self-collision penalty exists. |
| **M3 W4** | Full pipeline + real static deployment | Not started. |
| **M4 W1–W4** | Pareto experiments, 2 ablations, sim-to-real, paper submission | Not started. |

### Current position relative to the plan

We are effectively at **Month 2 Weeks 1–2 complete**, with **Month 2 Weeks 3–4 as the immediate next work**. The next action — wiring GCR-PPO to the vector reward — is exactly the M2 W3 deliverable.

### Deliberate deviations so far

- **Proprioceptive before visual.** We validated the MOMDP with a 24-dim proprioceptive observation instead of starting with DP3. This matches the plan's risk guardrail that the MLP actor can ship first and diffusion can be swapped later, but it means M1's visual-PPO/real-deployment milestone is still outstanding.
- **mjlab, not IsaacLab.** The plan names IsaacLab; this checkout uses mjlab/MuJoCo-Warp on CPU. The vendored GCR-PPO is rsl_rl-based, so the adapter path is still viable (§21).
- **Static reaching only.** Dynamic target/obstacle variants from M2 W2 are specified but not implemented.
- **IK demos instead of teleop/DP3 demos.** This satisfies the demo-bottleneck guardrail and already supplies the BC baseline.
- **No real-robot track yet.** All results are sim/CPU with fixed seeds.

### Plan guardrails already relevant

- **Demo bottleneck:** mitigated — IK demos are scripted and already produced the passing BC checkpoint.
- **Diffusion slips:** fallback is explicit — ship the MLP actor first; it is already working.
- **Hardware stalls:** sim-only is acceptable for the paper; real UR5 is supplementary.
- **Never reimplement baselines:** PGMORL should be run from MORL-Baselines v1.1.0 via a vector-reward gym wrapper. **Envelope is DQN/discrete-action only there and cannot run on our 6-D continuous actions**; use CAPQL (verify availability in the installed MORL-Baselines version) and/or our own scalarized-PPO λ-grid instead.
- **Metric priority:** hypervolume first; keep safety-violation rate; drop sparsity/entropy only if GPU time is tight.

### Venue target

- Post **arXiv** first to establish priority.
- Primary target: **IEEE RA-L**, rolling monthly, 3–4 month decision window.

---

## 26. External review flags and revised implementation plan

An external review of this README and `docs/4-month-plan.md` (Claude, 2026-12-01) flagged seven plan-changing issues. The user-provided plan file is unchanged; this section records the **revised engineering decisions** that supersede the earlier leanings where they conflict.

### 26.1 Flags that change the plan

| # | Flag | Consequence |
| --- | --- | --- |
| 1 | Critic-only λ cannot produce a front: an actor that cannot see λ is one policy. Vendored GCR-PPO also has no λ and sums head surrogates with equal weights. | Actor **and** critic take λ (24→27); add explicit per-head weights `w_c`. |
| 2 | PPO plateaus are likely sample starvation (8×24=192 transitions/iter, ~19k per 100 iters on CPU). BC→PPO regression may be a randomly initialised critic corrupting the actor. | Move training to cloud GPU with 2048+ envs; test actor-frozen critic warm-up (~50 iters) before blaming the reward. |
| 3 | MORL-Baselines Envelope is DQN-based/discrete-only, incompatible with 6-D continuous joint targets. PGMORL expects a gym env with numpy vector rewards. | Replace Envelope with CAPQL (verify version) and/or scalarized-PPO λ-grid; budget a PGMORL wrapper and slow throughput. |
| 4 | Reward scales at random-action operating point: energy ≈ −180, smooth ≈ −16, success ≤ 1. `kappa` preserves ratios, so energy dominates gradients. | Measure the BC policy's 3-vector return and rescale each objective to O(1) there — same bug class as `acc_scale`. |
| 5 | `ACTION_SCALE = 1.0 rad` permits 1 rad joint jumps; BC EE speed likely violates the cited `0.43 m/s` bound. | Measure BC EE speed now; add a rate limiter / servo-speed cap before real deployment. |
| 6 | `150 steps × 0.02 s = 3 s`, not "~30 s"; it is half the 6 s episode. | Use full 300-step episodes for all hypervolume returns. |
| 7 | M1 vision and real milestones are still open. | Deploy the 24-D BC policy on the real UR5e early; it is nearly free and closes the real track. |

### 26.2 Revised wiring order

0. **Diff installed vs vendored rsl_rl** (`ppo.py`, `rollout_storage.py`, model classes). The installed side is the TensorDict / `RslRlModelCfg` API; the vendored side uses the older `ActorCritic`. Do **not** emulate the old API — port GCR's logic into subclasses of the installed classes (`MultiHeadPPO(PPO)` plus an `MjlabOnPolicyRunner` subclass) under a new `sim/ur5e_mjlab/morl/`.
1. **`MoVecEnvWrapper(RslRlVecEnvWrapper)`**: override `step` to return `get_reward_vector(env)` as `[B,3]`; expose `reward_component_names` and `reward_component_task_rew`.
2. **Unit tests before any training** (`tests/test_morl_gae.py`):
   - identical reward on all heads ⇒ per-head GAE equals scalar GAE;
   - `Σ_c A_c` equals GAE of the summed reward with summed values;
   - timeout bootstrap (`rewards += γ·V·time_outs`) broadcasts over `[B,3]`;
   - logger episode-reward sums are correct.
3. **Multi-head critic only**, fixed weights, no PCGrad, no λ; compare against scalar PPO.
4. **PCGrad** on/off.
5. **λ conditioning** (below).

Load the BC actor only; use a fresh 3-head critic with a warm-up.

**Step 0 verification (2026-12-01):** confirmed on the installed environment. `rsl_rl` resolves to the uv cache at `/home/rahat/.cache/uv/archive-v0/Qzp1xH8b6r32h43H00Yge/.../rsl_rl/`. `rsl_rl.modules` exposes `MLP`, `CNN`, `RNN`, `GaussianDistribution`, etc. — **no `ActorCritic`**. Installed signatures are `PPO(actor: MLPModel, critic: MLPModel, storage: RolloutStorage, ...)`, `RolloutStorage(training_type, num_envs, num_transitions_per_env, obs: TensorDict, actions_shape, ...)`, and `OnPolicyRunner(env, train_cfg, log_dir=None, device="cpu")`. The repo currently uses mjlab's `MjlabOnPolicyRunner` with `RslRlOnPolicyRunnerCfg` and `RslRlVecEnvWrapper`. The review's advice to subclass the installed API and not emulate the vendored one is confirmed.

### 26.3 Revised preference conditioning

- Actor and critic inputs go `24 → 27`; zero-initialise the new λ columns in the first layer so `model_0.pt` loads and behaves identically at step 0.
- A `PreferenceCommand` samples λ per env at reset and holds it for the episode, so it enters observations automatically. Sample Dirichlet `α≈0.5` plus ~10% vertex/edge samples (`α=1` rarely reaches extremes).
- Normalise each head's advantage first, then weight by `w_c = λ_c^p / Σλ^p`, then apply `kappa` to the weighted sum. Start `p=1`.
- The paper's `I(λ)=λ^p` is an interpolator for Q-learning targets; in on-policy actor-critic it is **our adaptation** and must be labelled as such. Defer the angle loss to M3.

### 26.4 Revised evaluation protocol

- All components are already maximise-form; no sign flip. Per-episode returns: `(J_success, J_energy, J_smooth)`.
- Normalise each axis to `[0,1]` using nadir (worst of zero/random policies) and ideal (best single-objective policy); compute HV in the unit cube with `pymoo.indicators.hv` or MORL-Baselines' indicator.
- A 4-λ check is a sanity check, not a front: use the 15-point simplex grid at step `0.25`, ≥64 full-length episodes per λ, 5 fixed seeds.
- Log in order: success rate, 3 returns, HV, violation rate (self-collision now; EE speed and clearance later).

### 26.5 Revised ordering and minimal paper set

Order: (1) GPU + MLP MORL on static; (2) dynamic target (cheap, privileged state fine); (3) obstacle/table geometry; (4) vision. Benchmark `CameraSensorCfg` depth throughput at 256 envs before committing to vision-PPO; if infeasible, train a state teacher and distil into a DP3 student by BC/DAgger.

Minimum RA-L set: fronts (HV, 3 seeds) on static and moving-target; baselines PGMORL, CAPQL or scalarized-PPO grid, single-objective policy; the 2 planned ablations; a real λ-sweep.

### 26.6 Safety revision

Defer the Lagrangian to M3. Do **not** add collision as a 4th head. Fold the existing `-0.5` penalty into the success component so `vector.sum == reward_buf` still holds, and log violations as a separate cost signal that M3 can reuse as the constraint cost.

### 26.7 Definition of done for M2 W3/W4

Proposed commands:

```bash
uv run --with mjlab python smoke_test_env.py --device cpu
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_morl_gae.py tests/test_morl_ppo.py -q
uv run --with mjlab python train_morl.py --fixed-lambda 1 0 0 --device cuda:0 --num-envs 2048 --bc-checkpoint ...
uv run --with mjlab python evaluate_morl.py --checkpoint ... --lambda-grid simplex4 --episodes 64 --seeds 42 43 44 45 46
```

Pass criteria:

- GAE tests and smoke test pass.
- Per-head value loss decreases; explained variance `> 0.8` on each head.
- `λ=(1,0,0)` keeps success `≥ 0.95` from the BC init, with no regression.
- `λ=(0,1,0)` and `(0,0,1)` beat BC on their own objective; the center falls between them.
- With 5 λ's × 3 seeds per method, `HV(multihead+PCGrad) ≥ HV(scalarized)` within seed std. Report mean±std; do not promise the paper's 4.55% class gain.

---

## 27. External review round 2 — confirmed implementation contract

A second review round resolved the open design questions from §26. These are now the implementation contract; they supersede earlier leanings where they differ.

### 27.1 Wrapper, storage, and runner contract

- **Option (a)** for storage: subclass `RolloutStorage` as `MultiHeadRolloutStorage`, with `rewards`, `values`, `returns`, and `advantages` shaped `[T, E, 3]`. Override `__init__`, `add_transition`, the compute-returns path, and the generator.
- **Do not touch the runner's reward path.** `MoVecEnvWrapper` returns the scalar `reward_buf` as `rewards`, so logging/episode sums stay unchanged, and puts the vector in `extras["reward_vec"]`.
- `MultiHeadPPO.process_env_step` reads `extras["reward_vec"]` and applies the time-out bootstrap per head.
- Checkpointing is unaffected because storage is never saved; only actor, critic, and optimizer state are.
- Option (b) (parallel buffers) was rejected: it duplicates generator logic and drifts from the stock path.

Local verification (2026-12-01): installed `PPO.process_env_step(self, obs, rewards, dones, extras)` does receive `extras`; the runner calls `self.alg.process_env_step(obs, rewards, dones, extras)` and then `self.logger.process_env_step(rewards, dones, extras, ...)`. `RslRlVecEnvWrapper.step` returns `(TensorDict, rew, dones, extras)` and injects `extras["time_outs"] = truncated`, so `reward_vec` can ride along.

### 27.2 BC checkpoint conversion (24 → 27)

- Use an offline one-shot `convert_bc_checkpoint.py`, not a runtime wrapper.
- Load `model_0.pt`, locate the actor's first-layer weight `[128, 24]`, `cat` zeros `[128, 3]`, and save back in runner format.
- Append λ as the **last 3 observation dims** so the columns line up.
- If empirical observation normalisation is enabled, extend its mean/std too (0 and 1 for λ).
- The critic stays fresh: 27 inputs, 3 outputs.

### 27.3 Advantage and loss math

1. Normalise each head per batch: `Â_c = (A_c - mean(A_c)) / std(A_c)`.
2. Weighted advantage: `A = Σ_c w_c Â_c`, with `w_c = λ_c^p / Σ_c λ_c^p`.
3. Ratio-preserving scale: `κ = 1 / std(A)` on the **weighted** sum; `Ã = κ A`.
4. **Value loss is unweighted.** Each value head regresses its own return for every λ, so the critic learns all heads everywhere.
5. Without PCGrad: a single clipped surrogate on `Ã`. This is the scalar-PPO-with-weighted-advantage baseline.
6. With PCGrad: per-head loss `L_c = w_c κ · surrogate(Â_c)`; project gradients, then sum.

Per-head normalisation means λ weights normalised advantages, not raw returns. Pareto interpretation and the value heads still depend on raw scale, so the fixed rescaling in §27.6 is still required.

### 27.4 PCGrad

- Override `update()` only; keep the optimizer, adaptive-KL schedule (it edits `param_groups` lr), and clipped value loss.
- Per head: `torch.autograd.grad(L_c, actor_params, retain_graph=True, allow_unused=True)`, flatten, project, write to `p.grad`.
- Surrogate gradients only touch actor parameters, so PCGrad is cheap.
- Do the critic value loss with a separate `.backward()`, then entropy, then `clip_grad_norm_` and `step()`.
- Compute KL as in the stock path.
- At a vertex λ, `w=0` for the other heads, so PCGrad is a no-op there. That is expected.

**Implemented as** `MultiHeadPPO._apply_pcgrad` in `morl/ppo.py`, using the vendored GCR-PPO priority mask: `success` is a task head and the other two are penalties, so task heads skip projections against penalties while penalties project against task heads. `pcgrad_full=True` treats all heads as tasks. The projection order is randomised per mini-batch, matching the reference.

### 27.5 λ injection

- `PreferenceCommand` plus mjlab's built-in command observation term (`generated_commands` if available) in **both** actor and critic groups. Duplicate terms across groups are fine because each group has its own term cfgs.
- No noise on λ.
- Resampling time larger than the episode length, as with the reach command.
- Add a `fixed_lambda` option/setter for evaluation.
- Do **not** override `get_observations()`.

### 27.6 Fixed reward rescaling

- Use **fixed constants** `s_c` chosen once. Dynamic normalisation is non-stationary and breaks the critics.
- Measure the BC policy's per-step magnitude on each objective over full 300-step episodes, round `s_c` to a power of 10, check against the random-action scale, and document it.
- Apply `1/s_c` as the **reward term weight**, not inside `get_reward_vector`. Then `vector.sum == reward_buf` still holds with no helper change.
- Fold the `-0.5` collision penalty into the success term **before** scaling. The returned vector then carries penalised success; it is ~0 for BC, so the success scale is unaffected.

### 27.7 EE speed, action limits, and the real robot

- **Sim:** log EE speed as a metric, not a reward. Check whether `robot.data` exposes site linear velocity; otherwise finite-difference `ee_pos_w` at `dt=0.02`. Report max and p95 per episode in `evaluate_objective.py`. This later becomes the M3 cost signal in `extras["cost"]`.
- **Real:** use a joint-velocity cap on the command (servoJ or MoveIt Servo), with the UR tool-speed limit as a hard backstop. Joint speed ≈ `v/r`; at ~`0.85 m` reach, `0.43 m/s` ≈ `0.5 rad/s`, so cap shoulder and elbow near `0.5 rad/s`; wrist joints tolerate more.
- `0.43 m/s` is the Diffusion Policy rig setting, not a UR specification.
- **Apply the same action-delta limit in sim**, otherwise the policy exploits unlimited targets and the sim-to-real gap grows. With `ACTION_SCALE=1 rad` and `0.02 s` steps, the current policy can command ~`50 rad/s` of target motion.

**Measured 2026-12-02** (300 steps = 6 s, 8 envs, CPU, `play=True`, random targets). `robot.data.site_lin_vel_w` exists, so speed is read directly rather than finite-differenced:

| Checkpoint | Min position error (mean / max) | Episode success | EE speed max | EE speed p95 |
| --- | ---: | ---: | ---: | ---: |
| BC success actor (24-D) | `0.0080 / 0.0147 m` | `1.00` | `4.94 m/s` | `1.03 m/s` |
| Converted BC actor, λ=(1,0,0) (27-D) | `0.0103 / 0.0272 m` | `1.00` | `5.02 m/s` | `1.00 m/s` |

Both pass the `0.05 m` success gate, but p95 EE speed is ~2.3× the cited `0.43 m/s` rig bound and the max is ~11×. The max is the initial reach transient; the p95 is still above the bound.

**Implemented 2026-12-02.** `RateLimitedJointPositionActionCfg` (in `mdp/actions.py`) clamps the applied joint target by `max_joint_velocity_rad_s * step_dt` while leaving the raw policy action unchanged for the `actions` observation. It is available through `--action-rate-limit RAD_S` in the training, demo, evaluation, and viewer scripts. The default remains `None` so old checkpoints keep their original dynamics; new training should use the selected cap.

Measured BC eval-only table (same checkpoint, 299 recorded steps, 8 envs, random targets, `--success-mode final`):

| Joint cap (rad/s) | Final error | Final success | Dwell-20 success | Time to first goal | EE speed max | EE speed p95 | Self-collision |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unlimited | `0.0087 m` | `1.00` | `1.00` | `0.59 s` | `4.94 m/s` | `1.03 m/s` | `0.00` |
| `3.0` | `0.0087 m` | `1.00` | — | `0.92 s` | `1.49 m/s` | `1.16 m/s` | `0.00` |
| `1.5` | `0.0087 m` | `1.00` | — | `1.41 s` | `0.91 m/s` | `0.79 m/s` | `0.00` |
| `1.0` | `0.0087 m` | `1.00` | — | `1.93 s` | `0.71 m/s` | `0.59 m/s` | `0.00` |
| `0.75` | `0.0087 m` | `1.00` | — | `2.48 s` | `0.60 m/s` | `0.47 m/s` | `0.00` |
| **`0.6`** | **`0.0087 m`** | **`1.00`** | **`1.00`** | **`3.04 s`** | **`0.54 m/s`** | **`0.41 m/s`** | **`0.00`** |
| `0.5` | `0.0087 m` | `1.00` | `1.00` | `3.61 s` | `0.48 m/s` | `0.35 m/s` | `0.00` |

`0.6 rad/s` is the loosest tested cap whose p95 EE speed (`0.41 m/s`) is under the `0.43 m/s` rig bound. It still passes final and dwell-20 success with ~3 s of the 6 s episode left, so it is the recommended training cap. The unfiltered `0.0087 m` final error in every row is expected: the BC policy reaches early and holds, so the cap changes the transient, not the settled pose.

**Chosen cap applied end-to-end (2026-12-02).** IK demos were regenerated with the cap and full-length episodes: `/home/rahat/log/rsl_rl/ur5e_demos/random_target_large_lr06.pt` (24 episodes × 300 steps × 8 envs = 57,600 samples, 0 skipped collision steps). BC used the same hyperparameters as the original baseline (40 epochs, batch 256, lr `1e-3`) and wrote `/home/rahat/log/rsl_rl/ur5e_bc/random_target_large_lr06/model_0.pt`. The old 120-step demos were not reused because the limited expert needs ~152 steps to first reach the target, so 120-step recordings truncated before arrival.

The regenerated baseline on the full 6 s episode (16 envs, seeds 42–46) gives final error `0.0186 m`, final and dwell-20 success `0.9625`, EE speed p95 `0.39 m/s` (max `0.58 m/s`), and zero self-collisions. It is slightly less accurate than the unlimited BC (`0.0125 m`) but no longer violates the speed bound; the 3/80 misses are far targets that time out under the cap. Use this checkpoint as the success reference for the MORL runs.

**Objective correlation under the limiter** (per-step, 299 steps × 8 envs = 2,392 samples from the limited BC rollout, full 3-term reward vector):

| Pair | Pearson |
| --- | ---: |
| success reward vs energy | `+0.847` |
| success reward vs smooth | `+0.774` |
| energy vs smooth | `+0.879` |
| energy vs mean \|Δaction\| | `+0.005` |
| smooth vs mean \|Δaction\| | `+0.025` |
| energy vs mean \|Δjerk\| | `-0.446` |

Energy and smooth remain strongly correlated (`0.879`), so the 3-D front is likely effectively 2-D on this task. Action-change is nearly independent, but it is degenerate on BC (mean `|Δaction| = 0.0029`) and can be minimised by a constant policy. Decision: keep `success / energy / smooth` for the first fixed-λ vertex runs, log action-change and jerk as diagnostics, and only replace smooth if the vertex front shows a genuinely independent action-change axis. Do not claim a 3-D front from these correlations alone.

### 27.8 Baselines and hypervolume

- **CAPQL is confirmed** as the continuous-action, multi-policy replacement for Envelope. It conditions policy and Q-networks on the weight vector. CAPQL samples a new weight vector at every environment step and can show occasional training drops.
- CAPQL and PGMORL assume a single gym env with numpy vector rewards and replay/serial rollout. Budget a wrapper and expect much lower throughput than GPU PPO; report sample budgets honestly.
- Locally, `morl_baselines` is **not importable** in the mjlab uv environment (`ModuleNotFoundError`), so install/verify the version and `import morl_baselines.multi_policy.capql.capql` before relying on it.
- **Verified 2026-12-02:** the latest release is `morl-baselines==1.3.0` and it contains both `CAPQL` and `PGMORL`. A normal install fails because `pycddlib==2.1.6` needs `gmp.h`, which is absent and `sudo` needs a password here. Working local recipe: create a Python 3.10 venv with `--system-site-packages` (reuses the system CPU torch), `uv pip install --no-deps morl_baselines-1.3.0-py3-none-any.whl`, then install `pymoo mo-gymnasium wandb`. Both `from morl_baselines.multi_policy.capql.capql import CAPQL` and `from morl_baselines.multi_policy.pgmorl.pgmorl import PGMORL` then import. `pycddlib` is only used by OLS/GPI, so skipping it is safe for these two baselines. On the lab PC, installing `libgmp-dev` is the cleaner fix.
- **Ideal:** best single-objective values (BC for success; energy and smooth checkpoints for the other axes).
- **Nadir:** worst of `{zero, random, hold-home}` per axis.
- Fix ideal/nadir once and reuse for **all** methods. Never derive them from our own λ-grid.
- Normalise to `[0,1]` with nadir=0, ideal=1, and use reference point `(-0.1, -0.1, -0.1)` in normalised space so the nadir still contributes volume.
- If an axis has no known nadir, take the minimum over all methods' evaluated episodes, then freeze it.

### 27.9 Explained variance

Implemented in `MultiHeadPPO.compute_returns` (per head, `1 - Var(R_c - V_c) / Var(R_c)` over each rollout batch, computed from the returns before the update) and routed to TensorBoard as `Metrics/explained_variance_*` by `MorlLogger` in `morl/runner.py`. It is deliberately computed before the update so a head that fails to learn is visible live rather than only post-hoc.

### 27.10 Order of work

1. **Done (2026-12-02):** `MoVecEnvWrapper` in `morl/vec_env.py`, vector-GAE helpers in `morl/gae.py`, and `tests/test_morl_gae.py`. Tests cover identical-head/scalar equivalence, `Σ_c A_c` vs GAE-of-sum, per-head timeout bootstrap, and wrapper scalar/vector consistency. Run from `sim/ur5e_mjlab/`:

   ```bash
   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_morl_gae.py -q
   # 4 passed
   ```

   `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is required on this machine because the system ROS `launch_testing` pytest plugin is incompatible with the pytest version in the uv env. The plugin is irrelevant to these tests.
2. **Done (2026-12-02):** `MultiHeadRolloutStorage` + `MultiHeadPPO`, fixed weights, no PCGrad.
   - `morl/storage.py` subclasses the installed `RolloutStorage` and widens only `rewards`, `values`, `returns`, and `advantages` to `[T,E,3]`; `dones`, actions, and log-probs keep stock shapes. `add_transition` rejects the wrong reward/value width instead of broadcasting.
   - `morl/ppo.py` subclasses the installed `PPO`, reads `extras["reward_vec"]`, applies the timeout bootstrap per head, computes per-head GAE, and implements the §27.3 math: per-head advantage normalisation, fixed weights `w`, then `κ=1/std(A)` on the weighted sum. Value loss is unweighted. Per-head value loss and explained variance are logged.
   - `morl/config.py` builds the three-term env with fixed reward-term weights and a runner whose algorithm is `morl:MultiHeadPPO`. `train_morl.py` is the CLI entry point and can load a BC actor only.
   - `tests/test_morl_ppo.py` covers the `[T,E,3]` buffers + generator, the fixed-scale env/vector identity, and one real PPO iteration with a 3-output critic.

   ```bash
   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_morl_gae.py tests/test_morl_ppo.py -q
   # 7 passed
   ```

3. **Done (2026-12-02):** checkpoint converter + `PreferenceCommand` + λ conditioning.
   - `mdp/preferences.py` adds `PreferenceCommand`: per-episode Dirichlet(α=0.5) λ with a 10% vertex/edge override, no noise, a 10× episode resampling interval, and `set_fixed_lambda()` for evaluation. `make_morl_env_cfg(preference=True)` registers it and appends `generated_commands` as the **last three** dims of both actor and critic observations (24 → 27).
   - `convert_bc_checkpoint.py` widens the BC actor's first layer `[128,24] → [128,27]` with zero columns and writes a runner-format checkpoint containing only the actor (critic/optimizer are built fresh). The conversion is verified by reloading and checking the original columns are unchanged and the λ columns are exactly zero.
   - `MultiHeadPPO` gains `use_preferences` and `preference_power`. With `use_preferences=True` it reads λ from the last three actor dims per sample and computes `w_c = λ_c^p / Σ λ_c^p`; otherwise it uses the fixed `reward_weights`. The evaluator/CLI can therefore run `none` (24-D fixed-weight), `fixed` (27-D pinned λ), or `sample` (27-D per-episode λ).
   - `train_morl.py --preference-mode {none,fixed,sample}` exposes the three modes and fails fast if the BC checkpoint's input width does not match the mode.
   - `tests/test_morl_preferences.py` covers simplex sampling, the fixed-λ setter, noiseless last-3 λ observations, checkpoint conversion, and per-sample weighting.

   ```bash
   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_morl_gae.py tests/test_morl_ppo.py tests/test_morl_preferences.py -q
   # 12 passed
   ```

4. **Done (2026-12-02):** PCGrad + per-head explained-variance logging.
   - `MultiHeadPPO` gains `use_pcgrad` and `pcgrad_full`. With PCGrad the surrogate is split per head as `L_c = mean(w_c κ · clipped_surrogate(Â_c))`, `torch.autograd.grad` is taken for each head against the actor parameters, and `_apply_pcgrad` projects conflicting gradients before summing them. By default `success` is the only task head and `energy`/`smooth` are penalties projected against task heads only; `pcgrad_full=True` treats every head as a task. Value loss stays unweighted and is added in a separate backward pass before the clip/step, so adaptive-KL and clipped value loss still behave as in the stock path.
   - `morl/runner.py` adds `MorlOnPolicyRunner` + `MorlLogger`. The algorithm computes per-head `1 - Var(R_c - V_c)/Var(R_c)` from the rollout returns before the update; the logger routes those keys to `Metrics/explained_variance_*` in TensorBoard instead of `Loss/`.
   - `train_morl.py` gains `--pcgrad` / `--pcgrad-full`, and `make_morl_runner(use_pcgrad=..., pcgrad_full=...)` forwards them.
   - `tests/test_morl_pcgrad.py` covers task-vs-penalty projection, `pcgrad_full`, non-conflicting gradients, a real PCGrad PPO iteration, and the TensorBoard tag routing.

   ```bash
   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_morl_gae.py tests/test_morl_ppo.py tests/test_morl_preferences.py tests/test_morl_pcgrad.py -q
   # 16 passed
   ```

5. **Done (2026-12-02):** fixed-preference MORL evaluation.
   - `evaluate_morl.py` pins λ via `PreferenceCommand.set_fixed_lambda`, loads a 27-D actor, and runs full 300-step episodes. It reports per λ: success rate, min position error (mean/max), objective returns, EE speed max/p95, and self-collision fraction; `--json-out` writes the rows for the later hypervolume grid.
   - Default λ set is the three vertices plus uniform; `--lambda` can be repeated for any grid.
   - Both evaluators latch the **minimum** position error as a diagnostic and drop the post-reset transition so `position_error`/`episode_success` describe the real end of the episode. Episode success follows `--success-mode` (default `final`); minimum error remains a separate best-case diagnostic, not the gate.
   - `make_morl_env_cfg(fixed_target=True)` pins the target for comparable λ rows; `tests/test_evaluate_morl.py` smoke-tests the evaluator fields and the timeout-reset exclusion.
   - Measured BC at λ=(1,0,0): success `1.00`, min error `0.0103 m` (max `0.0272 m`), EE speed p95 `1.00 m/s` — the speed result is recorded in §27.7.
   - **Visual check (2026-12-02):** `visualize_morl.py` renders a 50 fps MP4, contact sheet, error/speed/return curves, EE-trajectory projections, and an HTML report. `view_morl_policy.py` is the live Viser viewer with λ preset buttons and a sensitivity note.
   - The converted BC actor has **zero λ input columns**, so all fixed-λ rows are identical by construction. The visual report states this explicitly; it verifies the λ observation/action path and the success behaviour, not preference conditioning.
   - The evaluator now drops the auto-reset transition. In mjlab a timeout reset happens inside `vec.step`, so the returned frame/metrics belong to the next episode; breaking before recording keeps the final error and last video frame at the real end of the reach.

   ```bash
   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/test_morl_gae.py tests/test_morl_ppo.py tests/test_morl_preferences.py tests/test_morl_pcgrad.py tests/test_evaluate_morl.py -q
   # 19 passed
   ```

6. **Done (2026-12-02):** stricter success gate + joint-target rate limiter.
   - `ReachingCommandCfg.success_mode` defaults to `final`; `ever` preserves the old sticky metric and `dwell` requires 20 consecutive in-goal steps. `at_goal_steps` is logged as a metric.
   - `RateLimitedJointPositionActionCfg` caps the applied joint-target delta at `v_max * step_dt` while preserving the raw action for the `actions` observation.
   - Both are wired through `make_env_cfg`, `make_morl_env_cfg`, training, demo generation, evaluation, visualization, and viewers via `--success-mode` / `--action-rate-limit`.
   - BC eval-only sweep (above) selects `0.6 rad/s`: final and dwell-20 success stay `1.00`, p95 EE speed drops from `1.03` to `0.41 m/s`, and time to first goal is `3.04 s` of the 6 s episode. The cap is not yet the default, so old checkpoints keep their original dynamics; new demos/BC/RL should pass `--action-rate-limit 0.6`.
   - Regenerated the baseline under the cap: 57,600 full-episode IK samples (`random_target_large_lr06.pt`) and a 40-epoch BC checkpoint (`random_target_large_lr06/model_0.pt`). Five-seed, 16-env gate: final error `0.0186 m`, final/dwell-20 success `0.9625`, EE p95 `0.39 m/s`, zero collisions. The 3/80 misses are far targets that time out under the cap.
   - Per-step objective correlation on the limited BC rollout: energy vs smooth `+0.879` (redundant), energy vs `|Δaction|` `+0.005` (independent but near-degenerate on BC). Keep the three objectives for the first fixed-λ vertices, log action-change as a diagnostic, and revisit the smooth axis only if the vertex front supports it.
   - Tests cover non-sticky final success, old sticky `ever`, dwell counting, and both the cap and the preserved raw action.

   ```bash
   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/ -q
   # 24 passed
   ```

Before step 2, the reward-shape checks are confirmed: installed `process_env_step` receives `extras`, and the runner/logger reward path can remain scalar.

### 27.11 Step-2 fixed reward scales (measured)

Measured with the BC actor (`ur5e_bc/random_target_large/model_0.pt`) over full 300-step episodes on the three-term env, `scale_rewards_by_dt=False`, `std_fine=0.1`, `distance_weight=0.1`, no collision penalty (BC has zero collisions):

| Objective | BC mean per step | BC 300-step return | Random-action mean per step | Rounded `s_c` | Env weight `1/s_c` |
| --- | ---: | ---: | ---: | ---: | ---: |
| success | `0.934` | `280.2` | `-0.019` | `1` | `1` |
| energy | `-22.98` | `-6893.6` | `-1045.3` | `10` | `0.1` |
| smooth | `-0.186` | `-55.7` | `-24.7` | `0.1` | `10` |

The scaled per-step values at the BC operating point are therefore roughly `(0.93, -2.30, -1.86)`. `make_morl_env_cfg` applies `1/s_c` as the reward-term weight, so `get_reward_vector(env).sum(-1) == env.reward_buf` is unchanged.

**Transient caveat.** The BC policy starts at home and the target is far, so the first ~20–50 steps have a large acceleration/energy transient (step 1: energy `-1022`, smooth `-11.8`). After the policy reaches the target, energy is ~`-0.6`/step and smooth ~`-1e-4`/step. The 300-step mean above is dominated by the long holding phase, as the contract specifies. Consequently the *initial* smooth/energy value losses are large; the pass criterion remains that per-head value loss decreases and explained variance exceeds `0.8` after training. If a head fails to learn, the first thing to test is a transient-inclusive scale (e.g. p95 instead of mean), not dynamic normalisation.

**Collision folding.** `r_success` now accepts `collision_weight`, `sensor_name`, and `force_threshold`. The MORL env sets `collision_weight=0.5`, so the success component is `r_success - 0.5 * r_self_collision`, there is no fourth reward term, and `vector.sum == reward_buf`. The success gate keeps the separate `-0.5` term because `collision_weight` defaults to `0.0`.

Fixed weights are passed to `MultiHeadPPO` as `reward_weights` and normalised inside the algorithm. `train_morl.py --fixed-lambda 0.6 0.2 0.2` remains the 24-D fixed-weight baseline. Step 3 adds the 27-D conditioned path: `--preference-mode fixed` pins λ and `--preference-mode sample` samples it per episode. Observation normalisation is off in both actor and critic (`RslRlModelCfg.obs_normalization=False`), so there is no mean/std state to extend for λ.

### 27.12 Fixed-λ vertex sweep at CPU scale (2026-12-03)

This machine has **no CUDA device** (`torch.cuda.is_available() == False`), so the planned 2048-env GPU run cannot start here. The four fixed-λ vertices were instead finetuned on CPU from the limited 24-D BC checkpoint (`random_target_large_lr06/model_0.pt`) with `--preference-mode none` (constant reward weights, no λ columns), 8 envs × 24 steps, 200 iterations, seed 42, `--action-rate-limit 0.6 --success-mode final`.

**Finding 1 — unanchored finetuning erases the reach basin.** Default PPO settings (`lr=3e-5`, 5 epochs) dropped λ=(1,0,0) success from `1.00` to `0.00` by iteration 50 and raised self-collisions to `13%` by iteration 199. Even `lr=1e-6`, 1 epoch, `init_std=0.02` kept success at 5 updates but lost it by 50. The converted BC actor sits in a narrow basin: tiny mean shifts move the arm off the IK manifold, and the value heads are still cold, so the first updates are dominated by critic error.

**Finding 2 — a frozen-BC action-mean anchor fixes stability.** `MultiHeadPPO.set_bc_anchor(coef)` deep-copies the loaded actor, freezes it, and adds `coef · MSE(π_mean, π_BC_mean)` to the actor loss (`train_morl.py --bc-anchor-coef`). With `coef=1000`, `lr=1e-5`, 1 epoch, all four vertices stayed collision-free.

**Finding 3 — the anchored front is nearly degenerate at this scale.** 16 envs × 300 steps, seed 42, matching λ per row:

| Policy | λ | Success | Min err | Max err | EE p95 | Coll | `R_success` | `R_energy` | `R_smooth` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BC baseline | (1,0,0) | 1.000 | 0.0117 | 0.0233 | 0.405 | 0.000 | 172.79 | −156.62 | −48.61 |
| cv_100, anchor 1000 | (1,0,0) | 1.000 | 0.0122 | 0.0234 | 0.408 | 0.000 | 172.35 | −158.32 | −46.90 |
| cv_010, anchor 1000 | (0,1,0) | 1.000 | 0.0311 | 0.0475 | 0.450 | 0.000 | 164.00 | −174.54 | −44.65 |
| cv_001, anchor 1000 | (0,0,1) | 0.375 | 0.0529 | 0.0731 | 0.437 | 0.000 | 149.04 | −168.51 | −40.60 |
| cv_111, anchor 1000 | (⅓,⅓,⅓) | 1.000 | 0.0309 | 0.0491 | 0.416 | 0.000 | 163.29 | −158.17 | −44.04 |
| cv_010, anchor 100 | (0,1,0) | 0.312 | 0.0633 | 0.1196 | 0.383 | 0.000 | 143.93 | −148.40 | −44.72 |

The strong anchor keeps success but also keeps the policy near BC, so the energy vertex does **not** improve `R_energy` (−174.5 vs BC −156.6). A weaker anchor (`coef=100`) does improve energy (−148.4, ~5%) but collapses success to `0.31`. That is a real trade-off direction, but a single point with a large success loss is not yet a usable Pareto front. The smooth vertex lowers `R_smooth` (−40.6) at the cost of success (`0.375`), which is at least directionally correct.

**Decision.** Do not build the hypervolume grid on this CPU front. It is recorded as a stability/engineering result, not as evidence about the objective geometry. Before the GPU vertex sweep, evaluate one of:

1. **From-scratch multi-head PPO at GPU scale** (1024–2048 envs, several seeds) rather than finetuning the narrow BC actor. This is the cleanest comparison to CAPQL/PGMORL, which also train from scratch.
2. **KL-regularised finetuning** (`desired_kl` trust region against the BC mean) or a **residual policy** on top of BC, with the anchor coefficient annealed instead of fixed.
3. **Reward/curriculum check** — confirm the energy axis is reachable without moving through the success-basin boundary; the target distribution may need nearer targets or a longer episode for the slow-energy policy.

Artifacts (gitignored, under `/home/rahat/log/rsl_rl/ur5e_morl_cpu_vertices/`): `20261203_000255/cv_100_anchor1e3_200` (λ=(1,0,0)), `20261203_001014/cv_010_anchor1e3`, `20261203_003206/cv_001_anchor1e3`, `20261203_004216/cv_111_anchor1e3`, `20261203_005559/cv_010_anchor1e2`. The 24-D vertex checkpoints were converted with `convert_bc_checkpoint.py` (zero λ columns) only for `evaluate_morl.py`; the conversion is behaviourally neutral.

**Tests.** `tests/test_morl_ppo.py` now also asserts that the anchor freezes an independent copy, does not share parameters with the trainable actor, survives one real update, clears at coefficient 0, and rejects a negative coefficient.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/ -q
# 25 passed
```

### 27.13 External review, adaptive-LR cause, and objective redesign (2026-12-03)

The review prompt sent to an external reviewer is saved verbatim in `docs/llm-review-prompt-2026-12-03.md`. Three findings changed the plan.

**1. The collapse was mostly an LR-schedule artifact.** `RslRlPpoAlgorithmCfg` defaults to `schedule="adaptive"` with a floor of `1e-5` and a ceiling of `1e-2`. Our `--learning-rate 1e-6` was therefore silently raised to `1e-5`, and adaptive KL could keep multiplying it toward `1e-2`. `train_morl.py` now exposes `--schedule {adaptive,fixed}`, `--desired-kl`, and `--normalize-advantage-per-minibatch`; `MultiHeadPPO` normalises each head over the whole rollout by default (stock rsl_rl behaviour) and only per minibatch when requested. Fixed schedule keeps the optimizer lr constant (tested). Unanchored λ=(1,0,0) with `--schedule fixed --learning-rate 1e-5` kept **1.000 success at iteration 150** (`0.0236 m`, zero collisions) and **0.9375 at iteration 199** (`0.0288 m`). Fixed lr is necessary but not sufficient; λ=(0,1,0) remains degenerate (success 0), as expected with zero success weight.

**2. BC speed sweep is a real baseline, but it is a speed knob.** `evaluate_bc_sweep.py` evaluates the frozen BC actor over 5 caps × 2 episode lengths with paired seeds (4 × 16 = 64 episodes per cell) and writes per-episode returns. 95% bootstrap CIs:

| T | cap | Success [CI] | `R_energy` [CI] | `R_smooth` [CI] | EE p95 |
|---:|---:|---:|---:|---:|---:|
| 6s | 0.2 | 0.000 [0.000,0.000] | −82.49 [−85.55,−79.44] | −14.09 [−14.88,−13.38] | 0.179 |
| 6s | 0.3 | 0.516 [0.391,0.641] | −102.66 [−106.34,−99.04] | −23.19 [−24.55,−21.90] | 0.247 |
| 6s | 0.4 | 0.969 [0.922,1.000] | −117.90 [−122.53,−113.47] | −30.80 [−32.81,−28.89] | 0.307 |
| 6s | 0.5 | 0.969 [0.922,1.000] | −129.24 [−134.38,−124.28] | −37.09 [−39.57,−34.78] | 0.360 |
| 6s | 0.6 | 0.969 [0.922,1.000] | −140.59 [−146.15,−135.25] | −43.05 [−45.95,−40.37] | 0.405 |
| 10s | 0.2 | 0.750 [0.641,0.844] | −93.93 [−97.42,−90.53] | −16.70 [−17.68,−15.78] | 0.171 |
| 10s | 0.3 | 0.969 [0.922,1.000] | −106.77 [−110.92,−102.77] | −24.11 [−25.66,−22.64] | 0.233 |
| 10s | 0.4 | 0.969 [0.922,1.000] | −118.06 [−122.72,−113.60] | −30.80 [−32.82,−28.89] | 0.283 |
| 10s | 0.5 | 0.969 [0.922,1.000] | −129.28 [−134.43,−124.31] | −37.09 [−39.57,−34.78] | 0.322 |
| 10s | 0.6 | 0.969 [0.922,1.000] | −140.61 [−146.18,−135.27] | −43.05 [−45.95,−40.37] | 0.355 |

Under the old objectives, cross-policy `R_energy` vs `R_smooth` correlation was `+0.999` at 6 s and `+1.000` at 10 s: the two axes were the same speed knob. Done in `/tmp/opencode/bc_speed_sweep.json`; raw per-episode rows make a bootstrapped HV comparison possible later. `episode_length_s` is now configurable in `make_ur5e_reaching_env_cfg` / `make_morl_env_cfg`.

**3. Objectives redesigned for E1.** `make_morl_env_cfg` now defaults to:
- **energy**: `r_energy_force_sq = −Σ(F_j/force_scale)²`, a copper-loss proxy that charges for holding torque against gravity and therefore admits a posture trade-off with redundant joints. Absolute mechanical power stays available as `energy_objective="abs_power"` and is retained as a logged diagnostic / single-objective gate term.
- **smooth**: `r_action_rate = −||a_t − a_{t−1}||²/scale` on the raw action (jerk `r_jerk` is also available). Unlike `−||qddot||²`, it is not masked by the joint-target rate limiter.

The legacy single-objective gates keep `abs_power` + `acceleration`, so earlier gate results remain valid. Raw per-step BC magnitudes under the new terms (16 envs, 2 seeds, cap 0.6): success `0.624`, energy `−603.0`, smooth `−0.0145`. The fixed scales are now `MORL_REWARD_SCALES = {success: 1, energy: 1000, smooth: 0.01}`, i.e. env weights `{1, 0.001, 100}`; `Σ vector == reward_buf` is still asserted.

Per-step correlations on the BC rollout with the new terms (`analyze_objective_correlation.py --energy-objective force_sq --smooth-objective action_rate --smooth-scale 0.01`):

| Pair | Old objectives | New objectives |
| --- | ---: | ---: |
| success–energy | +0.847 | +0.558 |
| success–smooth | +0.774 | +0.120 |
| energy–smooth | +0.879 | −0.087 |

This passes the independence gate at the per-step level. The cross-policy speed sweep cannot test action-rate independence because every cap uses the same raw policy (the sweep barely moves `R_smooth`, −436.7 → −437.0); that must be tested with policy-diverse data (future from-scratch / oracle BC checkpoints). The old anchored-vertex front in §27.12 was measured under the **old** objectives and must not be compared numerically with new-objective runs.

**Decision.** Keep `success/energy/smooth` with the new definitions. Next: recompute the IK-oracle BCs at caps 0.3/0.45 and the interior-λ fixed-schedule runs under the new objectives, with ≥128 paired episodes and CIs; only then consider hypervolume. `tests/test_objective_variants.py` covers the config wiring, `vector.sum == reward_buf`, non-positive penalty terms, and invalid variants.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests/ -q
# 30 passed
```

### 27.14 IK-oracle BC baselines under the new objectives (2026-12-03)

The E1 redesign left one open question: the speed sweep only moves the cap under a single frozen actor, so it cannot show whether `success/energy/smooth` are independent across *policies*. Two IK-oracle demonstration sets were generated and cloned with the same BC pipeline:

- cap `0.45`, 6 s: 76,800 samples; checkpoint `/home/rahat/log/rsl_rl/ur5e_bc/random_target_lr045/model_0.pt`.
- cap `0.3`, 10 s: 128,000 samples; checkpoint `/home/rahat/log/rsl_rl/ur5e_bc/random_target_lr03/model_0.pt`.

Each oracle checkpoint and the original capped BC (`random_target_large_lr06`) were evaluated on **8 seeds × 16 envs = 128 paired episodes per condition**. Seeds and targets are shared across checkpoints at matched cap/length; `evaluate_bc_sweep.py` wrote the raw rows and `analyze_bc_baselines.py` computed 2,000-resample percentile bootstrap CIs plus matched paired deltas. Raw rows and the analysis log are in `/home/rahat/log/rsl_rl/ur5e_eval/2026-12-03/`. Higher (less negative) `R_energy`/`R_smooth` is better.

| actor | T | cap | success [95% CI] | `R_energy` [95% CI] | `R_smooth` [95% CI] | err | EE p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sweep | 6s | 0.20 | 0.000 [0.000,0.000] | −172.58 [−181.26,−164.18] | −418.78 [−441.34,−394.59] | 0.2336 | 0.182 |
| sweep | 6s | 0.30 | 0.547 [0.453,0.633] | −171.53 [−180.79,−162.92] | −418.88 [−441.10,−397.41] | 0.0634 | 0.252 |
| sweep | 6s | 0.40 | 0.977 [0.945,1.000] | −172.43 [−181.32,−163.56] | −418.96 [−442.20,−395.50] | 0.0185 | 0.312 |
| sweep | 6s | 0.50 | 0.977 [0.945,1.000] | −173.46 [−183.23,−164.09] | −419.01 [−442.68,−396.28] | 0.0184 | 0.363 |
| sweep | 6s | 0.60 | 0.977 [0.945,1.000] | −174.58 [−183.33,−165.57] | −419.07 [−442.52,−396.27] | 0.0184 | 0.407 |
| sweep | 10s | 0.20 | 0.812 [0.742,0.875] | −269.63 [−284.43,−256.00] | −418.82 [−443.52,−395.69] | 0.0310 | 0.175 |
| sweep | 10s | 0.30 | 0.977 [0.945,1.000] | −269.87 [−284.87,−255.50] | −418.89 [−442.32,−396.99] | 0.0184 | 0.236 |
| sweep | 10s | 0.40 | 0.977 [0.945,1.000] | −270.71 [−286.08,−255.98] | −418.96 [−441.47,−395.97] | 0.0184 | 0.284 |
| sweep | 10s | 0.50 | 0.977 [0.945,1.000] | −271.74 [−287.59,−257.39] | −419.01 [−441.03,−397.02] | 0.0184 | 0.322 |
| sweep | 10s | 0.60 | 0.977 [0.945,1.000] | −272.86 [−287.01,−257.61] | −419.07 [−441.02,−396.82] | 0.0184 | 0.354 |
| oracle 0.45 | 6s | 0.45 | 1.000 [1.000,1.000] | −172.14 [−180.35,−163.80] | −424.25 [−448.08,−401.20] | 0.0191 | 0.334 |
| oracle 0.45 | 6s | 0.60 | 1.000 [1.000,1.000] | −175.76 [−183.98,−167.31] | −424.34 [−448.51,−399.78] | 0.0193 | 0.402 |
| oracle 0.30 | 10s | 0.30 | 1.000 [1.000,1.000] | −281.49 [−295.67,−266.63] | −416.47 [−436.48,−395.73] | 0.0189 | 0.232 |
| oracle 0.30 | 10s | 0.45 | 1.000 [1.000,1.000] | −282.88 [−297.77,−268.43] | −416.58 [−438.10,−395.42] | 0.0189 | 0.301 |
| oracle 0.30 | 10s | 0.60 | 1.000 [1.000,1.000] | −284.56 [−298.84,−270.88] | −416.68 [−437.54,−395.70] | 0.0189 | 0.352 |

Matched paired deltas (oracle − sweep, 128 pairs):

| comparison | success | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| T=6s, cap=0.60, oracle 0.45 | +0.023 [+0.000,+0.055] | −1.18 [−2.11,−0.18] | −5.27 [−6.51,−4.00] |
| T=10s, cap=0.30, oracle 0.30 | +0.023 [+0.000,+0.055] | −11.62 [−13.45,−9.64] | +2.42 [+0.90,+3.98] |
| T=10s, cap=0.60, oracle 0.30 | +0.023 [+0.000,+0.055] | −11.70 [−13.64,−9.73] | +2.40 [+0.86,+3.85] |

**1. The speed cap no longer aliases the objectives.** Within the sweep, cap `0.2→0.6` changes `R_energy` by only ~2.0 (6 s) / ~3.2 (10 s) and `R_smooth` by ~0.3, while 6 s success rises `0.000→0.977`. Under the old objectives the same sweep moved energy `−82→−141` and smooth `−14→−43` and had cross-policy `ρ≈+0.999`. The force-squared/action-rate terms are therefore not just a speed proxy.

**2. The oracle BCs are a stronger success baseline.** Both reach `1.000` at every tested condition. The paired success advantage over the sweep is `+0.023 [+0.000,+0.055]`: 3/128 discordant episodes, exact McNemar `p=0.25`, so it is practically useful but not statistically strong at this sample size. The cap-0.3 checkpoint's earlier 4-env training-time eval reported `0.25` success; the 128-episode paired eval gives `1.000`, so treat the 4-env number as too noisy rather than as a policy failure.

**3. A real policy-level energy/smooth trade-off exists.** At the same cap and horizon (T=10 s, cap 0.3), the cap-0.3 oracle is smoother than the broad BC (`+2.42 [+0.90,+3.98]`) but spends more energy (`−11.62 [−13.45,−9.64]`); the same pattern holds at cap 0.6 (`+2.40` smooth, `−11.70` energy). At 6 s, the cap-0.45 oracle is less smooth (`−5.27 [−6.51,−4.00]`) and slightly more energy-hungry (`−1.18 [−2.11,−0.18]`) than the sweep at cap 0.6, while keeping `1.000` success. Cross-policy condition-mean correlations are not the old `+1` redundancy: T=10 s success–energy `−0.533`, success–smooth `+0.423`, energy–smooth `−0.961`; T=6 s `−0.402`, `−0.419`, `+0.361`. The strong T=10 s energy–smooth value is a *trade-off* (negative), not redundant coupling; with only 7-8 condition means these correlations are descriptive and several CIs still overlap.

**Decision.** The new objectives pass the cross-policy independence check in the sense that they are no longer one speed axis, and the oracle BCs become the success reference. Do **not** compute hypervolume from these two demonstration policies. Next run interior-λ fixed-schedule multi-head PPO under E1 (critic warmup, frozen `log_std`, no adaptive-KL collapse, no old anchored-vertex front) and compare against oracle-0.30/oracle-0.45 at matched caps using this same 128-episode protocol. Only a controlled λ sweep that spans the energy/smooth trade-off while preserving success supports an HV claim. The training entry point now exposes `--episode-length-s` (to match the 10 s oracle runs) and `--freeze-log-std` (to keep the BC action-noise parameter fixed during finetuning); the critic still needs a warmup/trust-region strategy for the first interior-λ runs.

Reproduce the summary table and paired tests with:

```bash
cd sim/ur5e_mjlab
UV_HTTP_TIMEOUT=300 PYTHONPATH=. uv run --with mjlab python analyze_bc_baselines.py \
  --set sweep=/home/rahat/log/rsl_rl/ur5e_eval/2026-12-03/bc_speed_sweep_e1_128.json \
  --set oracle_045=/home/rahat/log/rsl_rl/ur5e_eval/2026-12-03/bc_oracle_045_128.json \
  --set oracle_03=/home/rahat/log/rsl_rl/ur5e_eval/2026-12-03/bc_oracle_03_128.json \
  --pair sweep:oracle_045 --pair sweep:oracle_03
```

### 27.15 E2 objective correction and training-stability controls (2026-12-05)

**The E1 smooth objective was invalid.** A per-step trace of the cap-0.3 / 10 s oracle BC (`diagnose_objectives.py`, `/tmp/opencode/e0_bc_trace.json`) showed that step 0 contributed `−395.04` of the `−395.86` total `R_smooth`, i.e. `99.8%`. The action manager sets `prev_action = 0` at reset, so the `action_rate` term charged `−||a_0||²` — the full posture offset from home — rather than a change between two commands. `R_smooth` therefore measured initial posture, not trajectory smoothness. The E1 cross-policy conclusions in §27.14 are superseded; those numbers are retained only as a record of the invalid objective.

**E2 objective (current).** Committed in `c4aad4a`:

- `energy = −Σ_j (F_j / F_max,j)²` with the UR5e MJCF force limits `(150,150,150,28,28,28)`. The wrist joints are rated ~5× lower, so a uniform scale under-penalized wrist effort.
- `smooth = −||q̈||² / 100` (measured joint acceleration), the primary smoothness objective.
- `action_rate` is kept as an opt-in diagnostic and now **masks step 0** (`episode_length_buf <= 1`). On the same BC the step-0 fraction of the masked return is `0.000`.
- Scales `{success: 1, energy: 0.05, smooth: 100}` give per-step terms of O(0.5–0.6) on the frozen BC at the experimental condition (cap 0.3 / 10 s); at cap 0.6 success and smooth grow to about `0.77`/`0.83` while energy stays near `0.55`. The scales stay fixed so the objectives remain comparable across the λ grid.

`diagnose_objectives.py` also reports final joint configuration and `|q−home|`, so a posture-shift explanation can be tested directly. On the cap-0.3 oracle, final `|q−home| = 1.981`. The single-episode trace gives mean per-step `Σq̈² = 69.52`, i.e. `−0.695`/step after the `0.01` smooth weight; across the 128 evaluation episodes the smooth term averages `−0.458`/step, implying `Σq̈² ≈ 45.8`. Acceleration is not dominated by step 0.

**E2 oracle baseline (128 paired episodes, seeds 42–49).** The cap-0.3 IK-oracle BC stays at `success = 1.000` under E2:

| T | cap | success | `R_energy` [95% CI] | `R_smooth` [95% CI] | per-step S / E / M |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 s | 0.30 | 1.000 | −270.74 [−283.41,−258.47] | −228.31 [−239.83,−217.04] | +0.575 / −0.543 / −0.458 |
| 10 s | 0.45 | 1.000 | −273.90 [−287.04,−261.76] | −324.59 [−341.58,−309.07] | +0.702 / −0.549 / −0.650 |
| 10 s | 0.60 | 1.000 | −277.08 [−289.47,−264.55] | −413.86 [−434.90,−393.53] | +0.765 / −0.555 / −0.829 |

At the experimental condition (cap 0.3 / 10 s) the three per-step contributions are within `0.46–0.58`, so the scales `{1, 0.05, 100}` are balanced and need no recalibration. Energy changes by only `6.3` from cap 0.3 to 0.6 while smooth changes by `186` and success by `95`; energy is therefore not a speed alias. The cap-0.45 / 6 s oracle is also `1.000` (`R_energy = −168.94`, `R_smooth = −322.64`).

**E2 speed sweep (128 paired episodes per cell, seeds 42–49).** Same frozen broad BC (`random_target_large_lr06`) as before, now under E2:

| T | cap | success [95% CI] | `R_energy` [95% CI] | `R_smooth` [95% CI] |
| ---: | ---: | ---: | ---: | ---: |
| 6 s | 0.20 | 0.000 [0.000,0.000] | −166.10 [−173.62,−158.75] | −135.08 [−140.42,−129.81] |
| 6 s | 0.30 | 0.547 [0.453,0.633] | −166.42 [−174.40,−159.06] | −221.51 [−231.09,−212.00] |
| 6 s | 0.40 | 0.977 [0.945,1.000] | −168.42 [−176.11,−160.66] | −292.78 [−306.70,−279.25] |
| 6 s | 0.50 | 0.977 [0.945,1.000] | −170.42 [−179.05,−162.30] | −352.68 [−370.33,−335.50] |
| 6 s | 0.60 | 0.977 [0.945,1.000] | −172.41 [−179.93,−164.62] | −409.38 [−429.18,−390.42] |
| 10 s | 0.20 | 0.812 [0.742,0.875] | −258.22 [−271.01,−246.27] | −159.28 [−166.22,−151.99] |
| 10 s | 0.30 | 0.977 [0.945,1.000] | −259.83 [−272.99,−247.31] | −229.22 [−240.79,−218.49] |
| 10 s | 0.40 | 0.977 [0.945,1.000] | −261.78 [−275.23,−248.94] | −292.81 [−307.01,−278.54] |
| 10 s | 0.50 | 0.977 [0.945,1.000] | −263.78 [−277.78,−251.19] | −352.68 [−369.66,−336.78] |
| 10 s | 0.60 | 0.977 [0.945,1.000] | −265.77 [−278.33,−252.32] | −409.38 [−429.71,−389.25] |

Paired cap contrasts on the same 128 episodes:

- **Energy is not a speed alias.** At 6 s, cap `0.20→0.60` changes `R_energy` by `−6.31 [−6.99,−5.63]`; at 10 s by `−7.55 [−8.33,−6.79]`, while success rises `0.000→0.977` and `0.812→0.977`. The E1 sweep's `−82→−141` energy drift and constant smooth return were artifacts of the step-0 action-rate term.
- **Smoothness is a real speed axis.** The same contrast costs `−274.3 [−289.4,−260.1]` smooth at 6 s and `−250.1 [−263.3,−237.7]` at 10 s. Faster targets mean higher measured acceleration; this is physical, not an artifact.
- **Smoothness is horizon-invariant.** At matched cap and `(seed, env)`, the 6 s and 10 s `R_smooth` differ by at most `0.001` (mean `2.5e-5`): the acceleration cost lives in the reach transient, while the settled hold adds ≈0. Success and energy accumulate over the hold, so only they depend on horizon. Smooth returns are comparable across 6 s and 10 s; success/energy are not.
- **The E1 oracle-smoothness claim does not survive E2.** At T=10 s / cap 0.3 the oracle versus broad BC paired deltas are success `+0.023 [+0.000,+0.055]`, `R_energy −10.91 [−12.49,−9.24]` (oracle spends more), `R_smooth +0.91 [−1.14,+2.94]` (not significant). At cap 0.6 the smooth delta is `−4.47 [−8.78,+0.10]`, i.e. no oracle advantage. The oracle's robust benefit is 3/128 extra successes; its home-posture bias is not an energy optimiser, so it is a success reference, not an energy baseline.
- **Cross-policy condition-mean correlations** at T=10 s are success–energy `−0.62`, success–smooth `−0.62`, energy–smooth `+0.58`; at T=6 s `−0.72`, `−0.90`, `+0.94`. Positive energy–smooth coupling means the cap knob moves both together. A Pareto claim therefore has to come from λ at a **fixed** cap; pooling caps into a front would just re-plot the speed limit.


**Interior-λ checkpoints are not stable.** With E1 checkpoints re-evaluated on 64 validation episodes (seeds 42–45), success at iterations 50/100/150/199 was:

| run | 50 | 100 | 150 | 199 |
| --- | ---: | ---: | ---: | ---: |
| anchor 100, seed 42 | 0.578 | 0.578 | 0.609 | 0.000 |
| anchor 1000, seed 42 | 0.641 | 1.000 | 0.891 | 0.438 |
| anchor 1000, seed 43 | 1.000 | 0.469 | 0.844 | 0.875 |

The earlier `λ=(0.6,0.25,0.15)` `+12` energy/smooth effect came from selecting iteration 100 by validation success. The seed-43 replication peaks at iteration 50, not 100. With one λ and one training seed, this is a checkpoint-selection artifact, not evidence of a Pareto gain. These runs also used the invalid E1 smooth term and must be redone under E2.

**Stability controls added.** Committed in `c00099a`:

- `--residual-max-delta RAD`: converts the BC actor into `π = π_BC + Δ`. The BC MLP is frozen as `base`; `Δ` is a zero-initialized copy, and the action mean is `base(x) + RAD·tanh(Δ(x))`. At initialisation the policy is exactly BC, and `|Δ| ≤ RAD` is a hard trust region. Eval/diagnostic CLIs take the same flag to rebuild the structure before loading a residual checkpoint.
- `--critic-warmup-iterations N`: for the first `N` updates only the critic loss is backpropagated, so the value heads learn the return scale before the actor moves.
- `--freeze-log-std` remains; with residual it fixes the shared action-noise parameter.

Tests: `39 passed` (adds residual identity/bound, residual checkpoint round-trip, critic-warmup actor-frozen, and pre-registered checkpoint-selection checks).

**Pre-registered training rule (apply before looking at results).** For each training seed: evaluate checkpoints saved every 50 iterations on disjoint validation seeds (42–45, 16 envs, 64 episodes), select the **first** checkpoint with success `≥ 0.90`, and stop training at the first later checkpoint with success `< 0.90`, keeping the previous one. Do not pick the best iteration post hoc. Final claims use held-out seeds 50–57 (128 paired episodes), with the training seed as the unit of analysis.

**Next E2 runs.** Rerun the frozen BC/oracle baselines and the speed sweep under E2 (in progress, outputs in `/home/rahat/log/rsl_rl/ur5e_eval/2026-12-04/`). Then run the fixed-weight λ grid with residual + critic warmup + fixed schedule, plus three controls: `λ=(1,0,0)` with the same recipe, a noise-perturbation BC weight matched to `||Δμ||`, and a null-space IK/posture optimizer. No interior-λ Pareto or hypervolume claim until the E2 objectives, checkpoint rule, seed-level CIs, and differential λ response are all verified.

**Pre-registered first interior-λ command (2026-12-05, before results).** Training seed 42, `λ=(0.6,0.25,0.15)`, BC init from the cap-0.3 / 10 s IK-oracle checkpoint:

```bash
uv run --with mjlab python train_morl.py \
  --fixed-lambda 0.6 0.25 0.15 --preference-mode none \
  --bc-checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_lr03/model_0.pt \
  --iterations 200 --num-envs 8 --steps-per-env 24 --device cpu --seed 42 \
  --episode-length-s 10 --action-rate-limit 0.3 --success-mode final \
  --schedule fixed --learning-rate 1e-5 --freeze-log-std \
  --residual-max-delta 0.5 --critic-warmup-iterations 20 \
  --experiment-name ur5e_morl_e2 --run-name interior_060_025_015_seed42
```

Checkpoints 50/100/150/199 are evaluated on validation seeds 42–45 (16 envs, 64 episodes) and `select_checkpoint.py` applies the rule above. One training seed cannot support a front; it only establishes whether the stabilized recipe keeps success at an interior λ.


### 27.16 First stabilized interior-λ run under E2 (2026-12-05)

The command pre-registered in §27.15 was run unchanged: BC init from the cap-0.3 / 10 s oracle, `λ=(0.6,0.25,0.15)`, bounded residual `RAD=0.5`, 20 critic-warmup iterations, fixed `lr=1e-5`, frozen `log_std`, 8 envs × 24 steps, T=10 s, cap 0.3, training seed 42. Training finished 200 iterations in 9 minutes. Validation used seeds 42–45 × 16 envs (64 episodes) at cap 0.3 / 10 s:

| checkpoint | success | final err | `R_energy` | `R_smooth` | rule |
| ---: | ---: | ---: | ---: | ---: | --- |
| 50 | 1.000 | 0.0257 | −244.73 | −250.53 | **selected** |
| 100 | 0.297 | 0.0593 | −326.72 | −219.09 | stop (first drop) |
| 150 | 0.812 | 0.0322 | −277.49 | −233.54 | ineligible |
| 199 | 0.109 | 0.0903 | −372.22 | −213.49 | ineligible |

`select_checkpoint.py` therefore selects iteration 50. The run is **not** stable: the policy drifts off the goal after 30 actor updates, partially recovers at 150, and collapses again by 199. As success degrades, energy keeps improving and smoothness keeps worsening, i.e. the residual is trading task success for the cheaper objectives rather than finding a success-preserving posture. The bounded residual `RAD=0.5` is too loose to prevent this at this learning rate.

**Why the drift is cheap.** The dense success term is a coarse+fine Gaussian kernel (`std=0.5`, `std_fine=0.1`) with a small `0.1·‖p−p*‖` distance term. At 5 cm it still pays about `0.88`/step versus `0.98` at 2 cm, so crossing the binary gate costs little reward while the energy/smooth terms improve. The episode-end success reward confirms this: it stays at `0.45–0.57`/step (`22.7–28.3` logged units) throughout the run even when validation success falls to `0.297`. The policy is exploiting the kernel's soft boundary, not failing to learn; the gate (`position_error < 0.05`) is much sharper than the training reward.

Paired against the cap-0.3 oracle on the same 64 episodes, iteration 50 is a small but consistent trade-off:

| pair (oracle → interior@50) | success | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| 64 matched episodes | +0.000 [0.000,0.000] | **+17.39** [+15.53,+19.36] | **−10.14** [−11.54,−8.64] |

Higher energy is better, so the interior point uses `17.4` less energy (≈`6.4%`) but is `10.1` less smooth (≈`4.4%`), with success unchanged at `1.000`. This is the first E2 point that moves in the λ direction while keeping the gate — but it is one training seed, the selected checkpoint is only 30 updates from BC, and the trajectory it came from collapses. It cannot support a Pareto or hypervolume claim on its own.

Held-out seeds 50–57 (128 episodes) are recorded in `e2_interior_060_025_015_seed42_m50_holdout128.json`; replication seeds and the `λ` contrast are required before interpreting the `17.4 / −10.1` swap as a policy effect rather than seed noise.

### 27.17 Interior-λ replication across training seeds 42–44 (2026-12-05)

The pre-registered seed-42 recipe was repeated unchanged for training seeds 43 and 44 (same BC init, `λ=(0.6,0.25,0.15)`, residual `RAD=0.5`, 20 warmup iters, fixed `lr=1e-5`, frozen std, cap 0.3, T=10 s). The checkpoint rule was applied per seed on validation seeds 42–45 (64 episodes) before any held-out evaluation:

| training seed | iter 50 | iter 100 | next evaluated | selected |
| ---: | ---: | ---: | --- | ---: |
| 42 | 1.000 | 0.297 | 150/199 ineligible after the drop | 50 |
| 43 | 0.922 | 0.891 | stop at first later drop | 50 |
| 44 | 0.953 | 0.125 | stop at first later drop | 50 |

All three trajectories collapse after roughly 30 actor updates, so the rule selects the earliest checkpoint in every case and the "gain" is always the first 30 updates from BC. Held-out seeds 50–57 (128 paired episodes) at cap 0.3 / 10 s:

| policy | success [95% CI] | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| oracle BC | 0.984 [0.961, 1.000] | −267.23 | −234.93 |
| seed 42 @50 | 0.961 [0.929, 0.992] | −249.58 | −244.75 |
| seed 43 @50 | 0.922 [0.875, 0.961] | −228.24 | −260.90 |
| seed 44 @50 | 0.977 [0.945, 1.000] | −273.13 | −224.15 |

Paired against the oracle on the same 128 episodes:

| training seed | success | `R_energy` (higher is better) | `R_smooth` |
| ---: | ---: | ---: | ---: |
| 42 | −0.023 [−0.055, +0.000] | +17.66 [+16.31, +19.01] | −9.82 [−10.86, −8.84] |
| 43 | −0.062 [−0.109, −0.023] | +38.99 [+35.60, +42.31] | −25.97 [−28.27, −23.70] |
| 44 | −0.008 [−0.039, +0.023] | **−5.90 [−6.33, −5.48]** | **+10.78 [+10.40, +11.16]** |

**The energy direction does not replicate.** Seeds 42 and 43 spend less energy than the oracle (`+17.7`, `+39.0`), but seed 44 spends `5.9` *more* and is `10.8` smoother — the opposite move on both objectives. The within-seed paired CIs are tight, so this is not episode noise; it is training-seed variance in which basin the residual reaches before the collapse. With the training seed as the unit of analysis (`n=3`), the mean paired energy delta is `+16.9` (range `−5.9…+39.0`) and the mean smooth delta is `−8.3` (range `−26.0…+10.8`); neither is separated from zero. This aggregation is reproducible with `analyze_bc_baselines.py --pair-seeds oracle,oracle,oracle s42,s43,s44`, which averages within each training seed before bootstrapping across seeds.

The instability is also systematic: every seed loses success between iteration 50 and 100 (`1.000→0.297`, `0.922→0.891`, `0.953→0.125`). Combined with the soft success kernel documented in §27.16, this is a reward/gate mismatch, not a single unlucky run.

**Decision.** The replicated runs do not establish a λ-directed trade-off: the selected checkpoint is always the near-BC point, and the objective shift's sign depends on the training seed. No Pareto point or hypervolume may be computed from these three runs. The next step is the pre-registered `λ=(1,0,0)` control on the same seeds: if success-only finetuning produces objective shifts of comparable size, the interior-λ effect is indistinguishable from finetuning drift and the recipe (residual bound/lr/warmup) must be tightened before any λ grid.

### 27.18 Success-only control and the action-saturation bug (2026-12-05)

The `λ=(1,0,0)` control used the identical recipe (same BC init, residual `RAD=0.5`, warmup, lr, cap) with energy and smooth weights set to zero. Same checkpoint rule, same 128 held-out episodes:

| training seed | val 50 | val 100 | val 150 | val 199 | selected | holdout success | `R_energy` | `R_smooth` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.625 | 0.734 | 0.891 | **1.000** | 199 | 0.992 | −303.31 | −243.26 |
| 43 | 0.812 | 0.891 | 0.219 | 0.797 | none eligible | — | — | — |
| 44 | **1.000** | 0.922 | 0.781 | — | 50 | 0.992 | −267.48 | −231.92 |

The control does not reproduce the interior collapse: seed 42 recovers to `1.000` by iteration 199, and seed 44 stays above `0.90` until 150.

**Correction (2026-12-07).** The sentence that stood here called the control's `−303.31` "better than every interior-λ point". Objective returns are negative costs, so **higher (less negative) is better**: `−303.31` is about `36` units *worse* than the oracle (`−267.23`) and `53.7` worse than interior seed 42 (`−249.58`; that pair also mixes iteration 199 with 50). On the one matched-iteration pair, seed 44 at 50, the interior point uses `5.7` **less** effort (`−273.13` vs `−267.48`) and is `7.8` less smooth — the direction `λ` is supposed to push. The earlier reading inverted the sign, so the interior weights are **not** shown to fail to buy effort. What survives is narrower: with control and interior spread spanning `−303…−228` across seeds and checkpoint ages, `λ` is not established as the variable that orders these points at `n=3`.

**The bound is a latent risk, but measurements do not support it as the collapse mechanism.** `mdp/actions.py` clamps the applied joint target to `v_max·dt = 0.3 × 0.02 = 0.006 rad` per control step, and the residual is `π = π_BC + 0.5·tanh(Δ)`. The bound therefore permits a per-step deflection 83× the available budget. However, measuring the learned shift on the 64 validation episodes (`measure_residual_shift.py`) shows the policy does **not** run to that bound:

| checkpoint | per-joint RMS `Δμ` | mean `‖Δμ‖` | mean `max|Δμ|` | validation success |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.00489 | 0.01184 | 0.0070 | 1.000 |
| 100 | 0.00573 | 0.01390 | 0.0079 | 0.297 |

The shift at the selected checkpoint is already ≈82% of one rate-limit step, and it grows only 17% by iteration 100 while success falls to `0.297`. So the residual does consume nearly the whole per-step budget (which is why it can override BC's fine positioning), but tightening the bound from `0.5` to `0.006` would clip only the tail: it is a small intervention, not the missing stability fix. The collapse between 50 and 100 is better explained by the critic: `explained_variance_success ≈ −0.015` throughout, so the success advantage is noise while the energy/smooth heads still supply a correlated "slow down" gradient, and the soft 5 cm gate makes that trade cheap (§27.16).

**Pre-registered v2 pilot (before running).** Change exactly one thing: `--residual-max-delta 0.006` (one rate-limit step at cap 0.3 / 20 ms). Everything else is fixed as in §27.17: BC init from the cap-0.3/10 s oracle, `λ=(0.6,0.25,0.15)` and the `λ=(1,0,0)` control, training seed 42 first, 8 envs × 24 steps, 200 iterations, 20 critic-warmup iterations, fixed schedule, `lr=1e-5`, frozen `log_std`, cap 0.3, T=10 s. The same selection rule applies (first checkpoint with success `≥0.90`, stop at the first later drop, no post-hoc picking). This is a **falsification test of the saturation hypothesis**: if the collapse persists with a bound the learned shift already respects, the bound is ruled out and the next intervention is critic/sample scale or a gate-aligned success term, not a smaller residual. `0.012` remains the only pre-specified fallback value; no open-ended search.

```bash
UV_OFFLINE=1 uv run --with mjlab python train_morl.py \
  --fixed-lambda 0.6 0.25 0.15 --preference-mode none \
  --bc-checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_lr03/model_0.pt \
  --iterations 200 --num-envs 8 --steps-per-env 24 --device cpu --seed 42 \
  --episode-length-s 10 --action-rate-limit 0.3 --success-mode final \
  --schedule fixed --learning-rate 1e-5 --freeze-log-std \
  --residual-max-delta 0.006 --critic-warmup-iterations 20 \
  --experiment-name ur5e_morl_e2 --run-name interior_060_025_015_seed42_rad0.006
```

### 27.19 Noise-matched BC control (2026-12-05)

To calibrate how much the objectives move under a perturbation of the same size as the learned residual, the frozen cap-0.3 oracle BC was evaluated with seeded iid Gaussian action noise, `--action-noise-std 0.004886`. That value is the pooled per-joint RMS of the seed-42 iteration-50 residual shift measured in §27.18, so it matches the *magnitude* of the learned change (not its state-dependent direction). Same 128 held-out episodes, cap 0.3, T=10 s:

| policy | success [95% CI] | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| oracle BC | 0.984 [0.961, 1.000] | −267.23 | −234.93 |
| oracle BC + noise 0.0049 | 0.977 [0.953, 0.998] | −267.97 | −248.05 |

Paired on the same episodes, `noise − oracle` is `−0.008 [−0.039, +0.016]` success, `−0.74 [−1.18, −0.30]` energy, and **`−13.12 [−13.67, −12.58]` smooth**. A random perturbation of the residual's magnitude therefore costs about `13` smoothness units — as much as interior seed 42 (`−9.8`) and more than seed 43 (`−26.0` only modestly exceeds it) — while moving energy by less than one unit.

Against that calibration, the interior points' smoothness changes (`−9.8`, `−26.0`, `+10.8`) are in the same range as a same-size random perturbation, and the energy changes (`+17.7`, `+39.0`, `−5.9`) straddle it, with seed 44 matching the noise magnitude. The iid perturbation is not a substitute for a systematic policy shift, but it shows the objective pair is sensitive to tiny action changes, so the seed-dependent λ response cannot be read as preference optimisation.

The RAD=0.006 pilot from §27.18 is the next section.

### 27.20 RAD=0.006 falsification pilot (2026-12-05)

Pre-registered pilot (`§27.18`): seed 42, `λ=(0.6,0.25,0.15)`, only change `--residual-max-delta 0.006`. Validation seeds 42–45 (64 episodes, cap 0.3 / 10 s):

| checkpoint | success | final err | `R_energy` | `R_smooth` |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 1.000 | 0.0188 | −261.87 | −240.54 |
| 100 | 1.000 | 0.0193 | −263.44 | −239.67 |
| 150 | 1.000 | 0.0193 | −263.17 | −239.82 |
| 199 | 1.000 | 0.0199 | −264.91 | −238.89 |

The collapse is gone: success stays `1.000` through iteration 199. But the selected checkpoint (iter 50, by the same rule) is indistinguishable from the oracle BC on held-out seeds 50–57 (128 paired episodes):

| policy | success [95% CI] | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| oracle BC | 0.984 [0.961, 1.000] | −267.23 | −234.93 |
| v2 RAD=0.006 seed 42 @50 | 0.984 [0.961, 1.000] | −266.98 | −235.07 |

Paired delta (v2 − oracle, n=128): success `+0.000 [+0.000,+0.000]`, energy `+0.257 [+0.241,+0.276]`, smooth `−0.140 [−0.156,−0.125]` — effectively zero (far smaller than the noise control's `−13.1` smoothness shift).

**Reading.** The tight bound is a stability fix but not a preference-optimization fix: it prevents the collapse and also prevents the residual from moving objectives at all. This rules out "loose bound caused collapse" as the complete explanation (the measured v1 shift was already ~one cap step) and confirms the v2 pilot's stop condition: do not replicate seeds 43/44 at `RAD=0.006`. The pre-specified fallback is `RAD=0.012` (one more step of authority), but given §27.18–§27.19 (critic `EV_success≈-0.015`, soft 5 cm gate, objective shifts within noise magnitude) the more likely blocker is the success signal/gate mismatch rather than residual magnitude. The next defensible experiment is either `RAD=0.012` as the single pre-specified follow-up, or a gate-aligned success term / stronger success critic — not another λ sweep. No Pareto/hypervolume claim.

### 27.21 Gate-aligned success term and the v3 pre-registration (2026-12-07)

**Diagnosis carried forward.** §27.18–§27.20 leave three facts: (i) the interior-λ trajectories
collapse between iters 50 and 100 while the learned residual moves by only ≈one `0.006 rad`
rate-limiter step; (ii) the tight `RAD=0.006` bound removes the collapse but also freezes the
objectives, so the selected point is the oracle; (iii) `explained_variance_success ≈ −0.015`. Taken together, the training signal for *success* is
near-noise, so `success` cannot discipline the policy as the λ ordering assumes.

**Correction (2026-12-07).** This section previously cited `R_energy=−303.31` for the λ=(1,0,0)
control as *better* than every interior point. Returns are negative costs; `−303.31` is worse than
the oracle (`−267.23`) and than interior seed 42 (`−249.58`). The evidence that λ does not do the
work is this section's own matched contrast instead: the v3 λ-specific increments (`+0.55` effort,
`−11.6` smoothness) sit inside the pre-registered noise bands (`0.74`, `13.12`), on one training
seed. The 5 cm gate is what evaluation rewards, but the dense
kernel still pays `0.88/step` at 5 cm versus `0.98/step` at 2 cm, i.e. leaving the gate costs
≈10% of one component — small compared with the energy/smooth budget the policy is also
optimising. The mismatch is between the *evaluated* gate and the *trained* kernel.

**Change.** `mdp.rewards.r_success` gains `gate_threshold`, `gate_penalty`, `gate_window_steps`:
every step with `||p_ee − p_target|| > gate_threshold` inside the final `gate_window_steps`
steps loses `gate_penalty` from the success component. Exposure is
`--success-gate-penalty P`, `--success-gate-threshold M`, `--success-gate-window-steps N` in
both `train_morl.py` and `evaluate_bc_sweep.py`; defaults are `0 / 0.05 / 0` (exactly E2).
`success_gate_window_steps` matters: charging the penalty over the whole episode would also
reward a faster reach, i.e. a speed axis, not the terminal-accuracy axis under test.

**Why the oracle stays comparable.** With `N=100` of 500 steps the window is the last 2 s, where
the oracle BC is already inside the gate, so its success return is unchanged; the penalty only
moves policies that are *outside* the gate at the end. Cross-policy deltas therefore keep the
same meaning as in §27.14–§27.20, and the change cannot by itself manufacture a λ trade-off.

**Pre-registered v3 pilot (written before running).** One training seed (42), two λ settings,
everything else identical to §27.16/§27.20 (`RAD=0.5`, 20 critic warmup iters, fixed schedule,
lr `1e-5`, frozen std, 8 envs × 24 steps, 200 iters, cap 0.3, T=10 s):

| knob | value |
| --- | --- |
| `--success-gate-penalty` | `0.5` |
| `--success-gate-threshold` | `0.05` m (unchanged) |
| `--success-gate-window-steps` | `100` (last 2 s of 10 s) |
| λ settings | `(0.6, 0.25, 0.15)` and `(1, 0, 0)` |
| checkpoint rule | unchanged: eval iters 50/100/150/199 on seeds 42–45 (64 eps), first `success ≥ 0.90`, stop at first later drop `< 0.90` |
| final claims | held-out seeds 50–57 (128 eps), training seed as the unit of analysis |

`P=0.5` is 100× the `0.1·d` distance term at the gate boundary (`0.005`) and caps a fully
failing policy's success return at `−50` over the window, i.e. it exceeds the largest observed
interior energy gain (`+39.0`) but stays below a whole-episode energy return (`≈270`). That is
the smallest round number that makes gate failure dominate the λ-weighted objective at
`λ_success = 0.6` (`0.6 × 50 = 30` vs `0.25 × 39 ≈ 10`).

**Pre-registered decision rules.**

1. *Mechanism (D1):* the gate run must keep `success ≥ 0.90` at **all four** checkpoints for
   seed 42 (collapse removed, as in §27.20) **and** end with
   `explained_variance_success > 0.3` at iteration 199. If either fails, the
   "success signal too weak" explanation is rejected and CPU-scale residual finetuning stops;
   the result is written up as a negative result.
2. *λ direction (D2):* the pilot only counts as a λ-direction signal if, at the selected
   checkpoint, the paired 128-episode holdout gives `|Δ smooth| > 13` **or**
   `|Δ energy| > 1` versus the oracle while success stays within `0.02`. Those thresholds are
   the §27.19 noise-control band.
3. If D1 passes and D2 fails, the single follow-up is `RAD=0.012` **combined with** the gate
   (one run, seed 42, same λ pair) — not a λ grid and not a separate RAD sweep.
4. No Pareto, ideal/nadir, or hypervolume claim under any outcome of this pilot.

**Test coverage.** `tests/test_objective_variants.py` asserts (a) the gate defaults are off
(`penalty=0`, `threshold=0.05`), (b) the penalty applies only outside the threshold and is
exactly `P` at that point, and (c) `gate_window_steps` disables the penalty early in the episode
and enables it inside the terminal window. Full suite: `45 passed`.

### 27.22 Gate-aligned v3 pilot: negative result, CPU residual finetuning closed (2026-12-07)

Pre-registered in §27.21 before any run. Two seed-42 runs, identical to §27.16 except
`--success-gate-penalty 0.5 --success-gate-window-steps 100` (last 2 s of 500):

**Wiring verification.** The gate is only useful if it is (a) actually active and (b) leaves
the oracle comparable.

| evaluation | n | success | `R_energy` | `R_smooth` | `R_success` |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle BC, ungated (§27.19) | 128 | 0.984 | −267.23 | −234.93 | 283.95 |
| oracle BC, gate `P=0.5,w=100` | 128 | 0.984 | −267.23 | −234.93 | **283.17** |
| v1 interior m100, ungated | 64 | 0.297 | −326.72 | −219.09 | 246.61 |
| v3 interior m100, gated | 64 | 0.219 | −339.66 | −213.38 | **197.80** |

The oracle loses `0.78` over 128 episodes (`0.006`/episode: a few boundary steps), while a
policy that ends out of the gate loses `48.8` of the maximum `50`. The penalty therefore acts
exactly on the intended terminal window and leaves the success reference intact, so the
comparison keeps the meaning it had in §27.14–§27.20.

**D1 — mechanism: rejected.** Checkpoint rule (seeds 42–45, 64 episodes each):

| iter | 50 | 100 | 150 | 199 |
| --- | ---: | ---: | ---: | ---: |
| interior `(0.6,0.25,0.15)` success | 1.000 | **0.219** | not run (rule stopped) | |
| interior `ev_success` | −0.040 | −0.068 | −0.417 | −0.281 |
| control `(1,0,0)` success | 0.688 | 0.609 | **1.000** | 0.969 |
| control `ev_success` | −0.043 | +0.026 | −0.315 | −0.292 |

The interior-λ collapse is unchanged (`1.000 → 0.219` at iter 100) and `ev_success` ends at
`−0.281`, statistically indistinguishable from the ungated `−0.284` (§27.20). Making the 5 cm
gate cost `50` units over the last 2 s did **not** make the success head learnable at this
batch size, so "the soft kernel starves the success critic" is rejected as the cause. The
success-only control is the one setting that does not stay collapsed, but it oscillates
(`0.688 → 0.609 → 1.000 → 0.969`), so even there the critic is not tracking stably.

**D2 — λ direction: rejected.** Rule: `|Δsmooth| > 13` or `|Δenergy| > 1` vs oracle **while
success stays within `0.02`**. Held-out seeds 50–57 (128 paired episodes):

| policy | success [95% CI] | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| oracle BC | 0.984 [0.961, 1.000] | −267.23 | −234.93 |
| interior `(0.6,0.25,0.15)` @50 | 0.961 [0.929, 0.992] | −252.32 | −242.02 |
| control `(1,0,0)` @150 | 0.953 [0.914, 0.984] | −251.76 | −253.62 |

Paired deltas (n=128):

| contrast | success | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| interior − oracle | −0.023 [−0.055, +0.000] | +14.92 [+13.80, +16.03] | −7.09 [−8.04, −6.05] |
| control − oracle | −0.031 [−0.062, −0.008] | +15.47 [+14.15, +16.87] | −18.69 [−19.67, −17.72] |
| interior − control | −0.008 [−0.023, +0.000] | +0.55 [−0.08, +1.22] | −11.61 [−12.62, −10.60] |

Both learned points pay `0.023–0.031` success against the oracle, outside the `0.02` tolerance,
so D2 fails by its own conjunction. More decisively, the **success-only control is
indistinguishable from the interior point on energy** (`+0.55 [−0.08, +1.22]`, CI covers zero)
and *worse* on smoothness (`−11.6`): λ does not order either non-success axis. Successful
objectives remain un-ordered, not merely noisy.

**Verdict (pre-registered rule 1).** Both D1 and D2 fail → the weak-success-signal explanation
is rejected and **CPU-scale residual finetuning stops**; this is recorded as a negative result,
not as a Pareto point, and no hypervolume/ideal/nadir is computed. Four independent knobs have
now been falsified at this scale: objective definition (E1→E2, §27.15), residual magnitude
(`0.5 → 0.006`, §27.18/§27.20), the success gate (§27.22), and λ (interior vs control, above).
The common factor is the 8 env × 24 step = 192-transition update with three critic heads: the
only run whose success survives (λ=(1,0,0)) is also the only one that stops asking the critic
to trade heads. The remaining CPU-viable option is a staged curriculum (success head only, then
unfreeze energy/smooth), which is *not* pre-registered here; the plan's primary route stays
GPU-scale training from scratch (decision (a) in the 2026-12-05 snapshot). Either way, no
front claim until a λ change moves the objectives beyond the §27.19 noise band on ≥2 training
seeds.

**Visual artifacts (durable copy).** The rendered comparison for §27.22 lives in
`docs/visuals/2026-12-07-v3-gate/`: `index.html` (open in a browser) with the zoomed final frames,
contact sheet, error-vs-time traces, tool-tip paths, one MP4 per policy, the per-episode
final-error strip, and the checkpoint trajectories. It was produced with
`sim/ur5e_mjlab/visualize_policies.py` and `sim/ur5e_mjlab/plot_policy_comparison.py`, whose
default output directory is now inside the repo (`docs/visuals/`) rather than `/tmp`.
The single-target rollouts are illustrative (seed 42); the 64/128-episode strips and the
trajectory plot are the evidence.

### 27.23 Sign correction and pre-registered CPU diagnostics (2026-12-07)

**Correction.** §27.18 and §27.21 are corrected in place: `R_energy` is a negative cost, so
`−303.31` is worse than `−273.13`, not better. The v1 control/interior comparison also mixed
iterations (control @199 vs interior @50). On the matched T44 @50 pair the interior point uses
`5.7` less effort and is `7.8` less smooth, i.e. the λ direction, so "the interior weights do not
buy effort" is withdrawn. F6 is relabelled **not established at n=3**, not failed.

**Diagnostic 1 — matched-iteration λ contrast (existing checkpoints, no training).**
Script `sim/ur5e_mjlab/matched_lambda_contrast.py`. Arms: interior `λ=(0.6,0.25,0.15)` and control
`λ=(1,0,0)`, same recipe, same iteration, paired on held-out H50–H57 × 16 envs at cap 0.3 / 10 s
with `--residual-max-delta 0.5`. PASS requires all three: interior effort gain `> 0.74` (the §27.19
band), `|Δsuccess| <= 0.02`, both arms `>= 0.90` success. Failure means the λ-specific effort effect
is below the perturbation band at this scale; the next question is conditioning/sample scale, not
the task. Episode-level CIs only — one pair is one training seed.

**Diagnostic 2 — scripted IK posture census (no training).**
Script `sim/ur5e_mjlab/ik_posture_census.py`. For fixed targets, solve IK from several joint-seed
basins into distinct feasible postures, then score each with inverse dynamics: effort
`Σ (τ_j/F_max,j)²`, path smoothness `Σ qddot²/1e4`, collisions and joint limits, final error against
the 5 cm gate. PASS requires an effort spread across feasible postures larger than the `0.74` band
*and* at least one non-dominated (effort, smoothness) pair. A posture census does not establish a
Pareto front; it answers whether the redundant arm admits an effort trade-off at all.

**Decision table.** Both pass → GPU-scale preference training is justified. Diagnostic 1 fails →
investigate preference conditioning. Diagnostic 2 fails → revisit task/objective design before
scaling. A failed CPU diagnostic is not a reason to buy a GPU; a passing one is not proof that GPU
training works.

### 27.24 CPU diagnostics: posture census passes, matched-iteration λ contrast invalid (2026-12-08)

Both diagnostics pre-registered in §27.23 were run on CPU with no training. Raw JSONs are in
`/home/rahat/log/rsl_rl/ur5e_eval/2026-12-08/`.

**Diagnostic 2 — scripted IK posture census: PASS.** Four sampled targets (seed 7, cap 0.3, 10 s),
six distinct postures each from null-space walks, all reaching the target (final error 5–9 mm,
success `1.00`, zero self-collision). Effort spread per target is `55.0 / 108.0 / 121.5 / 60.4`
units against the `0.74` band, with `14 / 14 / 11 / 11` non-dominated effort–smoothness pairs.
Example, target 1: effort `−153.02` with smoothness `−473.93` at one posture versus `−207.98` with
`−196.37` at another. The redundant arm therefore expresses a genuine effort/smoothness trade-off
at fixed target, fixed success and fixed cap, and the trade-off is large relative to the noise
bands. The smoothness magnitudes come from a scripted rate-limited ramp, not a learned policy, so
they are not comparable to the policy tables; the ordering and the effort spread are the result.

**Diagnostic 1 — matched-iteration λ contrast: FAIL, because the pair is not competence-matched.**
Interior gate `λ=(0.6,0.25,0.15)`@50 versus control gate `λ=(1,0,0)`@50, T42, H50–H57 × 16 envs
(128 pairs, cap 0.3, 10 s, `RAD=0.5`): success `0.961` vs `0.695`, effort `−252.32` vs `−219.16`
(`Δ −33.15 [−35.98, −29.87]`), smoothness `−242.02` vs `−271.67` (`Δ +29.66 [+27.79, +31.39]`).
All three pre-registered clauses fail. The cause is competence, not preference: at iteration 50 the
control is still learning to reach (`0.695 < 0.90` floor), so its effort and smoothness are those
of a partially failing policy. No matched-iteration checkpoint pair exists in these runs with both
arms at `≥ 0.90` success — the success curves of the two objectives are offset by more than 100
iterations. This pair therefore does not test λ, and it must not be read as evidence either way.

**Consequence for the decision table.** Census pass means the environment does contain an
achievable trade-off, so the CPU failures are not a statement about the task. λ steering along that
trade-off is still unestablished. The next CPU step is a *success-matched* contrast (choose the
control checkpoint whose validation success is closest to the interior arm's and report the age
gap as a confound), not another same-iteration comparison. GPU scale is not justified by these two
results alone.
