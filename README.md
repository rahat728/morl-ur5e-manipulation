# Vision-Guided MORL for UR5e Manipulation

4-month fast-track: DP3 point-cloud encoder → multi-head MO critic (GCR-PPO-style) → preference-conditioned diffusion policy → UR5e, CMDP safety.

This README records **what has been built so far, how it works, what was measured, and what is deliberately still deferred**.

---

## 1. Current status

| Stage | Status |
| --- | --- |
| Design spec (`docs/momdp_spec.md`) | Done |
| Vendored GCR-PPO implementation (`algorithms/rsl_rl_gcr_ppo/`) | Done, **not yet wired into mjlab** |
| UR5e entity / MJCF / viewers in mjlab | Done |
| Reaching MOMDP env with 3 reward terms + vector-reward helper | Done |
| Single-objective **success** learnability gate | **Passed** (IK → BC baseline) |
| Single-objective **energy** learnability gate | Passed (expected near-still optimum) |
| Single-objective **smooth** learnability gate | Passed after reward rescaling |
| Multi-head GCR-PPO / preference-conditioned MORL | **Next** |
| CMDP safety constraints | Deferred (Month 3) |
| Vision / DP3 point-cloud policy | Deferred (after MORL baseline) |

Git history:

```text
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
  4-month-plan.md            Overall schedule
sim/ur5e_mjlab/              All current simulation/training/eval code
  reaching_env_cfg.py        ManagerBasedRlEnvCfg for the reaching task
  ur5e_constants.py          UR5e entity config
  assets/.../ur5e.xml        UR5e MJCF (joint limits tuned)
  mdp/
    commands.py              ReachingCommand / target geometry / success metrics
    observations.py          target_pos_b, ee_to_target_b
    rewards.py               r_success, r_self_collision, r_energy, r_smooth
    mo_utils.py              get_reward_vector(env) for the future multi-head critic
  single_objective_setup.py  Shared env/runner config for all gate runs
  generate_ik_demos.py       Closed-loop IK expert → (obs, action) dataset
  behavior_clone.py          BC pretraining → PPO-compatible checkpoint
  train_single_objective.py  Stock rsl_rl PPO on one objective at a time
  evaluate_policy.py         Success-gate deterministic evaluator
  evaluate_objective.py      Any-objective deterministic evaluator
  view_policy.py             Viser live 3D viewer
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
- Timer is `60 s` (10× episode length), so resampling never happens mid-episode.
- `difficulty="fixed"` uses `(0.4, 0.0, 0.3)` m for deterministic debugging and the original fixed-target experiments.
- Publishes `position_error = ||p_ee - p_target||` and `episode_success = (error < success_threshold)` where `success_threshold = 0.05 m`.

### 3.3 Observations

Actor and critic both receive the same **proprioceptive-only** 24-dim observation:

| Term | Dim | Noise during training |
| --- | --- | --- |
| `joint_pos` (relative to home) | 6 | uniform ±0.01 rad |
| `joint_vel` (relative) | 6 | uniform ±1.5 rad/s |
| `target_pos_b` (target in base frame) | 3 | none |
| `ee_to_target_b` (EE→target in base frame) | 3 | uniform ±0.01 m |
| `actions` (last action) | 6 | none |

`play=True` disables corruption, which is what all deterministic evals and viewers use. Vision/DP3 is explicitly a later stage.

### 3.4 Reward terms (`mdp/rewards.py`)

All terms are written as **maximise** signals, matching the MORL vector-reward convention.

**`r_success`** — coarse + fine Gaussian kernels plus a dense distance term:

```text
r_success = 0.5 * [ exp(-d²/std²) + exp(-d²/std_fine²) ] - distance_weight * d
d = ||p_ee - p_target||
```

Gate values: `std=0.5`, `std_fine=0.1`, `distance_weight=0.1`.
Why: the original single coarse kernel gave almost no far-field gradient and was nearly flat at the 5 cm threshold; kernel-only PPO stalled around 0.35–0.43 m. The fine kernel preserves near-goal gradient and the distance term carries the policy through the mid-field.

**`r_energy`**:

```text
r_energy = -sum_i |actuator_force_i * joint_vel_i|
```

Uses `actuator_force`, not `joint_torques`, because mjlab does not implement `joint_torques` for this actuation. This is valid here: the MJCF has one direct position actuator per joint, so actuator space and joint space align 1:1.

**`r_smooth`**:

```text
r_smooth = -sum_i qddot_i² / acc_scale
```

`acc_scale = 1e4`, set in `reaching_env_cfg.py`. Raw `sum(qddot²)` is ~`1e4–1e5` per step under random position-controlled actions, which made PPO's value target ~`-1e7` and unstable. Dividing by `1e4` brings it into the same range as success (≈0–1) and energy (≈−1 to −10).

**`r_self_collision`** — not one of the three MORL objectives, but a gate-time safety signal. A `ContactSensor` watches contacts *inside the robot subtree* (not ground contacts). With force history enabled, it counts substeps where contact force exceeds `5 N`. The success gate adds it with weight `-0.5` because PPO found a posture pushing `upper_arm_link` through `wrist_2_link` in 281/300 steps.

Terminations: only `time_out`. CMDP safety terminations are deliberately not faked yet.

### 3.5 Vector rewards for MORL

`mdp/mo_utils.get_reward_vector(env)` returns `[num_envs, 3]` in the order `success, energy, smooth`.

Older mjlab versions store only `_step_reward`, which is the **unscaled** rate (`raw_value * weight`). It was being multiplied by `dt` even when `scale_rewards_by_dt=False`. This was fixed:

- if `_scale_by_dt` exists → multiply by `env.step_dt` only when true,
- else if legacy `_scale` exists → use that,
- else fall back to `env.step_dt`.

`smoke_test_env.py --device cpu` now asserts `get_reward_vector(env).sum(-1) == env.reward_buf` for both scaled and unscaled configs. This correctness is a prerequisite for the multi-head critic.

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

- Jacobian from `attachment_site`;
- solve `(J Jᵀ + λ²I) Δq = Jᵀ e`;
- null-space bias toward home with `posture_gain=0.02` to avoid folded configurations;
- clip steps to `0.2 rad`, clamp to the same 90%-of-range joint limits mjlab uses;
- wrap solutions to the branch nearest the current `q`.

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

### 4.3 Step 2 — behavior cloning

`behavior_clone.py`:

- loads demos, 90/10 shuffled train/val split;
- optimises the **PPO actor only** with Adam (`lr=1e-3`, `weight_decay=1e-5`) on MSE `(pred_action - expert_action)²`;
- gradient-norm clip `1.0`;
- default 25 epochs, batch size 256;
- writes the actor's distribution std as `0.05` so later PPO exploration is small but non-zero;
- saves `model_0.pt` in exactly the rsl_rl runner format, so `--resume` works;
- prints a deterministic rollout and writes `bc_history.json`.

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

CLI knobs added for the conservative sweep: `--learning-rate`, `--num-learning-epochs`, `--num-mini-batches`, `--init-std`, `--entropy-coef`, `--std-fine`, `--distance-weight`, `--self-collision-weight`. `--iterations` is the **target total** iteration count; with `--resume`, only the remaining iterations are run.

Result: **fine-tuning regressed**. Both the older v7 finetune (`lr=3e-4`, init std large) and a conservative run (`lr=3e-5`, 1 epoch, `init_std=0.05`, `entropy_coef=0.0`) were worse than pure BC. Therefore the **BC checkpoint is the success-gate baseline**, not PPO.

### 4.5 Deterministic evaluation

`evaluate_policy.py` (success) and `evaluate_objective.py` (any objective):

- load only the actor, set `eval()`, disable observation corruption via `play=True`;
- run deterministic actions for 150 steps;
- report final `position_error`, `episode_success` (max over the episode), self-collision fraction, reward, and physical magnitudes.

`evaluate_objective.py` additionally reports mean absolute action, joint velocity, joint acceleration, `mean ||qddot||²`, and the per-term reward vector.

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

Current viewers (started on request):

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

Expected visuals: BC reaches the moving target; energy-only stays almost still; smooth-only moves slowly with low acceleration. The latter two ignore the target because their single-objective rewards contain no success term.

---

## 5. Results so far

### 5.1 Success gate — **passed**

Baseline checkpoint: `/home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0.pt`

Protocol: random targets, 16 envs × 150 steps, seeds 42–46.

| Metric | Mean |
| --- | --- |
| Final `position_error` | **0.0125 m** |
| Final success (`error < 0.05 m`) | **1.00** |
| `episode_success` (any step) | **1.00** |
| Self-collision fraction | **0.00** |

Comparisons that motivated choosing BC:

| Policy | Final error | Final / episode success |
| --- | --- | --- |
| BC (`model_0.pt`) | 0.0135 m (seed 42) | 1.00 / 1.00 |
| Old PPO finetune `.../20261201_133326/model_99.pt` | 0.0969 m | 0.00 / 0.00 |
| Conservative PPO finetune `.../20261201_172514/model_119.pt` | 0.0423 m | 0.75 / 0.81 |
| Conservative PPO finetune, 5-seed mean | 0.0445 m | 0.713 / 0.788 |

### 5.2 Energy gate — **learnability passed**

Checkpoint: `/home/rahat/log/rsl_rl/ur5e_energy_only/20261201_180209/model_99.pt`

| Condition | Mean reward | Mean \|joint vel\| | Mean \|power\| |
| --- | --- | --- | --- |
| Trained energy policy | -3.32 | 0.037 rad/s | ~3.3 |
| Random actions | -180.04 | 0.780 rad/s | ~180 |
| Zero actions | -0.128 | 0.0015 rad/s | ~0.13 |

Interpretation: the signal is clearly learnable, but the energy-only optimum is to almost stop moving. This is expected and is why energy cannot be used alone; it must be combined with success in the MORL objective vector. No self-collisions were observed. `episode_success = 0` because there is no success reward in this gate.

### 5.3 Smooth gate — **passed after rescaling**

Old (unscaled) attempt: `/home/rahat/log/rsl_rl/ur5e_smooth_only/20261201_181116/model_99.pt` produced ~`-1e7`-scale rewards, huge value loss, and did **not** pass.

New (scaled by `acc_scale=1e4`): `/home/rahat/log/rsl_rl/ur5e_smooth_only/20261201_183707/model_99.pt`

| Condition | Mean reward | Mean `sum(qddot²)` |
| --- | --- | --- |
| Trained smooth policy | -0.160 | 1412 |
| Random actions | -16.51 | 140944 |
| Zero actions | ~0.0 | ~0.03 |

Interpretation: after scaling, PPO reduced acceleration by ~100× versus random actions with finite rewards and zero self-collisions. Like energy, the smooth-only policy does not pursue the target; that is expected.

---

## 6. Gate criteria used

| Objective | Pass criterion | Current result |
| --- | --- | --- |
| `success` | final `position_error < 0.05 m` and `episode_success > 0` on random-target eval | Pass (BC: 0.0125 m, 1.00/1.00) |
| `energy` | finite reward with a clear reduction in `\|actuator_force · joint_vel\|` vs random actions; collapse toward zero is acceptable for a *learnability* check | Pass (-3.32 vs -180.04) |
| `smooth` | finite reward with reduced `sum(qddot²)` vs random actions and no self-collision | Pass only after `acc_scale=1e4` (1412 vs 140944) |

These are **learnability gates**, not deployment policies. Only the success objective currently has a task-performance threshold; energy and smooth are checked for a usable optimisation signal.

---

## 7. Checkpoint inventory

All paths are under `/home/rahat/log/rsl_rl/` (gitignored).

| Purpose | Path |
| --- | --- |
| BC demos (random target) | `ur5e_demos/random_target.pt` |
| **BC success baseline** | `ur5e_bc/random_target_large/model_0.pt` |
| Old PPO finetune (regressed) | `ur5e_success_only/20261201_133326/model_99.pt` |
| Conservative PPO finetune (regressed) | `ur5e_success_only/20261201_172514/model_119.pt` |
| Energy gate checkpoint | `ur5e_energy_only/20261201_180209/model_99.pt` |
| Smooth gate checkpoint (unscaled, failed) | `ur5e_smooth_only/20261201_181116/model_99.pt` |
| **Smooth gate checkpoint (scaled, passed)** | `ur5e_smooth_only/20261201_183707/model_99.pt` |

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
# 1. IK demos (random target = passing baseline)
uv run --with mjlab python generate_ik_demos.py \
  --episodes 12 --steps-per-episode 120 --num-envs 8 \
  --output /home/rahat/log/rsl_rl/ur5e_demos/random_target.pt

# 2. Behavior cloning
uv run --with mjlab python behavior_clone.py \
  --demos /home/rahat/log/rsl_rl/ur5e_demos/random_target.pt \
  --output-dir /home/rahat/log/rsl_rl/ur5e_bc/random_target_large \
  --epochs 25

# 3. Single-objective PPO (used for energy/smooth gates)
uv run --with mjlab python train_single_objective.py \
  --objective smooth --iterations 100 --num-envs 8 \
  --steps-per-env 24 --device cpu --seed 42

# 4. Deterministic eval
uv run --with mjlab python evaluate_objective.py \
  --objective smooth \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_smooth_only/20261201_183707/model_99.pt \
  --steps 150 --num-envs 8 --seed 42

# 5. Env / vector-reward consistency check
uv run --with mjlab python smoke_test_env.py --device cpu

# 6. Live viewer
uv run --with mjlab python view_policy.py \
  --checkpoint-dir /home/rahat/log/rsl_rl/ur5e_bc/random_target_large \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_bc/random_target_large/model_0.pt \
  --random-target --device cpu --port 8080
```
