# Vision-Guided MORL for UR5e Manipulation

4-month fast-track: DP3 point-cloud encoder → multi-head MO critic (GCR-PPO-style) → preference-conditioned diffusion policy → UR5e, CMDP safety.

## Repo structure
- `calibration/` — robot kinematics calibration, camera extrinsics
- `configs/` — launch configs, network settings, hyperparameters
- `checkpoints/` — trained model checkpoints (gitignored, sync via external storage)
- `scripts/` — utility scripts (sim/real bring-up, data collection)
- `docs/` — plan docs, notes

## Machines
- **Laptop**: real UR5e control (ROS2 Jazzy, UR driver, MoveIt)
- **Lab PC**: IsaacLab/mjlab training (pending access)

## Single-objective learnability gate (CPU)

All sim code lives in `sim/ur5e_mjlab/`. Run commands from that directory.

Plain PPO plateaued around 0.35–0.43 m on the fixed reach target, so the
current stage uses IK imitation pretraining before PPO fine-tuning.

### 1. Generate IK demonstrations

The expert solves position-only IK from the robot's current joint state at
every step. Self-colliding steps are discarded.

```bash
uv run --with mjlab python generate_ik_demos.py \
  --episodes 12 --steps-per-episode 120 --num-envs 8 \
  --fixed-target \
  --output /home/rahat/log/rsl_rl/ur5e_demos/fixed_target.pt
```

Drop `--fixed-target` to demonstrate the random workspace box instead.

### 2. Behavior-clone the actor

```bash
uv run --with mjlab python behavior_clone.py \
  --demos /home/rahat/log/rsl_rl/ur5e_demos/fixed_target.pt \
  --output-dir /home/rahat/log/rsl_rl/ur5e_bc/fixed_target \
  --epochs 25
```

This writes a PPO-compatible checkpoint at `model_0.pt` and prints a
deterministic rollout (position error / success / self-collision).

### 3. Fine-tune with PPO

```bash
uv run --with mjlab python train_single_objective.py \
  --objective success --fixed-target \
  --resume /home/rahat/log/rsl_rl/ur5e_bc/fixed_target/model_0.pt \
  --iterations 300 --num-envs 8 --steps-per-env 24 --device cpu
```

The success gate is `position_error < 0.05 m` with non-zero
`episode_success`. Energy/smooth objectives and MORL stay blocked until this
gate passes.

### 4. Single-objective gate results

Use `evaluate_objective.py` for deterministic checks of any objective:

```bash
uv run --with mjlab python evaluate_objective.py \
  --objective smooth \
  --checkpoint /home/rahat/log/rsl_rl/ur5e_smooth_only/20261201_183707/model_99.pt \
  --steps 150 --num-envs 8 --seed 42
```

Pass criteria and current records (CPU, 8 envs, 150 steps, seed 42 unless
noted):

| Objective | Pass criterion | Result |
| --- | --- | --- |
| `success` | final `position_error < 0.05 m` and `episode_success > 0` | BC `ur5e_bc/random_target_large/model_0.pt`, 16 envs x 150 steps, seeds 42-46: error `0.0125 m`, final/episode success `1.00/1.00`, self-collision `0.00` |
| `energy` | finite reward with a clear reduction in `\|actuator_force * joint_vel\|` vs random actions; collapse toward zero action is expected for energy-only | `ur5e_energy_only/20261201_180209/model_99.pt`: reward `-3.32` vs random `-180.04`, mean joint vel `0.037` vs `0.780 rad/s`, no self-collision. Learnability passed; not a deployable task policy (`episode_success 0`). |
| `smooth` | finite reward with reduced `sum(qddot^2)` vs random actions and no self-collision | `ur5e_smooth_only/20261201_183707/model_99.pt`: reward `-0.160` vs random `-16.51`, mean `qddot^2` `1412` vs `140944`, no self-collision. Learnability passed only after scaling the raw acceleration penalty by `acc_scale=1e4`; the unscaled penalty produced unstable `-1e7`-scale rewards and did not pass. |

`mdp/mo_utils.get_reward_vector()` now respects the env's `scale_by_dt`
setting, so `get_reward_vector(env).sum(-1) == env.reward_buf` for both scaled
and unscaled configs. This is required before wiring the multi-head GCR-PPO
critic.
