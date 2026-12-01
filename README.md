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
