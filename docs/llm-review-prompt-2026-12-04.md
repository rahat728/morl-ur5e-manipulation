# Review request: from BC baselines to a defensible interior-λ MORL point

You are reviewing a robotics/MORL research pipeline. Be concrete and critical. I need design guidance, not encouragement. Focus on what is scientifically defensible for an IEEE RA-L paper, what is likely an artifact, and the next CPU/GPU experiments.

## Project and constraints

- 4-month fast-track paper: vision-guided multi-objective RL for UR5e manipulation in dynamic environments, targeting arXiv then IEEE RA-L.
- Current stage: **pre-vision MORL baseline** — proprioceptive UR5e reaching in MuJoCo/mjlab, 3 objectives, no point-cloud policy yet.
- Local machine: **no CUDA** (`torch.cuda.is_available() == False`), 4 CPU cores, ~7.6 GB RAM. Current training is 8 envs × 24 steps at ~108 env steps/s. A 1024-2048 env GPU run is planned but not currently possible.
- Action space: 6-D joint-position targets. A **0.6 rad/s** joint-target rate limiter is the selected deployment cap; recent oracle/interior experiments use **0.3 rad/s** and 10 s episodes.
- Success gate: `position_error < 0.05 m` at the final step (not sticky "ever"), no self-collision. Evaluation protocol for recent comparisons: **8 seeds × 16 envs = 128 paired episodes**, same targets across policies, percentile bootstrap CIs, paired deltas.

## What was already established before this review

- A closed-loop IK expert generates random-target demonstrations under the rate cap.
- BC gives a working success baseline: 40 epochs, batch 256, lr 1e-3, 2×128 ELU MLP, 6-D Gaussian action head with learned state-independent `std`.
- A 5-seed, 16-env gate on the original capped BC: final error `0.0186 m`, final/dwell-20 success `0.9625`, EE p95 `0.39 m/s`, zero collisions. The 3/80 misses are far targets that time out; report honestly.
- The old MORL objective pair was `-Σ|force·velocity|` (absolute mechanical power) and `-Σ qddot²/1e4`. On BC rollouts they were strongly correlated (`energy-smooth ρ = +0.879` per step; cross-cap `ρ ≈ +0.999`), so the old "front" was effectively a speed knob. The old anchored CPU vertex front is **not numerically comparable** to the new runs and must not be used for hypervolume.
- The adaptive-KL LR schedule was a major collapse cause. `MultiHeadPPO` now supports `--schedule fixed`; fixed lr `1e-5` kept λ=(1,0,0) at `1.000` success at iteration 150 (`0.9375` at 199) from BC. Fixed LR is necessary but not sufficient.

## New work since that baseline (E1 objective redesign)

### Objectives now used

The MORL vector is `(success, energy, smooth)` with env weights `1/s_c`, where fixed scales are:

- success scale `1.0` (unchanged success shaping; self-collision folded into the success head);
- energy scale `1000.0`, with

  `r_energy_force_sq = -Σ_j (F_j / force_scale)^2`

  intended as a holding-torque / copper-loss proxy rather than absolute mechanical power;
- smooth scale `0.01`, with

  `r_action_rate = -||a_t - a_{t-1}||² / scale`

  on the raw action, so the joint-target rate limiter does not mask the penalty.

Legacy single-objective gates still use absolute power + acceleration. `get_reward_vector(env).sum(-1) == env.reward_buf` is asserted.

Per-step correlations on a BC rollout under the new terms:

| Pair | Old objectives | New E1 objectives |
| --- | ---: | ---: |
| success–energy | +0.847 | +0.558 |
| success–smooth | +0.774 | +0.120 |
| energy–smooth | +0.879 | −0.087 |

### 128-episode BC speed sweep under E1

Frozen capped BC actor (`random_target_large_lr06`), caps 0.2-0.6, T=6/10 s, 8 seeds × 16 envs. Key rows (mean; 95% bootstrap CI in the raw files):

| T | cap | success | `R_energy` | `R_smooth` |
| ---: | ---: | ---: | ---: | ---: |
| 6 s | 0.20 | 0.000 | −172.58 | −418.78 |
| 6 s | 0.30 | 0.547 | −171.53 | −418.88 |
| 6 s | 0.40 | 0.977 | −172.43 | −418.96 |
| 6 s | 0.60 | 0.977 | −174.58 | −419.07 |
| 10 s | 0.30 | 0.977 | −269.87 | −418.89 |
| 10 s | 0.60 | 0.977 | −272.86 | −419.07 |

Within a fixed policy, cap `0.2→0.6` now changes energy by only ~2-3 and smooth by ~0.3, while success still depends strongly on cap. So the new objectives are no longer a speed alias.

### IK-oracle BC baselines under E1

Two IK-oracle demonstration sets were cloned with the same BC pipeline:

- cap 0.45, 6 s, 76,800 samples → `random_target_lr045/model_0.pt`;
- cap 0.3, 10 s, 128,000 samples → `random_target_lr03/model_0.pt`.

128 paired episodes per condition:

| policy | T | cap | success | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle 0.45 | 6 s | 0.45 | 1.000 | −172.14 | −424.25 |
| oracle 0.45 | 6 s | 0.60 | 1.000 | −175.76 | −424.34 |
| oracle 0.30 | 10 s | 0.30 | 1.000 | −281.49 | −416.47 |
| oracle 0.30 | 10 s | 0.45 | 1.000 | −282.88 | −416.58 |
| oracle 0.30 | 10 s | 0.60 | 1.000 | −284.56 | −416.68 |

Paired deltas (oracle − broad BC at matched cap/horizon):

| comparison | success | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| T=6 s, cap 0.60, oracle 0.45 | +0.023 [+0.000,+0.055] | −1.18 [−2.11,−0.18] | −5.27 [−6.51,−4.00] |
| T=10 s, cap 0.30, oracle 0.30 | +0.023 [+0.000,+0.055] | −11.62 [−13.45,−9.64] | +2.42 [+0.90,+3.98] |
| T=10 s, cap 0.60, oracle 0.30 | +0.023 [+0.000,+0.055] | −11.70 [−13.64,−9.73] | +2.40 [+0.86,+3.85] |

The success advantage is 3/128 discordant episodes (exact McNemar p=0.25): treat oracle BCs as matching the gate, not significantly dominating it. The meaningful result is the **policy-level trade-off**: the cap-0.3 oracle is smoother but energy-hungry; the cap-0.45 oracle is faster/less smooth. Cross-policy energy–smooth correlation is `−0.961` at T=10 s (a trade-off, not redundant coupling), and `+0.361` at T=6 s.

## First interior-λ training attempts

All runs start from the cap-0.3/10 s oracle BC, use `--preference-mode none` (24-D actor), fixed λ=(0.6, 0.25, 0.15), fixed lr `1e-5`, 1 epoch, 4 minibatches, 8 envs × 24 steps, cap 0.3, 10 s, frozen action `std`, 200 iterations.

### Anchor 100 → success collapse

| checkpoint | success (64 ep, seeds 42-45) | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| BC init | 1.000 | −281.49 | −416.47 |
| iter 50 | 0.578 | −246.94 | −418.37 |
| iter 100 | 0.578 | −208.22 | −415.00 |
| iter 150 | 0.609 | −322.78 | −411.15 |
| iter 199 | 0.016 | −235.34 | −402.23 |

Anchor 100 is too weak once penalty heads are active; energy/smooth move but the reach basin is lost by iteration 50.

### Anchor 1000 → a good transient, then collapse

| checkpoint | success (64 ep, seeds 42-45) |
| --- | ---: |
| iter 50 | 0.641 |
| iter 100 | **1.000** |
| iter 150 | 0.891 |
| iter 199 | 0.438 |

The iter-100 checkpoint was selected by validation success on seeds 42-45, then evaluated on **held-out seeds 50-57 (128 paired episodes)** against the oracle BC on the same targets:

| policy | success | `R_energy` | `R_smooth` |
| --- | ---: | ---: | ---: |
| oracle 0.3 BC | 0.984 | −277.91 | −428.25 |
| interior λ, iter 100 | 0.984 | **−265.18** | **−416.13** |

Paired deltas (interior − oracle):

- `R_energy`: **+12.73 [+11.17,+14.37]** (better; less negative)
- `R_smooth`: **+12.12 [+11.45,+12.81]** (better)
- success: **+0.000** (both 126/128)

On the original seeds 42-49 the same checkpoint gives `1.000` success, energy `+12.34 [+10.84,+14.03]`, smooth `+11.78 [+11.13,+12.43]` versus the oracle. It also matches the broad-BC sweep success (`0.977`) and improves smoothness by `+14.2` with energy statistically tied.

**Caveat:** this is one training seed, one λ, and a checkpoint selected by validation success. Later checkpoints collapse (`0.891`, then `0.438`), so the result could be a transient or a checkpoint-selection artifact. A seed-43 replication is running but not yet evaluated. There is no λ front or hypervolume yet.

## Implementation details relevant to the questions

- `MultiHeadPPO` subclasses installed rsl_rl PPO; 3-head critic; per-head GAE; per-head advantage normalisation over the rollout; fixed reward weights; optional PCGrad (currently off the main path); optional frozen-BC action-mean MSE anchor (`--bc-anchor-coef`).
- `train_morl.py` now supports `--schedule {adaptive,fixed}`, `--desired-kl`, `--episode-length-s`, `--freeze-log-std`, `--bc-anchor-coef`, `--action-rate-limit`, `--success-mode`.
- The actor `std` is frozen at the BC value for these runs; only the action mean is trained.
- **Critic warmup is not implemented.** Value loss is still large (~190) at the end; `explained_variance_success` is ~0.75 but energy/smooth are less stable. No KL trust region against BC is implemented.
- 30 unit tests pass.
- Raw 128-episode rows and analysis logs: `/home/rahat/log/rsl_rl/ur5e_eval/2026-12-03/`.
- Main code: `sim/ur5e_mjlab/train_morl.py`, `morl/ppo.py`, `morl/config.py`, `mdp/rewards.py`, `evaluate_bc_sweep.py`, `analyze_bc_baselines.py`.

## What I need from you

Please answer concretely, with hyperparameters and acceptance criteria.

1. **Is the iter-100 interior-λ point credible?**
   - What checks distinguish a real policy improvement from a lucky checkpoint/transient or anchor artifact?
   - What is a defensible checkpoint-selection protocol when training success is non-monotonic?
   - How many training seeds and held-out seeds are needed before I can call this a Pareto point rather than a preliminary observation?

2. **What is the best CPU-feasible stabilization recipe?**
   - Rank: critic warmup, frozen vs trainable `std`, KL trust region against BC, residual policy `π_BC + Δ`, anchor coefficient/annealing, lower lr, fewer iterations, early stopping, reward rescaling.
   - Give a concrete schedule (coefficients, lr, epochs, iterations, eval cadence) that should preserve success while allowing energy/smooth to move.
   - Is anchor 1000 + early checkpoint defensible in a paper, or will reviewers call it "BC with noise" / cherry-picked?

3. **What λ grid should I run next?**
   - Which λ values, how many seeds, how many paired episodes per condition, and what success/smooth/energy movement counts as a win?
   - Should the first front use the 24-D fixed-weight actor (`--preference-mode none`) or switch immediately to the 27-D preference-conditioned actor (`--preference-mode fixed/sample`)?
   - Is a fixed-λ sweep acceptable for RA-L, or is a single preference-conditioned policy over λ required?

4. **Are the E1 objectives and scales defensible?**
   - Is `-Σ(F_j/force_scale)^2` the right "energy" for position actuators, or should it be torque-squared / positive-only mechanical power / electrical-power proxy?
   - Is raw action-rate the right smoothness term, or should it be jerk or joint acceleration after the rate limiter?
   - Any issues with the fixed scales `{success:1, energy:1000, smooth:0.01}`, saturation, or the sign of returns?
   - How should I normalize returns, choose ideal/nadir, and define the reference point for hypervolume? Is BC an acceptable ideal?

5. **What is the minimum publishable result?**
   - If I end with one λ point that dominates the oracle BC on energy/smooth at equal success, is that a paper? What additional front/baselines (PGMORL, Envelope, scalarized PPO, DP3) are needed?
   - How should I present checkpoint selection, single-seed results, and the old degenerate anchored front honestly?
   - What should be cut to keep the RA-L timeline?

6. **Give me a prioritized plan.**
   - First 24-48 hours on CPU, with exact experiments and expected outcomes.
   - What to do first when a GPU becomes available (env count, seeds, λ grid, steps, baselines).
   - A clear stop/go rule: what result would make you say "this is a real MORL contribution" vs "this is only an engineering appendix"?

Please structure the answer as:

1. diagnosis / most likely explanation,
2. prioritized experiment list with hyperparameters and acceptance criteria,
3. objective/algorithm changes,
4. paper-framing advice,
5. CPU plan now + GPU plan later.
