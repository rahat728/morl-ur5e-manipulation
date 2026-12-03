# Review request: multi-objective PPO from a behavior-cloned UR5e reaching policy

You are reviewing a robotics/MORL research pipeline. Be concrete and critical. I need design guidance, not encouragement.

## Project

4-month fast-track paper targeting IEEE RA-L (arXiv first). Title direction: vision-guided multi-objective RL for UR5e manipulation in dynamic environments. The eventual pipeline is DP3 point-cloud encoder → multi-head MO critic (GCR-PPO-style) → preference-conditioned policy → UR5e, with CMDP safety. Right now we are at the **pre-vision MORL baseline**: proprioceptive UR5e reaching in MuJoCo/mjlab, 6 s episodes, 3 objectives.

Hard constraints:
- The local machine has **no CUDA GPU** (`torch.cuda.is_available() == False`). All current training is CPU: 8 envs × 24 steps, ~100 steps/s.
- A 1024–2048-env GPU run is planned but not currently possible.
- Timeline is 4 months total; we cannot spend months on this sub-problem.

## What is already validated

- A closed-loop IK expert generates random-target demonstrations under a `0.6 rad/s` joint-target rate cap. 57,600 samples, 24 episodes × 300 steps × 8 envs.
- Behavior cloning (40 epochs, batch 256, lr 1e-3) gives a **working success baseline**. Five-seed, 16-env, full 300-step gate: final position error `0.0186 m`, final and dwell-20 success `0.9625`, EE speed p95 `0.39 m/s`, zero self-collisions. The 3/80 misses are far targets that time out under the cap.
- The BC actor is a 2×128 ELU MLP with a 6-D Gaussian action head (state-independent learned `std`). Observations are 24-D proprioception + target position. A `0.6 rad/s` rate limiter clamps the *applied* joint target, while the raw action stays in the observation.

## MOMDP definition

Three reward terms, all per step. The env stores each term separately and the MORL algorithm reads the 3-vector; `sum(vector) == scalar reward buffer`.

1. **success**: `0.5*exp(-||p_ee - p_target||^2 / 0.5^2) + 0.5*exp(-||.||^2 / 0.1^2) - 0.1*||p_ee - p_target|| - 0.5*r_self_collision`. Roughly dense Gaussian shaping plus a small distance penalty; collision is folded into this head. Terminal success is `position_error < 0.05 m` at the last step.
2. **energy**: `-sum_j |actuator_force_j * joint_vel_j|` (negative absolute mechanical power). Position actuators, one per joint, 1:1 with joints.
3. **smooth**: `-sum_j qddot_j^2 / 1e4` (negative squared joint acceleration, scaled).

Fixed reward-term weights from measured BC magnitudes: `success=1.0`, `energy=0.1`, `smooth=10.0` (i.e. per-step energies divided by 10, smooth multiplied by 10). Per-step magnitudes at BC: success `0.934`, energy `-2.30` after scaling, smooth `-1.86` after scaling. So the 300-step returns are roughly `+280`, `-690`, `-560`.

Per-step correlation on the BC rollout: energy vs smooth `+0.879` (redundant); success vs energy `+0.847`; success vs smooth `+0.774`; energy vs `|Δaction|` `+0.005`; energy vs `|Δjerk|` `-0.446`.

## Algorithm

`MultiHeadPPO` subclasses rsl_rl PPO:
- 3-output critic, per-component GAE, bootstrap on timeouts per head.
- Per-minibatch, per-head advantage normalization: `Â_c = (A_c - μ_c)/σ_c`.
- Weighting: `A = Σ_c w_c Â_c`, then `κ = 1/std(A)`, surrogate uses `κ·A`. With preference conditioning, `w_c = λ_c^p / Σ λ_c^p`; for fixed-λ vertices we currently use a 24-D actor with constant `w = λ` (no λ input columns).
- Optional PCGrad for conflicting per-head actor gradients (kept as ablation; success is the only "task" head by default).
- Optional frozen-BC anchor added after this work: `+ coef * MSE(π_mean(s), π_BC_mean(s))` on the actor loss. It deep-copies the BC actor, freezes it, and is only a diagnostic/stabilizer for finetuning.

Evaluation pins λ, runs 300 deterministic steps, 16 envs, and reports success, min/max error, EE speed p95, collisions, and the three 300-step returns.

## The problem

**A. Unanchored finetuning from BC collapses the reach behavior.**
- `lr=3e-5`, 5 epochs, 200 iterations, λ=(1,0,0), 8 envs × 24 steps: success `1.00 → 0.00` by iteration 50; self-collisions `13%` by iteration 199.
- `lr=1e-6`, 1 epoch, 4 minibatches, `init_std=0.02`: success stays `1.00` for 5 updates, then `0.00` by 50.
- The BC actor is a narrow IK-generated basin; even small mean shifts leave the manifold, and the value heads are cold at the start.

**B. With the frozen-BC anchor, the fixed-λ vertex front is nearly degenerate.**
200 CPU iterations per vertex, 8 envs × 24 steps (≈38k samples/vertex), `lr=1e-5`, 1 epoch, anchor coef 1000, 16-env eval at matching λ:

| Policy | λ | Success | Min err (m) | EE p95 (m/s) | `R_success` | `R_energy` | `R_smooth` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BC baseline | (1,0,0) | 1.000 | 0.0117 | 0.405 | 172.79 | −156.62 | −48.61 |
| success vertex | (1,0,0) | 1.000 | 0.0122 | 0.408 | 172.35 | −158.32 | −46.90 |
| energy vertex (anchor 1000) | (0,1,0) | 1.000 | 0.0311 | 0.450 | 164.00 | −174.54 | −44.65 |
| smooth vertex | (0,0,1) | 0.375 | 0.0529 | 0.437 | 149.04 | −168.51 | −40.60 |
| equal vertex | (⅓,⅓,⅓) | 1.000 | 0.0309 | 0.416 | 163.29 | −158.17 | −44.04 |
| energy vertex (anchor 100) | (0,1,0) | 0.312 | 0.0633 | 0.383 | 143.93 | −148.40 | −44.72 |

The strong anchor holds the policy at BC, so the energy vertex gets **worse** energy (`−174.5` vs `−156.6`). The weak anchor improves energy ~5% (`−148.4`) but success drops to `0.31`. The smooth vertex lowers `R_smooth` (`−40.6`) but success drops to `0.375`. We do not consider this a Pareto front and have not built hypervolume on it.

## Questions I need answered

1. **Diagnosis.** Is the degenerate front primarily (a) undertraining (38k samples/vertex is tiny), (b) an objective-definition problem, (c) a BC-anchor strength problem, or (d) a PPO-from-narrow-BC problem? What would you check first to distinguish these?
2. **Energy objective.** Is `-Σ|force·vel|` the right "energy" objective, or should it penalize only positive mechanical power (`Σ max(force·vel, 0)`)? Does the absolute value create a perverse incentive near the target? Would you replace it with torque-squared, `|τ·q̇|` positive-only, or electrical-power proxy?
3. **Training recipe.** Given no GPU for now and a 4-month clock, what is the most credible path to a publishable fixed-λ front: (a) train multi-head PPO from scratch at 1024–2048 envs on GPU, (b) KL-regularized/residual finetuning from BC with an annealed anchor, or (c) something else? If (b), give the concrete trust-region/annealing schedule you would use.
4. **Anchor design.** If we keep a BC anchor, should it be a fixed coefficient, a KL constraint against the BC mean, a Lagrangian penalty, or an explicit residual policy `π = π_BC + Δ`? What coefficient/schedule avoids both collapse and a frozen front? Is anchoring even statistically defensible in a paper, or will reviewers call the front "just BC with noise"?
5. **Budget.** How many env steps per vertex and how many seeds would you consider the minimum for a defensible 3-objective front at this state/action size? Is 38k samples per vertex obviously insufficient, and roughly what order of magnitude should we plan for on GPU?
6. **Evaluation/hypervolume.** We plan to use BC as the success ideal (not a random policy), with nadir from `{zero, random, hold-home}` per axis and a fixed reference point `(-0.1,-0.1,-0.1)` in normalized space. Any problems with this, given that BC is also the initialization and the anchor target? How would you avoid the front being trivially dominated by BC?
7. **Paper framing.** If the anchored CPU results stay degenerate, is there an honest paper contribution in "BC initialization + anchor + fixed-λ sweep" for a manipulation MORL paper, or is the result only useful as an engineering appendix? What would you cut/reframe to keep the RA-L timeline?

Please structure the answer as: (1) diagnosis with the single most likely cause, (2) concrete experiment list in priority order with hyperparameters and expected outcomes, (3) what to change in the objective/algorithm, and (4) paper-framing advice. Be specific enough that I can implement the first experiment today on CPU or a rented GPU.
