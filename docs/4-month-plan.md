# 4-Month Fast-Track Plan (Detailed, Paper-Validated)

**Title:** Vision-Guided Multi-Objective RL (MORL) for UR5 Manipulation in Dynamic Environments
**Target Venue:** IEEE RA-L (rolling monthly, 3-4 month decisions) + arXiv preprint first
**Method:** DP3 point-cloud encoder → multi-head MO critic (GCR-PPO-style asymmetric PCGrad) → preference-conditioned diffusion policy → UR5, safety as CMDP constraint.
**Strategy:** Keep the **parallel sim + real** tracks, compressed by reusing existing code, cutting ablations to 2, cutting baselines to 3, and writing continuously.

**Companion site:** <https://rahat728.github.io/morl-ur5e-manipulation/> (source `site/`, built and deployed by CI from source, generator `site/scripts/build_data.py`). It shows the timeline, the four falsifications, rollouts and every evidence table with intervals; the numbers are generated from the evaluation JSONs, not typed into prose.

## Status snapshot (2026-12-05)

The pre-MORL success gate is tightened and the action-rate limiter is implemented before GPU training, so every later Pareto point is measured on the same feasible dynamics.

- **Success:** `success_mode="final"` is the default (`position_error < 0.05 m` at the terminal step before timeout). `ever` keeps the old sticky metric for comparison; `dwell` requires 20 consecutive in-goal steps (0.4 s). A fly-through no longer counts as success.
- **Action limit:** `--action-rate-limit RAD_S` clamps the applied joint-target delta at `v_max * step_dt` while leaving the raw action in the observation. Default is `None` for old checkpoints.
- **Selected cap:** `0.6 rad/s`. On the original BC checkpoint it keeps final and dwell-20 success at `1.00`, lowers EE p95 speed from `1.03` to `0.41 m/s` (under the `0.43 m/s` rig bound), and reaches the first goal at `3.04 s` of the 6 s episode. `0.5 rad/s` is the conservative alternative (`0.35 m/s` p95, `3.61 s`).
- **Regenerated baseline:** 57,600 full-episode IK samples and a 40-epoch BC checkpoint under the cap. Five-seed, 16-env gate: final error `0.0186 m`, final/dwell-20 success `0.9625`, EE p95 `0.39 m/s`, zero collisions. The 3/80 misses are far targets that time out under the cap; report this honestly instead of claiming 100%.
- **Objective correlation:** on the limited BC rollout, energy vs smooth is `+0.879` (redundant), while energy vs `|Δaction|` is `+0.005`. Keep `success/energy/smooth` for the first fixed-λ vertices and log action-change/jerk as diagnostics; only replace smooth if the vertex front shows a genuinely independent axis.
- **Fixed-λ vertices (CPU, preliminary):** no CUDA device is available here, so the 2048-env GPU run is deferred. Four 24-D vertices were finetuned on CPU from the limited BC actor with `--preference-mode none`, 8 envs × 24 steps, 200 iterations. Default PPO (`lr=3e-5`) erases BC success within 50 updates; a frozen-BC action-mean anchor (`--bc-anchor-coef 1000`, `lr=1e-5`) keeps every vertex collision-free, but the strong anchor leaves the front nearly degenerate (energy vertex `R_energy=-174.5` vs BC `-156.6`). A weaker anchor (`100`) improves energy to `-148.4` (~5%) but drops success to `0.31`. Record this as a stability result, not a Pareto front.
- **Decision before hypervolume:** either (a) train multi-head PPO from scratch at GPU scale (1024–2048 envs, multiple seeds) instead of finetuning the narrow BC basin, (b) use a KL trust region or BC residual policy with an annealed anchor, or (c) revise the target distribution/length so the slow energy policy is feasible. Do not derive ideal/nadir or hypervolume from the anchored CPU front.
- **External review (2026-12-03, prompt in `docs/llm-review-prompt-2026-12-03.md`):** adaptive KL was the main collapse cause; fixed lr `1e-5` keeps 1.000 success at iteration 150 (0.9375 at 199) without an anchor. BC speed sweep over caps 0.2–0.6 at 6 s/10 s is a real baseline but only a speed knob: success is 0.969 for caps ≥0.4 and energy/smooth worsen monotonically with speed (old cross-policy ρ=+0.999). Use ≥128 paired episodes with bootstrap CIs.
- **Objective validity correction (E2, 2026-12-05):** the E1 action-rate smooth term was invalid. On the cap-0.3/10 s oracle BC, step 0 accounted for `99.8%` of `R_smooth` because `prev_action` resets to zero, so the term measured posture offset, not smoothness. E2 now uses measured joint acceleration for smoothness (weight `1/100`), per-actuator-normalized force-squared energy `Σ(F_j/F_max,j)²` with limits `(150,150,150,28,28,28)` (weight `1/0.05`), and keeps masked action-rate only as a diagnostic. E1 §27.14 cross-policy conclusions are superseded; E2 BC/oracle baselines are rerunning in `/home/rahat/log/rsl_rl/ur5e_eval/2026-12-04/`.
- **E2 oracle baseline (2026-12-05):** the cap-0.3 IK-oracle BC is `success=1.000` on 128 paired episodes at cap 0.3/10 s, with `R_energy=-270.74`, `R_smooth=-228.31`. Per-step contributions `+0.575/-0.543/-0.458` confirm the scales `{1,0.05,100}` are balanced. Cap-0.45/6 s oracle is also `1.000`.
- **E2 speed sweep (2026-12-05):** all 10 cells × 128 paired episodes. Energy is not a speed alias: cap `0.20→0.60` changes `R_energy` by only `−6.3` (6 s) / `−7.5` (10 s) while success rises `0.000→0.977` / `0.812→0.977`. Smoothness is a physical speed axis (`−274` / `−250`) and is horizon-invariant (6 s vs 10 s per-row difference ≤`0.001`) because acceleration cost sits in the reach transient, not the settled hold. The E1 oracle-smoothness claim does not survive E2: at cap 0.3/10 s the oracle's paired smooth delta is `+0.91 [−1.14,+2.94]` (n.s.) and it spends `−10.91` more energy; its only robust gain is `+0.023` success (3/128). Treat the oracle as the success reference, not an energy baseline. Cross-policy energy–smooth coupling is positive (`+0.58` at 10 s, `+0.94` at 6 s), so λ comparisons must stay at a fixed cap; pooling caps would just re-plot the speed limit.
- **Interior-λ is not yet a Pareto point (2026-12-05):** re-evaluating E1 checkpoints on 64 validation episodes shows the `λ=(0.6,0.25,0.15)` result is a checkpoint-selection artifact, not a stable gain. Success at iters 50/100/150/199: anchor-100 seed42 `0.578/0.578/0.609/0.000`; anchor-1000 seed42 `0.641/1.000/0.891/0.438`; anchor-1000 seed43 `1.000/0.469/0.844/0.875`. The earlier `+12` came from selecting iter 100 on validation success. Do not report it as a front.
- **Stability controls (2026-12-05):** added `--residual-max-delta RAD` (bounded residual `π=π_BC+Δ`, base frozen, starts exactly at BC) and `--critic-warmup-iterations N` (critic-only warmup), both tested. Pre-registered rule: evaluate every 50 iters on seeds 42–45, take the first checkpoint with success `≥0.90`, stop at the first later drop `<0.90`; final claims on held-out seeds 50–57 with the training seed as the unit of analysis.
- **First stabilized interior-λ run (2026-12-05):** seed 42, `λ=(0.6,0.25,0.15)`, residual `RAD=0.5`, 20 critic-warmup iters, fixed lr `1e-5`, frozen std. Checkpoint success at 50/100/150/199 is `1.000/0.297/0.812/0.109`; the rule selects iteration 50. Paired vs the oracle on the same 64 episodes: success `+0.000`, `R_energy +17.39 [+15.53,+19.36]`, `R_smooth −10.14 [−11.54,−8.64]` — a λ-direction trade-off on one seed, but the source trajectory collapses after 30 actor updates. Not a front.
- **Interior-λ replication (2026-12-05):** seeds 43 and 44 repeat the recipe; the rule selects iteration 50 in all three seeds, and every trajectory collapses between iters 50 and 100 (`1.000→0.297`, `0.922→0.891`, `0.953→0.125`). Held-out 128-episode paired deltas vs the oracle: energy `+17.7/+39.0/−5.9`, smooth `−9.8/−26.0/+10.8`, success `−0.023/−0.062/−0.008`. The energy and smooth signs flip on seed 44, so the λ effect is not separated from training-seed variance (`n=3`); no Pareto/hypervolume.
- **λ=(1,0,0) control + saturation bug (2026-12-05, sign corrected 2026-12-07):** success-only finetuning selects iter 199 on seed 42 (`0.992` holdout) with `R_energy=-303.31`. Returns are negative costs, so this is *worse* than the oracle (`-267.23`) and worse than interior seed 42 (`-249.58`); on the matched seed-44 pair at iteration 50, interior is `5.7` better on effort and `7.8` worse on smoothness, i.e. the direction λ should push. Seed 44 selects 50 (`0.992`), seed 43 has no eligible checkpoint. So λ is **not established** as ordering the axes at `n=3` — not shown to fail. The residual bound `RAD=0.5` is 83× the `0.3 rad/s × 0.02 s = 0.006 rad` per-step cap, but the learned shift is already ≈one cap step (`RMS 0.0049→0.0057` at iters 50→100) and success collapses while the shift barely grows, so the bound is a latent risk rather than the collapse cause; critic `explained_variance_success ≈ −0.015` and the soft 5 cm gate fit better. v2 pre-registered as a falsification test: change only `--residual-max-delta 0.006`, same rule/seeds/lambdas, pilot seed 42. Details in `README.md` §27.18.
- **Noise-matched control (2026-12-05):** the oracle BC with iid action noise at the residual's RMS (`0.004886 rad`) gives success `0.977`, energy `−0.74`, and smooth `−13.12` vs the oracle on the same 128 held-out episodes. A perturbation the size of the learned residual already costs ~13 smoothness units, comparable to the interior points' smooth changes, so the objective pair is highly perturbation-sensitive and the λ response cannot be read as preference optimization. Details in `README.md` §27.19.
- **IK-oracle BCs (2026-12-03, E1 numbers):** cap `0.45`/6 s and cap `0.3`/10 s IK demos were cloned by BC and evaluated on 128 paired episodes (8 seeds × 16 envs); both are `1.000` success. The E1 speed-sweep claim that energy/smooth are no longer a speed alias is invalid: it used the step-0 action-rate artifact. Under E2 the cap-0.3 oracle moves energy only `6.3` from cap 0.3→0.6 while smooth moves `186` (line above); the E2 speed sweep reruns in `/home/rahat/log/rsl_rl/ur5e_eval/2026-12-04/`. Success advantage over the broad BC is `+0.023 [+0.000,+0.055]` (3/128 discordant; not significant), so the oracle BCs match the gate rather than dominating. Decision: use them as the success reference; no hypervolume yet. Next is interior-λ fixed-schedule training under E2 with residual + critic warmup. E1 details in `README.md` §27.14; E2 in §27.15.
- **Gate-aligned success term (pre-registered v3, 2026-12-07):** `r_success` can now charge `gate_penalty` per step outside `gate_threshold` over the last `gate_window_steps` steps (`--success-gate-penalty / --success-gate-threshold / --success-gate-window-steps`, defaults `0 / 0.05 / 0`, i.e. unchanged E2). Rationale: the evaluated 5 cm gate and the trained kernel disagree, the soft kernel still pays `0.88/step` at 5 cm, and `ev_success≈-0.015` makes the success advantage near-noise. Pilot (written before running): seed 42, `P=0.5`, window `100` of 500 steps, `RAD=0.5`, λ `(0.6,0.25,0.15)` and `(1,0,0)`, the same checkpoint rule and 128-episode holdout. D1: success `≥0.90` at all four checkpoints **and** `ev_success > 0.3` at iter 199, else the weak-success-signal explanation is rejected and CPU residual finetuning stops. D2: `|Δsmooth|>13` or `|Δenergy|>1` vs oracle with success within `0.02`, else the follow-up is `RAD=0.012` **with** the gate (one run), not a λ grid. No hypervolume either way. Details in `README.md` §27.21.
- **Gate pilot result (2026-12-07):** the gate is wired correctly (oracle `R_success` `283.95→283.17` on 128 episodes, out-of-gate policy loses `48.8` of the max `50`), but both pre-registered tests fail. **D1:** interior `(0.6,0.25,0.15)` still collapses `1.000→0.219` at iter 100 and `ev_success` ends at `−0.281` (vs `−0.284` ungated), so the soft-kernel explanation is rejected. **D2:** held-out paired deltas are interior `−0.023` success / `+14.9` energy / `−7.1` smooth and control `(1,0,0)` `−0.031` / `+15.5` / `−18.7`; success misses the `0.02` tolerance in both, and the control is indistinguishable from interior on energy (`+0.55 [−0.08,+1.22]`) while worse on smooth (`−11.6`), so λ does not order either axis. Per the pre-registered rule, **CPU residual finetuning is closed**; no hypervolume. Falsified at this scale so far: E1→E2 objectives, residual magnitude, success gate, λ. Remaining CPU-viable option is a staged curriculum (success head, then unfreeze energy/smooth), not yet pre-registered; primary route is GPU-scale from scratch. Details in `README.md` §27.22.
- **Validation:** `45 passed`; before/after table is in `README.md` §27.7, vertex table in §27.12, review/objective results in §27.13, IK-oracle baseline in §27.14, E2 correction and stability controls in §27.15, and the gate criteria in §6.

---

## Part A — Paper-to-Plan Validation

The compressed plan keeps only decisions with a paper-grounded basis (see `12-month-plan.md` Part A for the full 17-row table). The rows that matter for this compressed version:

| Design decision | Source paper | Evidence used |
|-----------------|--------------|---------------|
| DP3 point-cloud encoder + FPS to 512 pts, **10-20 demos** budget | Ze et al., RSS 2024 | 72 sim tasks w/ 10 demos; 85% real success w/ 40; safety rarely violated |
| Multi-head critic + component-wise GAE + ratio-preserving advantage normalization + asymmetric PCGrad (task > regulariser) | Munn et al., GCR-PPO, 2025 | IsaacLab/RSL-RL; `--use_critic_multi --use_pcgrad`; ~4.55% avg gain (to 9.5% custom) |
| Preference conditioning: power-transform interpolator `I(λ)=λ^p` + angle loss + HER over preferences | de Heuvel et al., IROS 2025 | PD-MORL core; dynamic preference adaptation without retraining; sim-to-real on 2 robots |
| CMDP safety: nonlinear constraints; **hypervolume + entropy** metrics | He et al., PRC-CMORL, Neurocomputing 2023 | CMOMDP; single model over full preference space; the metric set for Pareto evaluation |
| Diffusion policy action generator; receding horizon | Chi et al., RSS 2023 / IJRR 2024 | T_o=2, T_p=16, T_a=8; CNN first, time-series transformer for fast-changing actions; UR5 EE-space @125 Hz, <0.43 m/s, ≥1 cm above table |
| Safety threshold values (collision `d≥D_safe`, velocity/workspace) | Chi et al. (App. D) + Pushp et al., 2025 | Concrete numeric CMDP bounds for the UR5 |
| Baselines: PGMORL + Envelope (never reimplement) | Xu et al. ICML 2020; Yang et al. NeurIPS 2019; MORL-Baselines | Both available in MORL-Baselines v1.1.0; single-objective DP3 as the vision baseline |
| Benchmark API: vector-reward numpy | Felten et al., NeurIPS 2023 | `env.step()` returns vector reward; `LinearReward` wrapper |
| Auto-generated demos fallback | Duan et al. (Manipulate-Anything); Bahl et al. (VRB) | Zero-shot VLM data generation; affordance action parameterization for RL |
| Novelty gap | All papers (see 12-month-plan Part A) | No paper combines vision + preference-conditioned MORL + manipulation + CMDP safety + dynamic envs |

### Validation of the compressed scope

- **Cut ablations 4 → 2** (preference-conditioned vs fixed λ; CMDP vs collision-as-objective): these are the only two that directly test the thesis novelty claims (RQ3/RQ4). The vision ablation (DP3 vs RGB) is deferred to future work because DP3's superiority over RGB is already established in 04 (24.2% relative gain, safety).
- **Cut baselines 7 → 3** (PGMORL, Envelope, single-objective DP3; plus scalarized-PPO internal): PGMORL + Envelope are the two canonical multi-policy MORL algorithms and are one-command runs via MORL-Baselines (12). DP3 is the natural single-objective vision baseline (same encoder, so differences isolate the MORL contribution). MO-MPO, GCR-PPO, demo-enhanced MORL nav are moved to Related Work / discussion citations rather than reproduced baselines — justifiable because they are proprioceptive/lidar and not directly comparable on a vision-manipulation benchmark.
- **Cut benchmark 2-3 tasks**: reaching with static + dynamic variants (moving obstacle, moving target) is sufficient to demonstrate the five claimed capabilities; PGMORL's own benchmark is 7 locomotion envs and DP3's are 4 tasks — task count is not the contribution.
---

## Part B — Execution Phases

## Month 1 — Foundation + First Sim-to-Real Baseline

| Week | Simulation track | Real track | Deliverable / validation |
|------|------------------|-----------|--------------------------|
| 1 | Clone GCR-PPO/IsaacLab fork (08); load UR5 URDF + RGB-D camera; verify joint control + rendering. | Bring up real UR5 + RGB-D; verify joint control, E-stop. | Sim + real running. **Check:** same control convention both sides |
| 2 | Camera-to-robot calibration (extrinsics) + coordinate transforms. | Hand-eye calibration on the real rig. | Calibration scripts (sim + real). **Check:** a point projected in sim lands at the same real-world pose |
| 3 | Depth → point cloud + FPS to 512 pts; DP3 encoder forward pass (04). | Validate real point clouds match sim format. | Point-cloud pipeline (sim + real). **Check:** identical tensor shape + frame convention |
| 4 | Train single-objective visual PPO (DP3 + MLP) on static reaching; >90% success. | **Deploy sim policy on real UR5** (static reaching, first sim-to-real test). | **M1: baseline visual PPO in sim AND first real deployment.** **Check:** real success >0% (any functioning closed loop) + record gap causes |

## Month 2 — MO Benchmark + MO Critic

| Week | Simulation track | Real track | Deliverable / validation |
|------|------------------|-----------|--------------------------|
| 1 | Define MOMDP: 3-4 objectives (success, energy, smoothness/jerk), vector rewards (01), preference space Ω, CMDP safety constraints with paper values (`d≥D_safe` 14; <0.43 m/s, workspace 07). Use the terminal-frame success gate and the `0.6 rad/s` joint-target cap from the pre-MORL status snapshot. | Mirror task spec + safety limits on real rig. | MOMDP formulation. **Check:** objective definitions match how each paper computes its metric |
| 2 | Implement reward functions; validate each learnable by single-objective PPO; add dynamic variants (moving obstacle, moving target). Recompute objective correlations under the limiter before fixing the objective vector. | Record real trajectories for the same tasks. | Verified rewards + dynamic benchmark tasks |
| 3 | Multi-head critic (per-objective value heads) + component-wise GAE + ratio-preserving advantage normalization (08). | Weekly regression: run latest sim policy on real static scenes. | Multi-head critic script; real eval loop. **Check:** multi-head critic loss converges per objective |
| 4 | Asymmetric PCGrad (task > regulariser priority, 08); compare vs scalarized-PPO on static benchmark. | Real metric dashboard (drift detection). | **M2: MO benchmark ready + MO critic integrated.** **Check:** MO-critic ≥ scalarized PPO on hypervolume (target ~4.55% class gain, 08) |

## Month 3 — Preference-Conditioned Diffusion Policy + CMDP + Full Pipeline

| Week | Simulation track | Real track | Deliverable / validation |
|------|------------------|-----------|--------------------------|
| 1 | Preference conditioning: continuous λ input + power-transform interpolator `I(λ)=λ^p` + angle loss `g(λ_p,Q)` (11). | Test 2-3 λ settings on real static scenes. | Preference-conditioned policy; real λ sanity check. **Check:** different λ produce measurably different behavior |
| 2 | Replace MLP actor with preference-conditioned diffusion policy (07: CNN first; keep DP3 encoder; receding horizon T_o=2/T_p=16/T_a=8). | Measure real-time inference latency on the control loop. | Diffusion backbone; latency measured. **Check:** inference fits the control budget or plan to 10 Hz + interpolation (07) |
| 3 | CMDP safety layer: Lagrangian / constrained optimization (10) on collision/velocity/workspace (values from 14 + 07). | Validate workspace + velocity safety bounds on real UR5. | CMDP safety layer; real safety validation. **Check:** zero constraint violations on the validation set |
| 4 | Integrate full pipeline: DP3 → multi-head critic → conditioned diffusion → CMDP → UR5. | **Deploy full pipeline on real UR5 (static); verify λ slider changes behavior.** | **M3: full MORL algorithm integrated AND deployed on real (static)** |

## Month 4 — Experiments, 2 Ablations, Sim-to-Real, Write, Submit

| Week | Tasks | Deliverable / validation |
|------|-------|--------------------------|
| 1 | Train across preference space → Pareto front (hypervolume, coverage, sparsity, entropy — 10); evaluate dynamic benchmarks; baselines: PGMORL + Envelope (MORL-Baselines 12), single-objective DP3 (04). | Main results tables (sim). **Check:** our front dominates or matches PGMORL/Envelope on hypervolume; beats DP3 on multi-objective metrics |
| 2 | Two ablations: (1) preference-conditioned vs fixed λ (11); (2) CMDP constraint vs collision-as-objective (10 vs 11). Real λ-sweep (3-5 settings × static tasks). | Ablation results + real front sanity check. **Check:** conditioned λ ↑ hypervolume; CMDP ↓ violation rate without killing success |
| 3 | Real dynamic trials; matched sim-to-real gap tables (success drop, violation-rate delta). Draft the full paper in parallel (Intro/Related Work/Method/Experiments). | Sim-to-real gap tables + full draft |
| 4 | Figures, supplementary video (preference comparison on real UR5), internal review, formatting, post **arXiv**, submit **IEEE RA-L**. | **M4: paper submitted** |

---

## Summary Milestones

| Month | Milestone |
|-------|-----------|
| 1 | Baseline visual PPO working in sim AND first real-robot deployment |
| 2 | Vision-based MO benchmark (dynamic) + multi-head MO critic integrated |
| 3 | Full preference-conditioned MORL + CMDP deployed on real UR5 (static) |
| 4 | Experiments + 2 ablations + sim-to-real analysis + paper submitted (RA-L / arXiv) |

## Risk Guardrails

- **Hardware stalls >2 weeks:** fall back to sim-only for the paper; real UR5 becomes a supplementary demo. Do not block submission.
- **Diffusion integration slips:** ship the MLP actor first (Month 2 critic already works with it), then swap in diffusion as a variant. MLP version can be the main result.
- **Demo/teleop bottleneck:** use scripted / auto-generated trajectories (Manipulate-Anything 21 / VRB 23 style). Do not build a teleop rig.
- **Never reimplement baselines:** PGMORL + Envelope run via MORL-Baselines (12) with default configs; tune only if numbers look broken.
- **Metric priority:** hypervolume (10) is the primary metric; if GPU time is short, drop sparsity/entropy and keep hypervolume + safety-violation rate.
## Venue Deadline

| Venue | Typical Deadline | Decision | Notes |
|-------|------------------|----------|-------|
| **arXiv** | Anytime | — | Post first; establishes priority |
| **IEEE RA-L** | Rolling (monthly) | 3-4 months | Primary fast-track target |
