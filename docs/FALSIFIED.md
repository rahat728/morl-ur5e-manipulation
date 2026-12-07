# Falsified

Claims that were tested and failed, and things that must not be retried at the scale already tried.
This register exists so that a negative result costs one run, not one run per session.

**Rule for adding an entry:** write the claim and the pass criterion *before* running, then the
result and the consequence. An entry without a pre-registered criterion is an anecdote, not a
falsification — label it as such.

Full detail for every row is in `RECORD.md` §27.12–§27.22 (L1387–L1802).

**Sign convention.** All three objectives are returns of *negative costs*: higher (less negative)
is better. `R_energy` is the per-actuator force-squared effort proxy `-Σ (F_j/F_max,j)²`, not
mechanical work; the absolute-power term `r_energy` is a logged diagnostic only.

**Seed labels.** `T42–T44` are training seeds, `V42–V45` are validation seeds used for checkpoint
selection, `H50–H57` are held-out evaluation seeds (16 envs each). The integers collide across
roles — always carry the letter.

## Register

| # | Claim tested | Result | Consequence |
| --- | --- | --- | --- |
| F1 | E1's action-rate `smooth` term measures smoothness | **Failed.** At step 0 it was `99.8%` of `R_smooth` because `prev_action` resets to zero, so it measured posture offset. | Replaced by measured joint acceleration (`w=1/100`); action-rate is a diagnostic only. All E1 cross-policy conclusions superseded by E2 (§27.13, §27.15). |
| F2 | Energy and smooth are not a speed alias | **Failed under E1; re-tested and refined under E2.** Energy barely moves with the cap (`−6.3` for cap 0.20→0.60); smoothness is a genuine physical speed axis (`−274`/`−250`) and horizon-invariant. | λ comparisons must stay at a fixed cap. Pooling caps just re-plots the speed limit (§27.15). |
| F3 | The `RAD=0.5` residual bound (83× the per-step cap) causes the post-30-update collapse | **Failed.** The learned shift was already ≈one cap step at collapse (`RMS 0.0049→0.0057`), and success collapsed while the shift barely grew. | Bound is a latent risk, not the cause. Tested `RAD=0.006` instead (F4); still no collapse fix at CPU scale (§27.18, §27.20). |
| F4 | A gate-aligned success penalty makes the policy's success signal learnable | **Failed — both pre-registered tests.** D1: interior λ still collapsed `1.000→0.219` at iter 100, `ev_success` ended `−0.281` (vs `−0.284` ungated). D2: both arms missed the `0.02` success tolerance; control `(1,0,0)` was indistinguishable on effort (`+0.55 [−0.10,+1.22]`) and worse on smoothness (`−11.6`). Both λ-specific increments sit inside the pre-registered noise bands (`0.74` effort, `13.12` smooth). | **CPU residual finetuning closed.** The soft-kernel explanation is rejected. No hypervolume from any run (§27.21, §27.22). |
| F5 | Interior λ is a Pareto point / checkpoint selection was honest | **Failed.** The earlier `+12` gain came from selecting iter 100 on *validation* success. Under the fixed rule (first checkpoint with success `≥0.90`, stop at first later drop) all three seeds select iter 50 and every trajectory collapses between 50 and 100. | Not a front. Selection is on validation only; final claims go to held-out seeds 50–57 (§27.15, §27.16, §27.17). |
| F6 | λ orders the effort and smoothness axes | **Not established (n=3; underpowered).** v1: the one matched-iteration pair (T44 @50) moves in the λ direction — interior uses `5.7` less effort and is `7.8` less smooth — but the T42 comparison mixes checkpoint ages (control @199 vs interior @50). v3 gate pilot (matched arms, one training seed): the λ-specific increment is `+0.55` effort against a `0.74` band and `−11.6` smoothness against a `13.12` band, so neither clears. | No λ→objective curve at this scale, and no claim that preference conditioning is impossible. Per-seed means span `−303…−228` because the selected checkpoints differ in age, not because λ orders them (§27.18, §27.21). |
| F7 | The λ effect is preference optimization rather than perturbation noise | **Failed (control).** iid action noise at the residual's RMS (`0.004886 rad`) gave success `0.977`, `R_energy −0.74`, `R_smooth −13.12` vs the oracle. | A perturbation that small already costs ~13 smooth units — comparable to the interior points' smooth changes. The response is not readable as preference optimization (§27.19). |
| F8 | PPO finetuning on top of a working BC policy improves the success gate | **Failed.** Error regressed `0.0135 → 0.0969 m` (300 iters) and `0.0135 → 0.0423 m` (conservative settings). | Record BC `model_0.pt` as the success baseline; do not finetune for the gate (§13). |
| F9 | Adaptive KL is safe for this setup | **Failed.** Adaptive KL was the main collapse cause; fixed `lr=1e-5` holds `1.000` success at iter 150 without an anchor. | Fixed schedule, not adaptive KL (§26, §27.13). |

## Not established — not the same as failed

F6 is recorded as **not established**, not falsified. The v3 contrast tested one training seed at one
scale; a λ-specific increment below the perturbation noise band is evidence that this experiment
cannot detect the effect, not evidence that the method cannot produce it. The corrected direction
(the λ arms do move effort and smoothness the expected way when paired at the same iteration) is
consistent with a real but underpowered effect. Do not relabel this row "works" without more
training seeds.

## Not falsified — do not "fix" these

| Behavior | Why it is expected |
| --- | --- |
| Energy-only policy nearly stops moving, success `0` | Energy minimisation alone has a trivial zero-motion optimum. Energy must be combined with success in MORL. |
| Smooth-only / energy-only policies ignore the target | Their single-objective rewards contain no success term. These are learnability gates, not task policies. |
| Success is `0.9625`, not `1.000` | The 3/80 misses are far targets that time out under the `0.6 rad/s` cap. Report honestly. |

## Ground rules learned

1. **Pre-register the criterion before running.** The v3 pilot is the model: condition, arm, pass
   threshold, and what happens on failure were all written down first (RECORD §27.21).
2. **Validation selection, held-out claims.** Selecting a checkpoint on the same episodes that
   produce the claim manufactured F5.
3. **One seed is not evidence.** Signs flipped at `n=3`; every λ claim needs the training seed as
   the unit of analysis.
4. **Controls before mechanisms.** F7 (noise-matched) did more to kill the preference story than
   any amount of extra training.
5. **Falsifying is cheaper than shipping.** Four negative results are the strongest part of this
   record; they are why the paper can claim what it claims.
