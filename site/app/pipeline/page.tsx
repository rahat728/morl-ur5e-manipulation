import Link from "next/link";

import { Callout, Figure, PageHead, Pill, Section } from "../../components/ui";
import { curveSuccess, findSet, minus, signed, site } from "../../lib/data";
import type { Metadata } from "next";

const TRAIN_CMD = `PYTHONPATH=. uv run --with mjlab python train_morl.py \\
  --fixed-lambda 0.6 0.25 0.15 \\
  --bc-checkpoint ~/log/rsl_rl/ur5e_bc/random_target_lr03/model_0.pt \\
  --residual-max-delta 0.5 --critic-warmup-iterations 20 \\
  --schedule fixed --learning-rate 1e-5 --freeze-log-std \\
  --success-gate-penalty 0.5 --success-gate-window-steps 100 \\
  --num-envs 8 --steps-per-env 24 --iterations 199 --seed 42`;

const EVAL_CMD = `PYTHONPATH=. uv run --with mjlab python evaluate_bc_sweep.py \\
  --checkpoint RUN/model_50.pt --residual-max-delta 0.5 \\
  --caps 0.3 --episode-lengths 10 --num-envs 16 \\
  --seeds 50 51 52 53 54 55 56 57 \\
  --success-gate-penalty 0.5 --success-gate-window-steps 100 \\
  --json-out results/holdout128.json`;

export const metadata: Metadata = {
  title: "How it works",
  description:
    "From scripted IK demonstrations to behaviour cloning, a bounded residual actor, three-head PPO and a pre-registered checkpoint rule.",
};

export default function PipelinePage() {
  const dRad = site.deltas.find((d) => d.label.includes("RAD 0.006"));
  if (!dRad) throw new Error("missing RAD 0.006 delta");
  const collapse = (iteration: number) => curveSuccess("v3-interior-s42", iteration).toFixed(3);
  const ev = site.diagnostics.ev_success;

  return (
    <>
      <PageHead
        kicker="02 · How it works"
        title="Scripted demonstrations, a bounded residual, three critics and a rule fixed in advance."
        lead={
          <>
            The learned policy never starts from scratch. A scripted IK controller
            demonstrates the task, behaviour cloning copies it, and a small residual
            correction is trained on top with a hard bound. Evaluation is separated
            from training and decided by a rule written before the run.
          </>
        }
      />

      <Section
        title="The pipeline"
        intro="Seven stages, each with one job. The whole chain ran on CPU at 8 environments × 24 steps per update; that budget is the central limitation."
      >
        <div className="flow">
          <div className="flow-step">
            <h3>Scripted IK oracle</h3>
            <p>Solves the geometry directly, under the same joint-rate limit as the learner.</p>
            <span className="io">controller → trajectories</span>
          </div>
          <div className="flow-step">
            <h3>Demonstrations</h3>
            <p>24 episodes × 300 steps × 8 envs = 57,600 transitions, 0 collision steps skipped.</p>
            <span className="io">57,600 × (obs, action)</span>
          </div>
          <div className="flow-step">
            <h3>Behaviour cloning</h3>
            <p>Supervised MLP copies the oracle. This is the reachable baseline.</p>
            <span className="io">π<sub>BC</sub> (frozen later)</span>
          </div>
          <div className="flow-step">
            <h3>Bounded residual</h3>
            <p>Policy = BC + RAD·tanh(Δ). The correction cannot exceed RAD radians.</p>
            <span className="io">π = π<sub>BC</sub> + Δ</span>
          </div>
          <div className="flow-step">
            <h3>PPO, three critics</h3>
            <p>One critic head per objective; advantages weighted by λ; fixed schedule.</p>
            <span className="io">λ ⊙ A → update</span>
          </div>
          <div className="flow-step">
            <h3>Pre-registered evaluation</h3>
            <p>Every 50 iters on seeds 42–45; selection rule applied mechanically.</p>
            <span className="io">64 → 128 episodes</span>
          </div>
          <div className="flow-step">
            <h3>Verdict</h3>
            <p>The acceptance rule is written first; the measured number decides pass or fail.</p>
            <span className="io">accept / reject</span>
          </div>
        </div>
        <p className="table-note" style={{ marginTop: 16 }}>
          The diagram is a summary; the exact commands are in the cards below and in
          the <Link href="/glossary#reproduce">reproduce section</Link>.
        </p>
      </Section>

      <Section title="Stage by stage">
        <div className="grid two">
          <div className="card">
            <h3>1 · IK oracle and demonstrations</h3>
            <p>
              The oracle is a damped-least-squares IK loop with a posture term. It is
              not a learned policy and it is not an energy baseline: it is a success
              reference, generated under the same 0.3 rad/s joint-target limit as the
              learner so the comparison is fair on actuation.
            </p>
            <pre>
              <code>{`PYTHONPATH=. uv run --with mjlab python generate_ik_demos.py \\
  --episodes 24 --steps-per-episode 300 --num-envs 8 \\
  --action-rate-limit 0.6 --success-mode final \\
  --output ~/log/rsl_rl/ur5e_demos/random_target_large_lr06.pt`}</code>
            </pre>
            <p className="small">
              The 0.3 rad/s oracle used for the E2 comparisons is the same generator
              with <code>--action-rate-limit 0.3 --steps-per-episode 500</code>, kept
              at 10 s episodes.
            </p>
          </div>

          <div className="card">
            <h3>2 · Behaviour cloning</h3>
            <p>
              A supervised MLP (3 × 256) regresses the demonstrated action from the
              observation. No reward, no critic. This is what makes the task reachable
              at CPU scale: the learned policy starts as a competent controller.
            </p>
            <pre>
              <code>{`PYTHONPATH=. uv run --with mjlab python behavior_clone.py \\
  --demos ~/log/rsl_rl/ur5e_demos/random_target_lr03.pt \\
  --epochs 40 --batch-size 256 --lr 1e-3`}</code>
            </pre>
            <p className="small">
              Measured at 0.6 rad/s: 96.25% success, 1.9 cm mean error. At 0.3 rad/s on
              held-out seeds: <b>{site.sets[0].success * 100}%</b>,{" "}
              <b>{(site.sets[0].final_error_mean * 100).toFixed(1)} cm</b>.
            </p>
          </div>

          <div className="card">
            <h3>3 · Bounded residual actor</h3>
            <p>
              Fine-tuning the BC actor directly destroyed the reach. The fix is a hard
              trust region: keep BC frozen and learn only a correction,
              <code>π = π_BC + RAD·tanh(Δ)</code>. At initialisation the policy is
              exactly BC.
            </p>
            <pre>
              <code>{`--residual-max-delta 0.5 \\
--critic-warmup-iterations 20`}</code>
            </pre>
            <p className="small">
              The warm-up lets the three critic heads fit the reward scale on BC
              rollouts before the actor moves.
            </p>
          </div>

          <div className="card">
            <h3>4 · Three-head PPO</h3>
            <p>
              Each objective has its own value head. Advantages are normalised per
              head and combined with the preference vector, so λ changes the update
              direction, not the reward definition. PCGrad was built but kept off the
              main path.
            </p>
            <pre>
              <code>{TRAIN_CMD}</code>
            </pre>
          </div>

          <div className="card">
            <h3>5 · Pre-registered evaluation</h3>
            <p>
              Validation uses seeds 42–45 (64 episodes). The final claim uses seeds
              50–57 (128 episodes) that are never used for selection. Every policy in
              a comparison is rolled on the same (seed, environment) cells.
            </p>
            <pre>
              <code>{EVAL_CMD}</code>
            </pre>
          </div>

          <div className="card">
            <h3>6 · Checkpoint rule and analysis</h3>
            <p>
              The rule is mechanical: first checkpoint at ≥ 90% validation success,
              stop at the first later drop below 90%. Analysis reports paired
              percentile-bootstrap intervals and the training seed as the unit.
            </p>
            <pre>
              <code>{`python select_checkpoint.py results/m50_64.json results/m100_64.json ...
python analyze_bc_baselines.py --set A=... --set B=... --pair A:B`}</code>
            </pre>
          </div>
        </div>
      </Section>

      <Section
        title="Why the correction is bounded"
        intro="The residual bound was the second hypothesis for the collapse. Measuring it changed the diagnosis."
      >
        <div className="two-col">
          <Figure
            src="figures/residual_bound.png"
            alt="Log-scale number line comparing one rate-limited step (0.006 rad), measured residual drift (0.00489 rad), RAD 0.006 and RAD 0.5"
            caption={
              <>
                <b>Two very different bounds.</b> One legal step at 0.3 rad/s is 0.006
                rad. The measured drift of the learned correction between iterations
                50 and 100 was 0.00489 rad — about one step. RAD = 0.5 allows 83× that,
                so the bound was a latent risk, not the direct cause of the collapse.
              </>
            }
            source="measure_residual_shift.py; README §27.18–§27.20"
          />
          <div>
            <p>
              With RAD = 0.5 the policy could move its action mean far from BC in one
              step, and it did: success fell from {collapse(50)} to {collapse(100)}
              between iterations 50 and 100. Shrinking RAD to 0.006 removed the collapse
              entirely — and also removed the learning: the selected policy was
              numerically the oracle (Δsuccess {signed(dRad.success.mean, 3)}, Δenergy{" "}
              {signed(dRad.energy.mean, 2)}, Δsmooth {signed(dRad.smooth.mean, 2)}).
            </p>
            <p>
              That pair of results is what forced the next question. If neither “too
              large” nor “too small” works, the problem is probably not the size of
              the correction but the signal that drives it. The critic’s explained
              variance — {minus(ev.interior_gated.final)} for the success head — points
              the same way.
            </p>
            <Callout tone="blocked" label="Interpretation" title="Not a tuning failure">
              <p>
                These are pre-registered falsifications, not abandoned runs. Each one
                is kept in the record because the negative result is the evidence that
                the remaining explanation (critic learning at 192 transitions per
                update) is the binding one.
              </p>
            </Callout>
          </div>
        </div>
      </Section>

      <Section title="What the critic is asked to learn">
        <div className="grid three">
          <div className="card flat">
            <h4>Success head</h4>
            <p className="small">
              Predicts the discounted sum of the dense kernel. Explained variance at
              iteration 199 is {minus(ev.interior_gated.final)} for the interior point
              and {minus(ev.control_gated.final)} for the control: worse than predicting
              the mean in both.
            </p>
            <Pill tone="fail">binding constraint</Pill>
          </div>
          <div className="card flat">
            <h4>Energy head</h4>
            <p className="small">
              Per-joint normalised torque squared. Its scale is set by the fixed
              rescaling, not tuned per run.
            </p>
            <Pill tone="neutral">noisy but plotted</Pill>
          </div>
          <div className="card flat">
            <h4>Smooth head</h4>
            <p className="small">
              Measured joint acceleration squared. Differences below 13 points are
              inside the noise band measured with oracle jitter.
            </p>
            <Pill tone="blocked">below noise</Pill>
          </div>
        </div>
      </Section>
    </>
  );
}
