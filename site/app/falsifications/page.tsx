import Link from "next/link";

import { Callout, Figure, PageHead, Pill, Section } from "../../components/ui";
import { ciPct, curveSuccess, findSet, minus, pct, signed, site } from "../../lib/data";
import type { Metadata } from "next";

const README = "https://github.com/rahat728/morl-ur5e-manipulation/blob/main/README.md";

export const metadata: Metadata = {
  title: "Falsifications",
  description:
    "Four investigations from a register of nine rejected hypotheses, each with the acceptance rule and the measurement that rejected it.",
};

export default function FalsificationsPage() {
  const interior = findSet("interior50");
  const control = findSet("control150");
  const oracle = findSet("oracle");

  const dInterior = site.deltas.find((d) => d.label.startsWith("interior"));
  const dControl = site.deltas.find((d) => d.label.startsWith("control − oracle"));
  const dBetween = site.deltas.find((d) => d.label.startsWith("control − interior"));
  const dRad = site.deltas.find((d) => d.label.includes("RAD 0.006"));
  const dNoise = site.deltas.find((d) => d.label.startsWith("noise"));
  const gate = site.gate_check;
  const collapse = (iteration: number) => curveSuccess("v3-interior-s42", iteration).toFixed(3);

  if (!dInterior || !dControl || !dBetween || !dRad || !dNoise) {
    throw new Error("delta table incomplete");
  }

  return (
    <>
      <PageHead
        kicker="The rejected hypotheses"
        title="Four investigations. Nine rejected hypotheses."
        lead={
          <>
            Nine hypotheses have been rejected across this programme, and four
            investigations are documented here in detail. F1 is an objective-validity
            audit rather than a learning hypothesis; F2–F4 are learning hypotheses that
            each had an acceptance rule written before the run. The rest of the{" "}
            <a href="https://github.com/rahat728/morl-ur5e-manipulation/blob/main/docs/FALSIFIED.md">
              full register
            </a>{" "}
            covers the energy/smoothness speed alias, checkpoint-selection honesty, a
            noise-matched control, PPO finetuning on the BC baseline, and adaptive KL.
            Rejecting these is what turned “a tuning problem” into a scoped, defensible
            negative result. The outcome points to critic learning at 192 transitions
            per update rather than to the objective definitions — that is the
            interpretation the evidence supports, not a demonstrated single cause.
          </>
        }
      />

      <div className="table-wrap" style={{ marginTop: 30 }}>
        <table>
          <thead>
            <tr>
              <th>claim</th>
              <th>prediction if true</th>
              <th>measured</th>
              <th>verdict</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <a href="#f1">F1 · objective definition</a>
              </td>
              <td>E1 energy/smoothness are valid objectives</td>
              <td>smoothness ≈ starting pose, 99.8% at step 0</td>
              <td>
                <Pill tone="fail">replaced by E2</Pill>
              </td>
            </tr>
            <tr>
              <td>
                <a href="#f2">F2 · residual magnitude</a>
              </td>
              <td>a smaller correction stops the collapse but keeps learning</td>
              <td>RAD 0.006 = oracle (+0.26 energy, −0.14 smooth)</td>
              <td>
                <Pill tone="fail">rejected</Pill>
              </td>
            </tr>
            <tr>
              <td>
                <a href="#f3">F3 · success signal</a>
              </td>
              <td>a terminal gate penalty fixes the collapse and the success critic</td>
              <td>collapse unchanged, explained variance {minus(site.diagnostics.ev_success.interior_gated.final, 3)}</td>
              <td>
                <Pill tone="fail">rejected</Pill>
              </td>
            </tr>
            <tr>
              <td>
                <a href="#f4">F4 · λ at this scale</a>
              </td>
              <td>interior λ differs from (1,0,0) on energy or smoothness</td>
              <td>Δenergy +0.55 (CI includes 0), Δsmooth −11.6</td>
              <td>
                <Pill tone="fail">rejected</Pill>
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <Section
        id="f1"
        title="F1 · The first objective definition measured the wrong thing"
        intro="This one is a validity failure, not a learning failure. It is kept first because nothing else is interpretable until it is fixed."
      >
        <div className="two-col">
          <div>
            <p>
              The first smoothness term (E1) was built from the joint configuration, not
              from motion. A diagnostic on the recorded episodes showed that{" "}
              <b>99.8% of the smoothness return came from the initial step</b>: the
              objective mostly rewarded “stay near the home pose”. A policy optimising it
              could ignore the trajectory entirely.
            </p>
            <p>
              Energy had a related problem: it was not normalised per joint, so the
              large joints dominated and the wrist contribution vanished.
            </p>
            <p>
              E2 replaced both with measured quantities — per-joint normalised torque
              squared with per-joint limits, and measured joint acceleration — and every
              E1-based number was removed from the record, including a vertex sweep and
              an interior point that had looked promising.
            </p>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>term</th>
                  <th>E1 (invalid)</th>
                  <th>E2 (used)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>energy</td>
                  <td>unnormalised actuator effort</td>
                  <td>−Σ (F_j / F_max,j)²</td>
                </tr>
                <tr>
                  <td>smooth</td>
                  <td>joint-configuration proxy</td>
                  <td>−||q̈||² / 100</td>
                </tr>
                <tr>
                  <td>step-0 share</td>
                  <td className="num">99.8%</td>
                  <td className="num">0 by construction</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </Section>

      <Section
        id="f2"
        title="F2 · Shrinking the correction removes the symptom and the learning"
        intro="Prediction: if the collapse comes from too much residual authority, a small bound should preserve the reach while still allowing improvement."
      >
        <div className="two-col">
          <Figure
            src="figures/residual_bound.png"
            alt="Log-scale comparison of one rate-limited step, measured residual drift, RAD 0.006 and RAD 0.5"
            caption={
              <>
                <b>The bound was never the same size as the problem.</b> A legal step is
                0.006 rad; the learned correction drifted by 0.00489 rad. RAD = 0.5 is
                83 steps’ worth of authority, while RAD = 0.006 is exactly one step.
              </>
            }
            source="measure_residual_shift.py; README §27.18–27.20"
          />
          <div>
            <p>
              With RAD = 0.5, success collapses from {collapse(50)} to {collapse(100)}
              between iterations 50 and 100. With RAD = 0.006, the collapse disappears — and so does every
              difference from the oracle:
            </p>
            <div className="table-wrap" style={{ marginBottom: 16 }}>
              <table>
                <thead>
                  <tr>
                    <th>RAD 0.006 − oracle</th>
                    <th>success</th>
                    <th>energy</th>
                    <th>smooth</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>paired, n = 128</td>
                    <td className="num">{signed(dRad.success.mean, 3)}</td>
                    <td className="num">{signed(dRad.energy.mean, 2)}</td>
                    <td className="num">{signed(dRad.smooth.mean, 2)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p>
              All three differences are far below the noise band ({site.noise_band.energy}{" "}
              energy, {site.noise_band.smooth} smooth). A policy that cannot move is a
              copy, not a learner, so F2 is rejected: the collapse is not explained by
              the size of the correction.
            </p>
          </div>
        </div>
      </Section>

      <Section
        id="f3"
        title="F3 · Aligning the reward with the gate does not fix the critic"
        intro="This was pre-registered as D1. The gate was verified before the learning result was read, so a null result cannot be blamed on a broken intervention."
      >
        <div className="two-col">
          <div>
            <p>
              <b>Pre-registered rule (D1).</b> Success ≥ 0.90 at all four checkpoints and
              explained variance of the success head &gt; 0.3 at iteration 199;
              otherwise stop CPU residual fine-tuning.
            </p>
            <p>
              <b>Wiring check first.</b> If the penalty is not active, the test is
              meaningless. On 128 episodes the oracle loses only{" "}
              {Math.abs(gate.oracle_delta_per_episode).toFixed(4)} per episode — a few
              boundary steps — whereas a policy that ends out of the gate loses{" "}
              {Math.abs(gate.interior_delta_per_episode).toFixed(2)}. The penalty acts on
              the intended window.
            </p>
            <div className="table-wrap" style={{ marginBottom: 14 }}>
              <table>
                <thead>
                  <tr>
                    <th>R_success sum</th>
                    <th>ungated</th>
                    <th>gated</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>oracle, 128 eps</td>
                    <td className="num">{gate.oracle_ungated.toFixed(2)}</td>
                    <td className="num">{gate.oracle_gated.toFixed(2)}</td>
                  </tr>
                  <tr>
                    <td>interior m100, 64 eps</td>
                    <td className="num">{gate.interior_ungated.toFixed(2)}</td>
                    <td className="num">{gate.interior_gated.toFixed(2)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
          <Figure
            src="figures/success_vs_iteration.png"
            alt="Validation success against training iteration for the interior-λ runs, the success-only control and the RAD 0.006 run"
            caption={
              <>
                <b>The collapse is unchanged by the gate.</b> v3 interior λ (dark
                purple) still goes {collapse(50)} → {collapse(100)}. The success-only
                control (brown) dips
                and recovers to 1.000. The pre-registered selection rule (90%) is the
                dashed line.
              </>
            }
            source="figures generated from the 64-episode validation JSONs"
          />
        </div>

        <div className="grid three" style={{ marginTop: 20 }}>
          <div className="card flat">
            <h4>Interior λ, gated</h4>
            <p className="small" style={{ marginBottom: 6 }}>
              checkpoints 50 → 100
            </p>
            <div className="stat-value" style={{ fontSize: 26 }}>
              {collapse(50)} → {collapse(100)}
            </div>
          </div>
          <div className="card flat">
            <h4>Explained variance, iteration 199</h4>
            <p className="small" style={{ marginBottom: 6 }}>
              the quantity D1 required to exceed 0.3
            </p>
            <div className="stat-value" style={{ fontSize: 26, color: "var(--fail)" }}>
              {minus(site.diagnostics.ev_success.interior_gated.final, 3)}
            </div>
            <p className="small" style={{ marginTop: 4, marginBottom: 0 }}>
              ungated comparator: {minus(site.diagnostics.ev_success.ungated_comparator.final, 3)}
            </p>
          </div>
          <div className="card flat">
            <h4>Gate cost, oracle</h4>
            <p className="small" style={{ marginBottom: 6 }}>
              per episode, 128 held-out
            </p>
            <div className="stat-value" style={{ fontSize: 26 }}>
              −{Math.abs(gate.oracle_delta_per_episode).toFixed(4)}
            </div>
            <p className="small" style={{ marginTop: 4, marginBottom: 0 }}>
              of a maximum −50 for a failing policy
            </p>
          </div>
        </div>

        <Callout tone="fail" label="D1 verdict" title="Rejected: the success head stays unlearnable at this batch size">
          <p>
            A 100-step, 0.5-per-step terminal penalty did not change the collapse and did
            not move explained variance. “The soft kernel starves the success critic” is
            no longer a viable explanation; the critic itself is the constraint.
          </p>
        </Callout>
      </Section>

      <Section
        id="f4"
        title="F4 · No measurable λ effect at this scale"
        intro="This was pre-registered as D2: a response counts only if it exceeds the noise band while success stays within 0.02 of the oracle."
      >
        <div className="two-col">
          <Figure
            src="figures/paired_deltas.png"
            alt="Forest plots of paired success, energy and smoothness deltas with confidence intervals"
            caption={
              <>
                <b>Three contrasts, three axes.</b> Confidence intervals are paired
                bootstrap over 128 episodes. Grey bands show the noise measured by
                jittering the oracle; an effect must clear them to count.
              </>
            }
            source="analyze_bc_baselines.py, 2,000 bootstrap resamples"
          />
          <div>
            <p>
              <b>Pre-registered rule (D2).</b> A λ effect requires{" "}
              <code>|Δsmooth| &gt; {site.noise_band.smooth}</code> or{" "}
              <code>|Δenergy| &gt; {site.noise_band.energy}</code> against the oracle{" "}
              <i>while success stays within 0.02</i>.
            </p>
            <p>
              Neither learned policy clears the success clause: interior λ costs{" "}
              {Math.abs(dInterior.success.mean).toFixed(3)} and the control{" "}
              {Math.abs(dControl.success.mean).toFixed(3)}. D2 fails by its own
              conjunction.
            </p>
            <p>
              The λ-specific increment is smaller than the noise band on both axes:
              the success-only control differs from the interior point by{" "}
              <b>{signed(dBetween.energy.mean, 2)} points of effort</b> (CI{" "}
              [{dBetween.energy.lo.toFixed(2)}, {dBetween.energy.hi.toFixed(2)}], band{" "}
              {site.noise_band.energy}) and {signed(dBetween.smooth.mean, 1)} of
              smoothness (band {site.noise_band.smooth}). So no λ-ordered trade-off is
              established at this scale — which is not the same as showing preference
              conditioning cannot produce one, because this is one training seed.
            </p>
          </div>
        </div>

        <div className="table-wrap" style={{ marginTop: 20 }}>
          <table>
            <thead>
              <tr>
                <th>contrast</th>
                <th>success</th>
                <th>R_energy</th>
                <th>R_smooth</th>
              </tr>
            </thead>
            <tbody>
              {[dInterior, dControl, dBetween].map((d) => (
                <tr key={d.label}>
                  <td>{d.label}</td>
                  <td className="num">{ciPct(d.success)}</td>
                  <td className="num">
                    {signed(d.energy.mean)}{" "}
                    <span className="small">
                      [{d.energy.lo.toFixed(2)}, {d.energy.hi.toFixed(2)}]
                    </span>
                  </td>
                  <td className="num">
                    {signed(d.smooth.mean)}{" "}
                    <span className="small">
                      [{d.smooth.lo.toFixed(2)}, {d.smooth.hi.toFixed(2)}]
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="table-note">
          <b>Reference points.</b> Oracle {pct(oracle.success)} / energy{" "}
          {oracle.returns.energy.mean.toFixed(2)} / smooth{" "}
          {oracle.returns.smooth.mean.toFixed(2)} · interior λ {pct(interior.success)} /{" "}
          {interior.returns.energy.mean.toFixed(2)} /{" "}
          {interior.returns.smooth.mean.toFixed(2)} · control {pct(control.success)} /{" "}
          {control.returns.energy.mean.toFixed(2)} /{" "}
          {control.returns.smooth.mean.toFixed(2)}. Energy and smoothness are{" "}
          <i>less negative is better</i>. The control’s energy advantage over the
          interior point ({signed(dBetween.energy.mean, 2)}) is inside the noise band and
          its confidence interval covers zero.
        </p>

        <Figure
          src="figures/objective_plane.png"
          alt="Scatter of mean energy against mean smoothness for the oracle, interior points and controls, with a noise-band rectangle around the oracle"
          caption={
            <>
              <b>Every policy lands inside the oracle noise band.</b> The rectangle is
              the region reachable by jittering the oracle with 0.00489 rad of noise.
              The interior points across seeds 42–44 scatter around it without a
              consistent direction; the success-only control does not sit at a distinct
              energy level.
            </>
          }
          source="held-out 128-episode JSONs for each seed; noise band from the oracle + noise control"
        />
      </Section>

      <Section
        id="front"
        title="Why there is no hypervolume"
        intro="A front is only meaningful if the objectives are valid and respond to the preference. Neither condition holds yet."
      >
        <div className="two-col">
          <div>
            <p>
              Hypervolume, ideal and nadir points all summarise a set of non-dominated
              policies. Here the candidate policies are either dominated by the oracle
              (worse success and worse energy) or indistinguishable from it inside the
              noise band. Computing a front from them would put noise on an axis and
              give the result a precision the experiment does not have.
            </p>
            <p>
              The mechanism is visible in the training logs: the success critic’s
              explained variance is negative at the end of every run, and the only
              configuration that keeps success is the one with a single active
              objective. With three heads and 192 transitions per update, the update
              cannot fit the signal — so λ has nothing well-estimated to reweight.
            </p>
            <p>
              What would change this: a λ change that moves energy or smoothness beyond
              the noise band on at least two training seeds, with success held within
              0.02. Then a front is worth computing.
            </p>
          </div>
          <Callout tone="blocked" label="Recorded decision" title="CPU residual fine-tuning is closed">
            <p>
              Per the pre-registered rule, this line of work stops at the negative
              result. The remaining options are a staged curriculum (success head first,
              then unfreeze the others) or GPU-scale training from scratch. Neither is
              claimed here, and neither can retroactively make the current numbers
              publishable as a front.
            </p>
            <p className="small" style={{ marginBottom: 0 }}>
              <Link href="/evidence">See every table and interval →</Link>
            </p>
          </Callout>
        </div>
      </Section>
    </>
  );
}
