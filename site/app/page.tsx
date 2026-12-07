import Link from "next/link";

import { Callout, Figure, PageHead, Pill, Section } from "../components/ui";
import { cm, curveSuccess, findSet, minus, pct, site } from "../lib/data";

const REPO = "https://github.com/rahat728/morl-ur5e-manipulation";

export default function OverviewPage() {
  const oracle = findSet("oracle");
  const selected =
    site.policies.find((p) => p.id === "interior_lambda_iter50") ?? site.policies[0];
  const collapsed =
    site.policies.find((p) => p.id === "interior_lambda_iter100") ?? site.policies[0];

  return (
    <>
      <PageHead
        kicker="Initial experimental results · December 2026"
        title="A UR5e that learned to reach, but not to trade off objectives"
        lead={
          <>
            We trained a simulated robot arm to reach a target while balancing three
            competing goals: success, joint effort and smooth movement. Reaching
            worked. The preference-conditioned policy did not learn a reliable
            trade-off under our CPU training budget. This record shows what we
            measured, which tests failed, and what the evidence supports.
          </>
        }
      >
        <div className="actions">
          <Link href="/falsifications">What failed</Link>
          <Link href="/evidence">Evidence</Link>
          <Link href="/gallery">Watch rollouts</Link>
          <a href={REPO}>Code</a>
        </div>
        <p className="author-line">
          Rahat · Dept. of Mechatronics Engineering, KUET ·{" "}
          <a href="mailto:rahat728@gmail.com">rahat728@gmail.com</a>
        </p>
      </PageHead>

      <div className="hidden md:block">
        <Figure
          src="media/v3-gate/contact_sheet.png"
          alt="Five frames from each of four controllers at the same starting pose, showing an arm reaching toward or falling short of a green target."
          caption={
            <>
              <b>Four controllers, the same target and the same starting pose.</b> The
              scripted controller and the success-only control settle inside the gate.
              The multi-objective policy settles at {cm(selected.final_error)} at its
              selected checkpoint, then misses at {cm(collapsed.final_error)} fifty
              updates later. These are illustrative episodes, not aggregate results.
            </>
          }
          source="Five frames per policy, 0–10 s, one episode each. Full videos and per-episode errors under Rollouts."
        />
      </div>
      <div className="md:hidden">
        <Figure
          src="figures/task_frames.png"
          alt="Two frames: the arm at its start pose, and settled with the end effector around a green target."
          caption={
            <>
              <b>The task.</b> A target appears at a random position; the controller has
              ten seconds to settle within 5 cm of it. The question is whether the arm
              can do that while also spending less effort and moving smoothly.
            </>
          }
          source="Start pose and settled pose of one demonstration episode."
        />
      </div>

      <Section title="What we found" intro="Three claims, in the order the evidence supports them.">
        <div className="grid three">
          <div className="card">
            <div className="card-head">
              <Pill tone="pass">Works</Pill>
            </div>
            <h3>Reaching the target</h3>
            <p>
              A scripted controller solves the task; a network trained on its
              demonstrations copies it. On targets it never trained on,{" "}
              {pct(oracle.success)} of {oracle.n} held-out episodes end inside the 5 cm
              goal, with a {cm(oracle.final_error_mean)} mean final error.
            </p>
          </div>
          <div className="card">
            <div className="card-head">
              <Pill tone="fail">Fails at this scale</Pill>
            </div>
            <h3>Adding the other two goals</h3>
            <p>
              Training on all three at once reaches{" "}
              {pct(curveSuccess("v3-interior-s42", 50), 0)} validation success at update
              50 and collapses to {pct(curveSuccess("v3-interior-s42", 100))} by update
              100. Charging an extra terminal penalty for missing the target does not
              prevent it, and the success critic ends at{" "}
              {minus(site.diagnostics.ev_success.interior_gated.final)} explained
              variance — worse than predicting the mean.
            </p>
          </div>
          <div className="card">
            <div className="card-head">
              <Pill tone="blocked">Not established</Pill>
            </div>
            <h3>A trade-off curve</h3>
            <p>
              Changing the preference weights did not produce a reliable ordering of the
              energy objective beyond the measured noise. Without that ordering there is
              nothing to plot, so no Pareto front and no hypervolume is reported.
            </p>
          </div>
        </div>

        <Callout tone="blocked" label="Scope" title="What these results cover">
          <p>
            All headline multi-objective experiments used 8 environments × 24 steps per
            update (192 transitions), trained on CPU.
          </p>
          <p>
            The headline multi-objective rows come from a single training seed (42). The
            128 held-out evaluation episodes quantify variability across episodes, not
            across independently trained policies. The earlier interior point was
            replicated on training seeds 42–44, and its signs flip across them.
          </p>
          <p>
            These conclusions apply to this tested configuration. They do not establish
            that preference-conditioned multi-objective learning is generally
            ineffective.
          </p>
          <p className="small" style={{ marginBottom: 0 }}>
            Full tables with intervals: <Link href="/evidence">Evidence</Link>. Every
            rejection with its acceptance rule:{" "}
            <Link href="/falsifications">What failed</Link>.
          </p>
        </Callout>
      </Section>

      <Section
        title="How it works"
        intro="Three steps. The third one is the one that failed."
      >
        <div className="flow three">
          <div className="flow-step">
            <h3>Demonstrate</h3>
            <p>
              A scripted inverse-kinematics controller reaches randomly placed targets.
              We record its behaviour as training demonstrations.
            </p>
          </div>
          <div className="flow-step">
            <h3>Copy</h3>
            <p>
              A neural network learns to reproduce the controller from the arm’s joint
              state. This produces the working reaching benchmark.
            </p>
          </div>
          <div className="flow-step">
            <h3>Adjust</h3>
            <p>
              Reinforcement learning tries to improve joint effort and smoothness while
              preserving the reach. Under the tested budget, the reach is lost first.
            </p>
          </div>
        </div>

        <Figure
          src="figures/success_vs_iteration.png"
          alt="Line chart of validation success against training iteration. The multi-objective runs start at 100 percent and fall below 25 percent by iteration 100."
          caption={
            <>
              <b>Success during training, on validation targets.</b> The
              multi-objective policy reaches 100% and collapses by update 100. The
              success-only control stays high — which is why the failure is about the
              trade-off, not about reaching.
            </>
          }
          source="Validation seeds 42–45, 64 episodes each. Full detail under Evidence."
        />
      </Section>

      <Section title="Go deeper">
        <ul className="link-list">
          <li>
            <Link href="/falsifications">
              <strong>Findings</strong>{" "}
              <span>Four detailed investigations from a register of nine rejected hypotheses.</span>
            </Link>
          </li>
          <li>
            <Link href="/evidence">
              <strong>Evidence</strong>{" "}
              <span>Measurements, confidence intervals, per-seed results and provenance.</span>
            </Link>
          </li>
          <li>
            <Link href="/pipeline">
              <strong>Method</strong>{" "}
              <span>Task formulation, reward functions, architecture and training configuration.</span>
            </Link>
          </li>
        </ul>
      </Section>

      <Section title="Cite this record">
        <p>
          There is no paper yet. If you need to point at this work, cite the record
          itself:
        </p>
        <pre>
          <code>{`Rahat (2026). A UR5e that learned to reach, but not to trade off objectives:
initial experimental results. Dept. of Mechatronics Engineering, KUET.
https://rahat728.github.io/morl-ur5e-manipulation/`}</code>
        </pre>
        <p className="small">
          The public repository includes the source, the generated evaluation data and
          the figures. Raw evaluation logs and trained checkpoints are retained locally,
          so the published analysis can be inspected from the available data but not
          regenerated from the original training runs. See{" "}
          <Link href="/glossary#reproduce">reproducibility</Link>.
        </p>
      </Section>
    </>
  );
}
