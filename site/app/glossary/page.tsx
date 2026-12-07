import { Callout, PageHead, Section } from "../../components/ui";
import { minus, site } from "../../lib/data";
import type { Metadata } from "next";

const TERMS: { term: string; body: string }[] = [
  {
    term: "episode",
    body: "One attempt: the arm starts from its pose, the target is placed, and the controller gets 10 seconds (500 control steps) to reach it. Metrics are computed on the last step.",
  },
  {
    term: "position_error",
    body: "Straight-line distance in metres between the tool tip and the target. The headline number is this distance at the final step; the minimum over the episode is logged separately.",
  },
  {
    term: "success gate",
    body: "The rule that turns a distance into a yes/no: error below 5 cm on the final step. “ever” counts any step and is optimistic; “dwell” requires staying inside for 20 steps.",
  },
  {
    term: "joint-target rate limit",
    body: "A cap on how fast the commanded joint position may change. At 0.3 rad/s and 0.02 s per step, a joint moves at most 0.006 rad per step. Deployment demos use 0.6 rad/s; comparisons here use 0.3.",
  },
  {
    term: "λ (lambda) / preference",
    body: "Three weights summing to 1 that say how much success, energy and smoothness matter. λ = (1,0,0) means “success only”; an interior λ mixes all three. The claim under test is that changing λ produces a trade-off.",
  },
  {
    term: "reward vector",
    body: "Each step returns three numbers instead of one. Training samples a preference and optimises the weighted sum, but the components stay separate in the logs so each can be reported on its own.",
  },
  {
    term: "Pareto dominance / front",
    body: "Policy A dominates B if A is at least as good on every objective and strictly better on one. The Pareto front is the set of non-dominated policies. A point that is worse on everything is not on the front.",
  },
  {
    term: "hypervolume",
    body: "A single number summarising a whole front (the volume between the front and a reference point). It is only meaningful if the front is valid. No hypervolume is reported here.",
  },
  {
    term: "IK oracle",
    body: "A scripted inverse-kinematics controller that solves the reach directly. It is a success reference and the source of demonstrations, not a learned baseline and not an energy-optimised one.",
  },
  {
    term: "behaviour cloning (BC)",
    body: "Supervised learning that copies the oracle's action from its observation. It produces a competent starting policy without any reward signal.",
  },
  {
    term: "residual policy",
    body: "π = π_BC + Δ: the BC network stays frozen and a learned correction Δ is added. Keeps the arm from forgetting how to reach while the objectives are trained.",
  },
  {
    term: "RAD (residual authority)",
    body: "The hard bound on the correction: Δ is passed through RAD·tanh(·), so it can never move the action mean by more than RAD radians. 0.5 was too permissive; 0.006 removed learning entirely.",
  },
  {
    term: "actor and critic",
    body: "The actor picks actions. The critic predicts how much reward is coming, separately per objective (three heads). PPO updates the actor from the difference between predicted and observed return.",
  },
  {
    term: "advantage",
    body: "“Was this action better than the critic expected?” With three objectives there are three advantages; λ sets how much each one matters in the update.",
  },
  {
    term: "explained variance (EV)",
    body: `How well the critic predicts returns: 1 is perfect, 0 is no better than always predicting the mean, negative is worse than the mean. The success head ends at ${minus(site.diagnostics.ev_success.interior_gated.final)} for the interior point and ${minus(site.diagnostics.ev_success.control_gated.final)} for the control.`,
  },
  {
    term: "PPO",
    body: "Proximal policy optimisation: a policy-gradient method that limits how far each update may move the policy. Here it is the multi-head variant with fixed schedule and learning rate.",
  },
  {
    term: "pre-registration",
    body: "Writing the acceptance rule and the analysis before running the experiment, so the result cannot be chosen after seeing it. D1 and D2 were pre-registered rules; both failed.",
  },
  {
    term: "checkpoint rule",
    body: "Evaluate every 50 iterations on validation seeds; take the first checkpoint with success ≥ 90%, and stop at the first later drop below 90%. Applied mechanically to every run.",
  },
  {
    term: "validation vs held-out seeds",
    body: "Seeds 42–45 select the checkpoint (64 episodes). Seeds 50–57 are never used for selection and produce the final 128-episode claims.",
  },
  {
    term: "paired comparison",
    body: "Every policy is evaluated on the same target/seed/environment cells. Comparing two policies therefore removes target difficulty from the difference.",
  },
  {
    term: "bootstrap confidence interval",
    body: "Resample the paired episodes 2,000 times and take the middle 95% of the resulting means. If an interval crosses zero, the sign of the effect is not established.",
  },
  {
    term: "noise band",
    body: `The change produced by adding ${site.noise_band.std_rad} rad of random jitter to the oracle: ${site.noise_band.energy} energy and ${site.noise_band.smooth} smoothness points. Smaller differences are indistinguishable from doing nothing.`,
  },
  {
    term: "seed-level unit of analysis",
    body: "The training run is the independent replicate. Eight evaluation seeds × sixteen environments are 128 episodes from one training run, not 128 independent trainings.",
  },
];

export const metadata: Metadata = {
  title: "Glossary and reproduction",
  description:
    "Plain-language definitions and the commands that regenerate the data, figures and static site.",
};

export default function GlossaryPage() {
  return (
    <>
      <PageHead
        kicker="07 · Glossary and reproduction"
        title="The vocabulary, in plain language, and the commands that regenerate everything."
        lead={
          <>
            The site is written for a reader who knows robotics but not necessarily
            multi-objective RL jargon. If a term below is used on another page, this is
            the definition it is using.
          </>
        }
      />

      <Section title="Terms">
        <div className="grid two">
          {TERMS.map((t) => (
            <div className="card flat" key={t.term}>
              <h3>{t.term}</h3>
              <p className="small" style={{ marginBottom: 0 }}>
                {t.body}
              </p>
            </div>
          ))}
        </div>
      </Section>

      <Section
        id="reproduce"
        title="Reproduce the site"
        intro="The site is generated from the evaluation logs, not hand-maintained. Figures and tables update when the JSONs do."
      >

        <Callout tone="neutral" label="Artefacts" title="What is public, and what is not">
          <p>
            The public repository includes the source code, the generated evaluation
            data and the figures used in this research record. Raw evaluation logs and
            trained checkpoints are currently retained locally and are not included in
            the public repository.
          </p>
          <p>
            The published analysis can therefore be inspected using the available
            generated data, but independently regenerating every reported result from
            the original training runs is not currently possible from the public
            artefacts alone.
          </p>
        </Callout>
        <div className="grid two">
          <div className="card">
            <h3>1 · Regenerate data and figures</h3>
            <p className="small">
              Needs only system Python with numpy, matplotlib and Pillow. Reads the
              evaluator JSONs from the log root, computes the bootstrap intervals,
              renders the figures, copies the rollouts and writes{" "}
              <code>site/data/site-data.json</code>.
            </p>
            <pre>
              <code>{`python3 site/scripts/build_data.py

# optional: skip copying the rollout media
python3 site/scripts/build_data.py --skip-media`}</code>
            </pre>
          </div>
          <div className="card">
            <h3>2 · Build the static site</h3>
            <p className="small">
              Next.js static export to <code>site/out</code>. The build artefact is
              not committed: CI rebuilds it from source on every push, so the
              published site cannot drift from the pages you edit.
            </p>
            <pre>
              <code>{`cd site
npm install
npm run build

# preview
python3 -m http.server 8082 --directory out`}</code>
            </pre>
          </div>
          <div className="card">
            <h3>3 · Publish</h3>
            <p className="small">
              A GitHub Actions workflow rebuilds the site with the repository sub-path
              and deploys it to Pages on every push that touches <code>site/</code> or
              the visual assets. No build artefacts are generated by hand on the server.
            </p>
            <pre>
              <code>{`git push origin main
# workflow: .github/workflows/pages.yml
# URL: https://rahat728.github.io/morl-ur5e-manipulation/`}</code>
            </pre>
          </div>
          <div className="card">
            <h3>4 · Re-run an evaluation</h3>
            <p className="small">
              The numbers on the site come from these commands. They require the
              simulator and a checkpoint; the site generator itself does not.
            </p>
            <pre>
              <code>{`cd sim/ur5e_mjlab
uv run --with mjlab python evaluate_bc_sweep.py \\
  --checkpoint RUN/model_50.pt --residual-max-delta 0.5 \\
  --caps 0.3 --episode-lengths 10 --num-envs 16 \\
  --seeds 50 51 52 53 54 55 56 57 \\
  --json-out results/holdout128.json`}</code>
            </pre>
          </div>
        </div>
      </Section>

      <Section title="Repository map">
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>path</th>
                <th style={{ textAlign: "left" }}>contents</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>
                  <code>README.md</code>
                </td>
                <td style={{ textAlign: "left" }}>
                  front door: where to start, repo map, conventions
                </td>
              </tr>
              <tr>
                <td>
                  <code>docs/STATE.md</code>
                </td>
                <td style={{ textAlign: "left" }}>
                  current state, blockers and the single next action
                </td>
              </tr>
              <tr>
                <td>
                  <code>docs/RECORD.md</code>
                </td>
                <td style={{ textAlign: "left" }}>
                  experiment record §27.1–27.22, including the pre-registrations
                </td>
              </tr>
              <tr>
                <td>
                  <code>docs/FALSIFIED.md</code>
                </td>
                <td style={{ textAlign: "left" }}>
                  rejected hypotheses and the criterion each one failed
                </td>
              </tr>
              <tr>
                <td>
                  <code>docs/4-month-plan.md</code>
                </td>
                <td style={{ textAlign: "left" }}>current plan and status snapshot</td>
              </tr>
              <tr>
                <td>
                  <code>sim/ur5e_mjlab/</code>
                </td>
                <td style={{ textAlign: "left" }}>
                  simulator env, MORL PPO, training, evaluation and analysis scripts
                </td>
              </tr>
              <tr>
                <td>
                  <code>site/</code>
                </td>
                <td style={{ textAlign: "left" }}>
                  this Next.js app, the data generator and the generated JSON/figures
                </td>
              </tr>
              <tr>
                <td>
                  <code>docs/visuals/</code>
                </td>
                <td style={{ textAlign: "left" }}>
                  source renders used by the gallery
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </Section>
    </>
  );
}
