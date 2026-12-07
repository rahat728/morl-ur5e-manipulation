import Link from "next/link";

import { Callout, PageHead, Pill, Section, Stat, VideoFigure } from "../components/ui";
import { cm, findSet, minus, pct, site } from "../lib/data";

export default function OverviewPage() {
  const oracle = findSet("oracle");
  const interior = findSet("interior50");
  const control = findSet("control150");
  const oracleVideo = site.policies[0];

  return (
    <>
      <PageHead
        kicker="A four-month research programme · Initial experimental results · December 2026"
        title="A UR5e that reaches, and the multi-objective policy that does not (yet)."
        lead={
          <>
            Can an arm learn to trade off arriving quickly, spending less effort, and
            moving smoothly — instead of only reaching?
          </>
        }
      />

      <div className="byline">
        <span>State-based MORL</span>
        <span>UR5e · MuJoCo</span>
        <span>Rahat · Dept. of Mechatronics Engineering, KUET</span>
        <span>CPU-only · 8 envs</span>
      </div>

      <div className="abstract">
        <p>
          This site is the record of trying that as a multi-objective reinforcement
          learning (MORL) problem on a simulated UR5e, state-based rather than vision,
          from scripted demonstrations to a policy that should follow a stated
          preference. Reaching was learned; the trade-off was not, at
          the scale available here. The four assumptions that broke, with the
          measurement behind each, are set out below.
        </p>
        <p>
          <b>Who it is for.</b> Two minutes: the three claims below. Checking a claim:{" "}
          <Link href="/evidence">Evidence</Link>. Rebuilding it:{" "}
          <Link href="/pipeline">Method</Link> and{" "}
          <Link href="/glossary">Glossary &amp; reproduction</Link>.
        </p>
        <p className="meta">
          <a href="https://github.com/rahat728/morl-ur5e-manipulation">Repository</a> ·
          data {site.meta.generated_at} at commit <code>{site.meta.commit}</code> ·{" "}
          <a href="mailto:rahat728@gmail.com">rahat728@gmail.com</a>
        </p>
        <p className="meta">
          Public artefacts: source and generated data. Raw evaluation logs and trained
          checkpoints are local only — see{" "}
          <Link href="/glossary#reproduce">reproducibility</Link>.
        </p>
      </div>

      <div className="grid three" style={{ marginTop: 30 }}>
        <Stat
          kicker="Benchmark"
          tone="pass"
          value={pct(oracle.success)}
          label="held-out success, IK-oracle BC"
          sub={`${cm(oracle.final_error_mean)} mean final error · ${oracle.n} paired episodes · 0.3 rad/s cap`}
        />
        <Stat
          kicker="Multi-objective learning"
          tone="fail"
          value={minus(site.diagnostics.ev_success.interior_gated.final)}
          label="success-critic explained variance"
          sub={`Negative means worse than predicting the mean. The gated control ends at ${minus(
            site.diagnostics.ev_success.control_gated.final,
          )}, so it is not a critic-learning fix either.`}
        />
        <Stat
          kicker="Pareto front"
          tone="blocked"
          value="Not claimed"
          label="hypervolume / ideal / nadir"
          sub="Changing λ has not been shown to move the objectives beyond the measured noise band."
        />
      </div>

      <div className="hero-video">
        <VideoFigure
          src={oracleVideo.video}
          poster={oracleVideo.zoom}
          caption={
            <>
              <b>The part that works.</b> One held-out episode of the behaviour-cloned
              IK oracle (seed 42), rendered at 320×240 by the CPU renderer. The arm
              reaches a randomly placed target and settles inside the 5 cm gate.
            </>
          }
          source={`${oracleVideo.video} · one episode, not an aggregate`}
        />
        <div className="hero-note card flat">
          <h3>What you are watching</h3>
          <p>
            One episode is illustrative, not evidence: it shows the behaviour-cloned
            controller doing the reaching task, which is the part of this study that
            works. The four rejected hypotheses are on{" "}
            <Link href="/falsifications">Findings</Link>; the distributions behind them
            are on <Link href="/evidence">Evidence</Link>.
          </p>
          <p>
            The two reference results are the oracle (<b>{pct(oracle.success)}</b>{" "}
            success, {cm(oracle.final_error_mean)}) and the trained interior-λ policy
            (<b>{pct(interior.success)}</b>, {cm(interior.final_error_mean)}); the
            success-only control reaches <b>{pct(control.success)}</b>.
          </p>
          <p className="small" style={{ marginBottom: 0 }}>
            Published as a negative-results record: the benchmark and evaluation
            protocol are the contribution, not a front that the data cannot support.
          </p>
        </div>
      </div>

      <Section
        title="The short version"
        intro="Three claims, in the order the evidence supports them."
      >
        <div className="grid three">
          <div className="card">
            <div className="card-head">
              <Pill tone="pass">Verified</Pill>
            </div>
            <h3>Reaching works at this scale</h3>
            <p>
              A scripted inverse-kinematics (IK) controller reaches the target; behaviour cloning copies it
              from 57,600 recorded transitions. On 128 held-out episodes the copy
              succeeds {pct(oracle.success)} of the time with a{" "}
              {cm(oracle.final_error_mean)} mean final error. The success gate and the
              joint-rate limiter are in place, so “success” means <i>still within
              5 cm at the last step</i>, not “passed through the goal”.
            </p>
          </div>
          <div className="card">
            <div className="card-head">
              <Pill tone="fail">Blocked</Pill>
            </div>
            <h3>Adding objectives breaks this policy</h3>
            <p>
              Training a residual policy on top of BC with λ = (0.6, 0.25, 0.15) works
              at iteration 50 (100% validation success) and collapses by iteration 100
              (22%). Adding an explicit terminal success penalty does not change it.
              The success critic’s explained variance ends at{" "}
              {minus(site.diagnostics.ev_success.interior_gated.final)}: it never learns a
              usable “did that help success?” signal.
            </p>
          </div>
          <div className="card">
            <div className="card-head">
              <Pill tone="blocked">Not claimed</Pill>
            </div>
            <h3>λ does not order the objectives in these runs</h3>
            <p>
              At matched success, the λ = (1, 0, 0) control saves the same energy as the
              interior-λ point (difference +0.55 points, 95% CI includes zero) while
              being <i>less</i> smooth (−11.6). If “ignore energy” and “optimise energy”
              produce the same energy, there is no trade-off to plot — so no Pareto
              front and no hypervolume are reported.
            </p>
          </div>
        </div>
        <p className="table-note">
          <b>Scope of all three claims.</b> 8 environments × 24 steps per update
          (192 transitions), CPU only, measured on held-out evaluation seeds 50–57.
          The multi-objective rows come from a single training seed (42); the earlier
          interior point was replicated on training seeds 42–44 and its signs flip
          across them. The intervals on <Link href="/evidence">Evidence</Link> therefore
          describe episode-to-episode variability, not variation between independently
          trained policies.
        </p>
      </Section>

      <Section
        title="What you can check here"
        intro="Each claim links to the page that shows its measurement."
      >
        <div className="grid three">
          <Link className="card" href="/gallery" style={{ textDecoration: "none", color: "inherit" }}>
            <h3>Watch the policies →</h3>
            <p className="small" style={{ margin: 0 }}>
              Four rollouts on the same target: the oracle, the selected interior point,
              the collapsed checkpoint, and the success-only control.
            </p>
          </Link>
          <Link className="card" href="/falsifications" style={{ textDecoration: "none", color: "inherit" }}>
            <h3>Read the four falsifications →</h3>
            <p className="small" style={{ margin: 0 }}>
              Objective definition, residual magnitude, success gate, λ — each with the
              acceptance rule and the number that rejected it.
            </p>
          </Link>
          <Link className="card" href="/evidence" style={{ textDecoration: "none", color: "inherit" }}>
            <h3>Inspect the numbers →</h3>
            <p className="small" style={{ margin: 0 }}>
              Paired 95% bootstrap CIs, per-seed success, checkpoint trajectories and the
              noise band that any claimed effect must exceed.
            </p>
          </Link>
        </div>
      </Section>

      <Section title="What this is not">
        <div className="two-col">
          <div>
            <p>
              It is not a paper claiming a Pareto front, and it is not a claim that the
              method cannot work. The negative result is scoped to what was actually
              run: <b>8 environments × 24 steps = 192 transitions per update</b>, on a
              7.6 GB CPU-only machine, with three critic heads. The one configuration
              whose success survives is the one that weights only the success objective.
              That is consistent with a data/optimisation bottleneck, not with a broken
              objective definition — but it is not proof.
            </p>
            <p>
              The honest next steps are a staged curriculum (train the success head
              first, then unfreeze energy and smoothness) or GPU-scale training from
              scratch. Neither is claimed here.
            </p>
          </div>
          <Callout tone="blocked" label="Scale caveat" title="CPU budget, not a GPU result">
            <p>
              Every trained policy on this site used 8 parallel environments and 24
              steps per update. A GPU run with 1,024–2,048 environments is a different
              experiment; nothing here rules it out. Conversely, no result here
              generalises to that scale.
            </p>
          </Callout>
        </div>
      </Section>
    </>
  );
}
