import { Figure, PageHead, Pill, Section } from "../../components/ui";
import { cm, site } from "../../lib/data";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "The task",
  description:
    "The UR5e reaching benchmark: 10-second episodes, a 0.3 rad/s joint-target cap, a final-step 5 cm success gate, and three measured objectives.",
};

export default function TaskPage() {
  const t = site.task;

  return (
    <>
      <PageHead
        kicker="The experimental setup"
        title="Reach a randomly placed target, and still be there at the end."
        lead={
          <>
            A UR5e arm has to move its tool tip to a target sampled in a 3D workspace.
            The episode is {t.episode_length_s} s long, control runs at{" "}
            {1 / t.step_dt} Hz, and success is judged on the final position — not on
            having passed through the goal at some earlier moment.
          </>
        }
      />

      <Section
        title="The setup"
        intro="Everything below is fixed for every experiment on this site; only the policy and the preference vector change."
      >
        <div className="two-col">
          <div>
            <dl className="kv">
              <dt>Robot</dt>
              <dd>UR5e, 6 joints, tool-tip site as the end effector</dd>
              <dt>Control rate</dt>
              <dd>
                50 Hz ({t.step_dt} s per step), {t.steps} steps per episode
              </dd>
              <dt>Action</dt>
              <dd>{t.action_dim} joint position targets per step</dd>
              <dt>Rate limit</dt>
              <dd>
                {t.cap_rad_s} rad/s on the processed joint target → at most{" "}
                {t.cap_step_rad} rad per step
              </dd>
              <dt>Observation</dt>
              <dd>
                {t.obs_dim} values: joint state, tool-tip pose, target-relative
                position, previous action
              </dd>
              <dt>Target</dt>
              <dd>sampled once per episode in the reachable workspace box</dd>
              <dt>Success gate</dt>
              <dd>
                final error &lt; {t.success_gate_m * 100} cm, evaluated on the last step
              </dd>
            </dl>
            <p className="small" style={{ marginTop: 16 }}>
              Deployment demos and behaviour cloning use a 0.6 rad/s cap; every
              experiment compared on this site uses 0.3 rad/s so that the oracle,
              the residual policy and the controls share one actuation budget.
            </p>
          </div>
          <Figure
            src="figures/task_frames.png"
            alt="Two rendered frames of the UR5e: start pose at t=0 and settled pose at t=10 s, with the target circled"
            caption={
              <>
                <b>Start and end of one episode.</b> The green sphere is the target; the
                red ring marks it in the final frame. The gap between the tool tip and
                the target at t = 10 s is the quantity that decides success.
              </>
            }
            source="oracle/frame_000.png and oracle/frame_498.png, seed 42"
          />
        </div>
      </Section>

      <Section
        id="success"
        title="What “success” means"
        intro="The gate exists because an exponential reward can pay well while the arm sails past the goal. Three variants are logged; one is the default."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>mode</th>
                <th>rule</th>
                <th>role</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>
                  <code>final</code> <Pill tone="pass">default</Pill>
                </td>
                <td>error &lt; 5 cm at the last step</td>
                <td>the number in every headline result</td>
              </tr>
              <tr>
                <td>
                  <code>dwell</code>
                </td>
                <td>
                  error &lt; 5 cm for the last {t.dwell_steps} consecutive steps
                </td>
                <td>stability check; same policy, stricter reading</td>
              </tr>
              <tr>
                <td>
                  <code>ever</code>
                </td>
                <td>error &lt; 5 cm at any step</td>
                <td>optimistic reference only; counts fly-throughs</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="two-col" style={{ marginTop: 22 }}>
          <Figure
            src="figures/success_kernel.png"
            alt="Per-step success reward versus distance to target, showing 0.88 at 5 cm and 0.98 at 2 cm"
            caption={
              <>
                <b>Why the gate exists.</b> The dense success kernel is almost flat near
                the goal: it pays <b>0.88 per step at 5 cm</b> and 0.98 at 2 cm. A policy
                can trade centimetres of terminal accuracy for a smoother or cheaper
                motion and lose almost nothing per step — unless the evaluation gate is
                made expensive.
              </>
            }
            source="mdp/rewards.py r_success with std 0.5, std_fine 0.1, distance weight 0.1"
          />
          <div>
            <p>
              The first benchmark used “passed within 5 cm at some point”, which a
              sweeping motion satisfies. The gate was tightened so the arm has to{" "}
              <i>finish</i> near the target, and a joint-target rate limiter was added
              so a policy cannot jump there instantaneously.
            </p>
            <p>
              The dense training reward still paid nearly the same at 2 cm and 5 cm, so
              a later experiment added a <b>terminal gate penalty</b>: during the last
              2 s, every step outside 5 cm costs 0.5 reward units. It is wired
              correctly — the oracle loses 0.006 per episode, while a policy that ends
              out of the gate loses up to 0.76 — but it did not fix the learning (see{" "}
              <a href="/falsifications#f3">F3</a>).
            </p>
          </div>
        </div>
      </Section>

      <Section
        title="The three objectives"
        intro="The policy receives a reward vector, not a scalar. Each component is measured from simulator state; no learned reward model is involved."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>objective</th>
                <th>per-step definition</th>
                <th>scale</th>
                <th>better</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>
                  <b>success</b>
                </td>
                <td>
                  <code>
                    0.5(e^(−d²/0.5²) + e^(−d²/0.1²)) − 0.1d − 0.5·collision
                  </code>
                </td>
                <td className="num">1</td>
                <td>higher</td>
              </tr>
              <tr>
                <td>
                  <b>energy</b>
                </td>
                <td>
                  <code>−Σ_j (F_j / F_max,j)²</code>, limits (150, 150, 150, 28, 28,
                  28) N·m
                </td>
                <td className="num">0.05</td>
                <td>closer to 0</td>
              </tr>
              <tr>
                <td>
                  <b>smooth</b>
                </td>
                <td>
                  <code>−‖q̈‖² / 100</code> from measured joint acceleration
                </td>
                <td className="num">100</td>
                <td>closer to 0</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="table-note">
          <b>Sign convention.</b> Episode totals are sums over {t.steps} steps, so
          R<sub>energy</sub> ≈ −250 means “spent 250 units of effort”. −250 is better
          than −267. A smoothness total of −235 is better than −253. The scales are
          fixed from a measured BC episode and never retuned per run.

          <br />
          <b>Proxies, not physics.</b> <i>Energy</i> here is negative normalised
          squared torque — an effort proxy, not measured electrical or mechanical
          energy. <i>Smooth</i> is negative squared joint acceleration — a trajectory
          smoothness proxy, not the whole of motion quality.
        </p>
      </Section>

      <Section
        title="How the numbers are produced"
        intro="The protocol was fixed before the runs, including checkpoint selection and the unit of analysis."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>stage</th>
                <th>seeds</th>
                <th>episodes</th>
                <th>used for</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>training</td>
                <td className="num">42, 43, 44</td>
                <td className="num">—</td>
                <td>independent replicates; each training seed is one unit</td>
              </tr>
              <tr>
                <td>checkpoint validation</td>
                <td className="num">42–45</td>
                <td className="num">64</td>
                <td>every 50 iterations, to apply the selection rule</td>
              </tr>
              <tr>
                <td>final held-out</td>
                <td className="num">50–57</td>
                <td className="num">128</td>
                <td>one number per policy, never used for selection</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="table-note">
          <b>Selection rule.</b> Take the first checkpoint with validation success ≥
          90%, and stop at the first later checkpoint below 90%. <b>Paired
          comparison.</b> Every policy is rolled on the same (seed, environment) cells,
          so the target set is identical. <b>Intervals.</b> Percentile bootstrap, 2,000
          resamples over paired episodes. <b>Noise band.</b> Injecting 0.00489 rad of
          jitter into the oracle costs {site.noise_band.energy} energy and{" "}
          {site.noise_band.smooth} smoothness points; smaller differences are not
          interpreted as an effect. Oracle mean final error is{" "}
          {cm(site.sets[0].final_error_mean)}.
        </p>
      </Section>
    </>
  );
}
