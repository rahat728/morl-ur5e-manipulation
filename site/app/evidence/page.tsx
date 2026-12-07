import { Callout, Figure, PageHead, Section } from "../../components/ui";
import {
  ciPct,
  cm,
  findSet,
  minus,
  pct,
  signed,
  site,
  type CI,
} from "../../lib/data";
import type { Metadata } from "next";

const PICK: Record<string, number> = {
  "v1-interior-s42": 50,
  "v1-interior-s43": 50,
  "v1-interior-s44": 50,
  "v1-control-s42": 199,
  "rad006-s42": 50,
  "v3-interior-s42": 50,
  "v3-control-s42": 150,
};

function MeanCI({ c, digits = 2 }: { c: CI; digits?: number }) {
  return (
    <>
      {c.mean.toFixed(digits)}
      <br />
      <span className="small">
        [{c.lo.toFixed(digits)}, {c.hi.toFixed(digits)}]
      </span>
    </>
  );
}

export const metadata: Metadata = {
  title: "Evidence",
  description:
    "Paired held-out results, bootstrap intervals, per-seed success, checkpoint trajectories and critic explained variance.",
};

export default function EvidencePage() {
  const iterations = [50, 100, 150, 199];

  return (
    <>
      <PageHead
        kicker="The measurements"
        title="Every table behind the claims, with the interval attached."
        lead={
          <>
            All rows come from paired evaluations on held-out seeds 50–57 (16
            environments each, 128 episodes per policy) unless the row says otherwise.
            Intervals are percentile bootstrap over paired episodes, 2,000 resamples.
            Training seeds are 42, 43 and 44; the evaluation seeds are never used for
            selection.
          </>
        }
      />

      <Callout tone="blocked" label="Scope" title="One trained policy, many episode pairs">
        <p>
          The v3 gated rows — including the headline paired deltas — come from a single
          training seed (42). The 128 episodes are eight evaluation seeds × 16
          environments rolled on identical targets, so the intervals measure
          episode-to-episode variability, not variation between independently trained
          policies. The earlier v1 interior point was replicated on training seeds
          42–44, and its signs flip across them. Treat the v3 intervals as conditional
          on this one trained policy.
        </p>
      </Callout>

      <Section
        title="Held-out results"
        intro="Success is the fraction of episodes ending inside the 5 cm gate. Energy and smoothness are episode sums; less negative is better."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>policy</th>
                <th>n</th>
                <th>success [95% CI]</th>
                <th>final error</th>
                <th>R_energy [95% CI]</th>
                <th>R_smooth [95% CI]</th>
              </tr>
            </thead>
            <tbody>
              {site.sets.map((s) => (
                <tr key={s.id}>
                  <td>
                    {s.label}
                    <br />
                    <span className="small mono">{s.key}</span>
                  </td>
                  <td className="num">{s.n}</td>
                  <td className="num">{ciPct(s.success_ci)}</td>
                  <td className="num">{cm(s.final_error_mean)}</td>
                  <td className="num">
                    <MeanCI c={s.returns.energy} />
                  </td>
                  <td className="num">
                    <MeanCI c={s.returns.smooth} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="table-note">
          <b>Why some rows have different n.</b> The 128-episode sets are the final
          held-out claims. The v1 seed 43/44 rows exist because the interior point was
          replicated across training seeds; the noise row is the control that defines
          the noise band. The gate-penalty rows use the same targets as their ungated
          counterparts.
        </p>
      </Section>

      <Section
        title="Paired deltas"
        intro="Each row subtracts two policies rolled on the identical (seed, environment) cells, so the target set cancels."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>contrast</th>
                <th>n</th>
                <th>Δsuccess</th>
                <th>ΔR_energy</th>
                <th>ΔR_smooth</th>
              </tr>
            </thead>
            <tbody>
              {site.deltas.map((d) => (
                <tr key={d.label}>
                  <td>{d.label}</td>
                  <td className="num">{d.n}</td>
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
          <b>Noise band.</b> Jittering the oracle with {site.noise_band.std_rad} rad of
          action noise — the size of the learned residual drift — costs{" "}
          {site.noise_band.energy} energy and {site.noise_band.smooth} smoothness points.
          Differences inside that band are not interpreted as an effect. The interior
          point’s smoothness change (−7.1) is inside it; the control’s is not, and the
          control is the worse one.
        </p>
      </Section>

      <div className="grid two" style={{ marginTop: 26 }}>
        <Figure
          src="figures/final_error_strip.png"
          alt="Per-episode final error strip plot for oracle, interior, control and noise control"
          caption={
            <>
              <b>Every episode behind the success numbers.</b> Each dot is one paired
              episode; green is inside the gate, red outside; the bar is the mean.
            </>
          }
          source="128 episodes per condition"
        />
        <Figure
          src="figures/paired_deltas.png"
          alt="Forest plots of paired deltas with bootstrap confidence intervals"
          caption={
            <>
              <b>Deltas with intervals.</b> The grey bands are the noise band for energy
              and smoothness; success has no grey band because 0.02 is the practical
              tolerance, not a measurement noise.
            </>
          }
        />
      </div>

      <Section
        title="Checkpoint trajectories"
        intro="Confirms the selection rule was applied to checkpoints, not to the final state. Values are validation success on seeds 42–45 (64 episodes)."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>run</th>
                {iterations.map((i) => (
                  <th key={i} className="num">
                    iter {i}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {site.curves.map((curve) => (
                <tr key={curve.id}>
                  <td>
                    {curve.label}
                    <br />
                    <span className="small">
                      rule picks {PICK[curve.id] ?? "—"}
                    </span>
                  </td>
                  {iterations.map((i) => {
                    const point = curve.points.find((p) => p.iteration === i);
                    const isPick = PICK[curve.id] === i;
                    return (
                      <td
                        key={i}
                        className={`num${isPick ? " is-pick" : ""}`}
                      >
                        {point ? (
                          <>
                            {pct(point.success, 0)}
                            {isPick ? " ★" : ""}
                          </>
                        ) : (
                          <span className="small">—</span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="table-note">
          <b>Reading the table.</b> The interior-λ runs are selected at iteration 50
          because they are at 100% there; every one of them is already collapsing at 100.
          The success-only control dips first and recovers to 100% at 150. RAD 0.006
          stays at 100% because it never moves.
        </p>
        <div style={{ marginTop: 20 }}>
          <Figure
            src="figures/success_vs_iteration.png"
            alt="Line plot of validation success against iteration for all training runs"
            caption={
              <>
                <b>The same table as a plot.</b> The dashed line is the 90% selection
                threshold. Seed 44’s interior run was only evaluated at 50 and 100; the
                missing points are not zero.
              </>
            }
          />
        </div>
      </Section>

      <Section
        title="The critic, per checkpoint"
        intro="Validation success says what the policy did; explained variance says whether the critic could predict it. This is the quantity the pre-registered rule required to exceed 0.3."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>run</th>
                {site.diagnostics.checkpoints.map((i) => (
                  <th key={i} className="num">
                    iter {i}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["interior_gated", site.diagnostics.ev_success.interior_gated],
                  ["control_gated", site.diagnostics.ev_success.control_gated],
                  ["interior_ungated", site.diagnostics.ev_success.interior_ungated],
                  ["ungated_comparator", site.diagnostics.ev_success.ungated_comparator],
                ] as const
              ).map(([id, run]) => (
                <tr key={id}>
                  <td>{run.label}</td>
                  {site.diagnostics.checkpoints.map((i) => {
                    const value = run.per_checkpoint[String(i)];
                    return (
                      <td key={i} className="num">
                        {value === null || value === undefined
                          ? "—"
                          : value < 0
                            ? minus(value, 3)
                            : `+${value.toFixed(3)}`}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="table-note">
          <b>Reading it.</b> Zero means the critic is no better than predicting the mean;
          negative means worse. The gate (v3) lifts the interior point from{" "}
          {minus(site.diagnostics.ev_success.interior_ungated.final, 3)} to{" "}
          {minus(site.diagnostics.ev_success.interior_gated.final, 3)} at iteration 199 —
          inside the run-to-run variation, not a fixed critic. The control briefly turns
          positive at iteration 100 (+0.026) and falls back to{" "}
          {minus(site.diagnostics.ev_success.control_gated.final, 3)}, which is why its
          recovery in the success column is an oscillation, not a learned signal.
        </p>
      </Section>

      <Section
        title="Seed-level view"
        intro="Sixteen episodes per evaluation seed. A policy that succeeds by averaging over easy targets would show a few weak seeds; these differences are small but visible."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>policy</th>
                {findSet("oracle").per_seed.map((s) => (
                  <th key={s.seed} className="num">
                    seed {s.seed}
                  </th>
                ))}
                <th className="num">total</th>
              </tr>
            </thead>
            <tbody>
              {["oracle", "interior50", "control150"].map((id) => {
                const s = findSet(id);
                let ok = 0;
                let total = 0;
                return (
                  <tr key={id}>
                    <td>{s.short}</td>
                    {s.per_seed.map((seed) => {
                      const wins = Math.round(seed.success * seed.n);
                      ok += wins;
                      total += seed.n;
                      return (
                        <td key={seed.seed} className="num">
                          {wins}/{seed.n}
                        </td>
                      );
                    })}
                    <td className="num">
                      <b>
                        {ok}/{total}
                      </b>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="table-note">
          <b>Unit of analysis.</b> A training seed is the independent replicate. Within
          a seed, evaluation episodes are paired across policies; the bootstrap
          resamples those pairs, not individual steps. Eight seeds × sixteen
          environments is 128 episodes, not 128 independent training runs.
        </p>
      </Section>

      <Section
        title="The gate wiring check"
        intro="Recorded before the learning result: the intervention has to be active and comparable before a null result means anything."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>quantity</th>
                <th>ungated</th>
                <th>gated</th>
                <th>difference per episode</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>oracle, mean R_success over {site.gate_check.n_oracle} episodes</td>
                <td className="num">{site.gate_check.oracle_ungated.toFixed(2)}</td>
                <td className="num">{site.gate_check.oracle_gated.toFixed(2)}</td>
                <td className="num">
                  {signed(site.gate_check.oracle_delta_per_episode, 4)}
                </td>
              </tr>
              <tr>
                <td>
                  interior λ m100, mean R_success over {site.gate_check.n_interior}{" "}
                  episodes
                </td>
                <td className="num">{site.gate_check.interior_ungated.toFixed(2)}</td>
                <td className="num">{site.gate_check.interior_gated.toFixed(2)}</td>
                <td className="num">
                  {signed(site.gate_check.interior_delta_per_episode, 2)}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="table-note">
          A policy that ends outside the gate loses {Math.abs(site.gate_check.interior_delta_per_episode).toFixed(2)}{" "}
          of a possible 50; the oracle loses {Math.abs(site.gate_check.oracle_delta_per_episode).toFixed(4)}.
          The penalty acts on the intended terminal window without changing the
          comparison.
        </p>
      </Section>

      <Section title="Figures and provenance">
        <div className="grid two">
          <Figure
            src="figures/objective_plane.png"
            alt="Energy versus smoothness scatter with a noise-band rectangle around the oracle"
            caption={
              <>
                <b>Objective plane.</b> A front would need points spread outside the grey
                noise rectangle in a preference-consistent direction. They do not.
              </>
            }
          />
          <div className="card flat">
            <h3>Where the numbers come from</h3>
            <dl className="kv">
              <dt>Evaluations</dt>
              <dd className="mono small">{site.meta.eval_root}</dd>
              <dt>Media</dt>
              <dd className="mono small">{site.meta.visuals_root}</dd>
              <dt>Generator</dt>
              <dd>
                <code>site/scripts/build_data.py</code>
              </dd>
              <dt>Bootstrap</dt>
              <dd>
                {site.meta.bootstrap} resamples, seed {site.meta.bootstrap_seed},
                percentile 2.5–97.5
              </dd>
              <dt>Generated</dt>
              <dd>{site.meta.generated_at}</dd>
              <dt>Commit</dt>
              <dd className="mono">{site.meta.commit}</dd>
            </dl>
            <p className="small" style={{ marginTop: 12, marginBottom: 0 }}>
              Regenerate with <code>python3 site/scripts/build_data.py</code>, then{" "}
              <code>cd site &amp;&amp; npm run build</code>.
            </p>
          </div>
        </div>
      </Section>
    </>
  );
}
