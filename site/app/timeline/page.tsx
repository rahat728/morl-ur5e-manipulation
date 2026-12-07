import Link from "next/link";

import { PageHead, Pill, Section } from "../../components/ui";
import { curveSuccess, minus, pct, site } from "../../lib/data";
import type { Metadata } from "next";

const README = "https://github.com/rahat728/morl-ur5e-manipulation/blob/main/README.md";

type Item = {
  title: string;
  body: string;
  verdict: "pass" | "fail" | "blocked" | "neutral";
  verdictLabel: string;
  section?: string;
};

type Day = { date: string; note: string; items: Item[] };

const DAYS: Day[] = [
  {
    date: "2026-12-02",
    note: "Benchmark and infrastructure",
    items: [
      {
        title: "Tighten the success gate and rate-limit the joint target",
        body:
          "Success became “within 5 cm on the final step” and the processed joint target was limited to 0.6 rad/s. The deployment baseline then reported 96.25% success, 1.9 cm mean error, zero collisions — including the 3 of 80 far targets that time out. Honest misses were kept in the report.",
        verdict: "pass",
        verdictLabel: "adopted",
      },
      {
        title: "Preference conditioning and fixed-preference evaluation",
        body:
          "λ is appended to the observation, the actor input is verified to receive it, and an evaluator was built that rolls a checkpoint at fixed λ. PCGrad and per-head explained-variance logging were wired here; PCGrad stayed off the main path.",
        verdict: "pass",
        verdictLabel: "infrastructure",
        section: "§27.1–27.9",
      },
      {
        title: "MORL-baselines install path verified",
        body:
          "CAPQL and PGMORL were made importable on this machine, but neither was run: the CPU throughput budget did not justify a second training stack before the main method was stabilised.",
        verdict: "neutral",
        verdictLabel: "deferred",
        section: "§27.8",
      },
    ],
  },
  {
    date: "2026-12-03",
    note: "First objectives, first collapse",
    items: [
      {
        title: "E1 objectives: energy and smoothness, attempt one",
        body:
          "A first energy/smoothness pair was trained at the three vertices and in the interior. Adaptive KL was identified as a collapse cause and replaced by a fixed schedule, learning rate 1e-5 and a frozen action std. The objective diagnostics later showed E1 smoothness was dominated by the starting pose — 99.8% of the score came from step 0 — so every E1 conclusion was discarded.",
        verdict: "fail",
        verdictLabel: "later invalidated",
        section: "§27.12–27.13",
      },
      {
        title: "BC speed sweep and capped baseline",
        body:
          "Under the 0.6 rad/s cap, BC keeps 96.25% success at 1.9 cm; the sweep located the speed/accuracy plateau. This is the deployment reference, not the experimental one.",
        verdict: "pass",
        verdictLabel: "baseline",
        section: "§27.7, §27.14",
      },
      {
        title: "128-episode IK-oracle BC baselines under E1",
        body:
          "The first full-size held-out evaluation of the oracle and its BC copy. The infrastructure — paired episodes, JSON rows, bootstrap analysis — is the part that survived the objective redesign.",
        verdict: "neutral",
        verdictLabel: "superseded by E2",
        section: "§27.14",
      },
    ],
  },
  {
    date: "2026-12-04",
    note: "The objective fix that everything after depends on",
    items: [
      {
        title: "E2: per-joint torque energy and measured-acceleration smoothness",
        body:
          "Energy became −Σ(F_j/F_max,j)² with per-joint limits (150,150,150,28,28,28) N·m; smoothness became −||q̈||²/100 from measured joint acceleration. E1's smoothness was a proxy for “stay near the home pose”, not motion quality. All E1-based claims were dropped, including a promising interior point.",
        verdict: "pass",
        verdictLabel: "adopted",
        section: "§27.15",
      },
      {
        title: "E2 oracle and BC baselines on 128 held-out episodes",
        body:
          "Oracle: 98.4% success, 2.0 cm, R_energy −267.2, R_smooth −234.9. These are the reference numbers used everywhere on this site, including the plural “oracle” in every comparison table.",
        verdict: "pass",
        verdictLabel: "reference",
        section: "§27.15",
      },
      {
        title: "Stability controls: residual actor, critic warm-up, noise, selection",
        body:
          "The bounded residual and 20 critic-warm-up iterations were added after direct fine-tuning destroyed the reach. A seeded action-noise control (0.00489 rad) produced the noise band, a checkpoint round-trip test verified reloading, and select_checkpoint.py made the selection rule executable.",
        verdict: "pass",
        verdictLabel: "controls",
        section: "§27.16–27.19",
      },
    ],
  },
  {
    date: "2026-12-05",
    note: "Interior λ, replication, and three falsifications",
    items: [
      {
        title: "First stabilised interior-λ run under E2",
        body:
          `λ = (0.6, 0.25, 0.15), RAD 0.5, seed 42: ${pct(curveSuccess("v1-interior-s42", 50), 1)} validation success at iteration 50, then ${pct(curveSuccess("v1-interior-s42", 100), 0)} at iteration 100. The selection rule therefore picks a checkpoint that is already on the edge of a collapse.`,
        verdict: "fail",
        verdictLabel: "unstable",
        section: "§27.16",
      },
      {
        title: "Replication across training seeds 42–44",
        body:
          "All three seeds select iteration 50 and all three collapse by iteration 100; the sign of the energy change flips across seeds. The interior point is not a reproducible trade-off, so the planned λ-grid replication was cancelled.",
        verdict: "fail",
        verdictLabel: "not replicated",
        section: "§27.17",
      },
      {
        title: "Success-only control λ = (1, 0, 0)",
        body:
          "The control is more stable, but on held-out episodes it is statistically indistinguishable from the interior point on energy (+0.55, 95% CI includes 0) and worse on smoothness (−11.6). A preference that ignores energy cannot match the one that asks for it and still be evidence that λ works.",
        verdict: "fail",
        verdictLabel: "λ not ordering",
        section: "§27.18",
      },
      {
        title: "Measure the residual shift, then shrink it",
        body:
          "Measured correction drift was 0.00489 rad between iterations 50 and 100 — roughly one rate-limited step — so RAD = 0.5 was latent risk, not the direct cause. RAD = 0.006 removed the collapse and the learning: the selected policy differed from the oracle by +0.26 energy and −0.14 smoothness.",
        verdict: "fail",
        verdictLabel: "falsified",
        section: "§27.19–27.20",
      },
    ],
  },
  {
    date: "2026-12-07",
    note: "Gate-aligned reward, pre-registration, and the decision to stop",
    items: [
      {
        title: "Terminal success-gate penalty, pre-registered",
        body:
          "A 0.5 penalty per step outside 5 cm over the last 2 s aligns the dense reward with the evaluation gate. D1 asked whether this stops the collapse and fixes the success critic; D2 asked whether λ then moves the objectives beyond the noise band. Both rules were written before the run.",
        verdict: "neutral",
        verdictLabel: "pre-registered",
        section: "§27.21",
      },
      {
        title: "v3 pilot: D1 and D2 both rejected",
        body:
          `The gate is wired correctly (oracle loses ${Math.abs(site.gate_check.oracle_delta_per_episode).toFixed(4)} per episode; an out-of-gate policy loses ${Math.abs(site.gate_check.interior_delta_per_episode).toFixed(2)}), but the interior-λ collapse is unchanged (${curveSuccess("v3-interior-s42", 50).toFixed(3)} → ${curveSuccess("v3-interior-s42", 100).toFixed(3)}) and the success critic still ends at ${minus(site.diagnostics.ev_success.interior_gated.final, 3)} versus ${minus(site.diagnostics.ev_success.ungated_comparator.final, 3)} ungated. Per the pre-registered rule, CPU residual fine-tuning stops.`,
        verdict: "fail",
        verdictLabel: "negative result",
        section: "§27.22",
      },
      {
        title: "Visual and statistical evidence, and this site",
        body:
          "Rollouts, zoomed final frames, per-episode error strips and checkpoint trajectories were collected so the claims can be inspected without reading logs. This site is that record, generated from the same JSON rows.",
        verdict: "pass",
        verdictLabel: "published",
      },
    ],
  },
];

export const metadata: Metadata = {
  title: "Timeline",
  description:
    "Every experiment in order, including the three points where the evidence changed the plan.",
};

export default function TimelinePage() {
  return (
    <>
      <PageHead
        kicker="The research chronology"
        title="Five days, sixteen interventions, and the order in which the evidence changed the plan."
        lead={
          <>
            Each card is one intervention with the number that decided it. Experiments
            are listed by the date they were run, not by whether they worked. Sections
            refer to the repository’s experiment record, which keeps the full command
            lines, logs and caveats.

            <br />
            The dates below cover the experimental phase only (2–7 December 2026), not
            the whole project: the plan spans four months and this is its first
            measured stretch.
          </>
        }
      />

      <Section
        title="Chronological record"
        intro="The plan changed three times: after E1 was invalidated, after the interior-λ replication, and after the gate pilot."
      >
        <div className="timeline">
          {DAYS.map((day) => (
            <div className="timeline-day" key={day.date}>
              <div className="timeline-date">
                {day.date} · {day.note}
              </div>
              <div className="timeline-items">
                {day.items.map((item) => (
                  <article className="timeline-item" key={item.title}>
                    <h3>{item.title}</h3>
                    <p>{item.body}</p>
                    <div className="meta">
                      <Pill tone={item.verdict}>{item.verdictLabel}</Pill>
                      {item.section ? (
                        <a href={README} target="_blank" rel="noreferrer">
                          README {item.section}
                        </a>
                      ) : null}
                    </div>
                  </article>
                ))}
              </div>
            </div>
          ))}
        </div>
      </Section>

      <Section title="Where the plan goes next">
        <div className="grid two">
          <div className="card">
            <h3>Option A · staged curriculum on CPU</h3>
            <p>
              Train the success head alone for N iterations, then unfreeze energy and
              smoothness. It follows directly from the diagnosis (the single-head run is
              the only one that keeps success) and is runnable on this machine. It is
              not pre-registered yet, so it would need a written acceptance rule before
              the first run.
            </p>
          </div>
          <div className="card">
            <h3>Option B · GPU-scale from scratch</h3>
            <p>
              The plan’s primary route: 1,024–2,048 environments, multiple seeds, the
              same objectives and evaluation protocol. It requires different hardware;
              this box has no CUDA device and 192 transitions per update.
            </p>
          </div>
        </div>
        <p className="table-note">
          Either way, the rule is unchanged: no <Link href="/falsifications#front">front
          or hypervolume</Link> until a λ change moves the objectives beyond the noise
          band on at least two training seeds.
        </p>
      </Section>
    </>
  );
}
