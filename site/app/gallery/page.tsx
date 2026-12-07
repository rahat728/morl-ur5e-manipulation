import Link from "next/link";

import { Callout, Figure, PageHead, Pill, Section, VideoFigure } from "../../components/ui";
import { cm, site } from "../../lib/data";
import type { Metadata } from "next";

const META: Record<string, { title: string; note: string }> = {
  oracle: {
    title: "IK oracle, behaviour-cloned",
    note: "The success reference. Scripted IK solved the geometry; BC copies it. Not an energy or smoothness baseline — it was never trained for either.",
  },
  interior_lambda_iter50: {
    title: "Interior λ at iteration 50 — selected",
    note: "λ = (0.6, 0.25, 0.15), RAD 0.5, gate penalty. This is the checkpoint the pre-registered rule selects; by iteration 100 it has collapsed.",
  },
  interior_lambda_iter100: {
    title: "Interior λ at iteration 100 — collapsed",
    note: "The same run 50 iterations later. Validation success is 21.9%; the arm settles outside the 5 cm gate. This is the failure the whole record is about.",
  },
  control_1_0_0_iter150: {
    title: "λ = (1, 0, 0) at iteration 150 — selected",
    note: "Success-only control. It reaches the target, but that is not evidence for λ: it saves no more energy than the interior point and is less smooth.",
  },
};

export const metadata: Metadata = {
  title: "Gallery",
  description:
    "Four policies on the same 10-second episode, with zoomed final frames and tool-tip trajectories.",
};

export default function GalleryPage() {
  return (
    <>
      <PageHead
        kicker="The controller behaviour"
        title="The same target, four policies, one 5 cm gate."
        lead={
          <>
            Each row is one full 10-second episode on the identical target (seed 42),
            with the final frame cropped and enlarged so the gap to the target is
            visible. The videos are illustrative; the statistical evidence is the
            per-episode distribution on the <Link href="/evidence">evidence page</Link>.
          </>
        }
      />

      <Section
        title="Rollouts"
        intro="The numeric label under each clip is that single episode’s final error, not the policy average."
      >
        <div className="grid two">
          {site.policies.map((policy) => {
            const meta = META[policy.id] ?? { title: policy.label, note: "" };
            return (
              <div className="card" key={policy.id}>
                <div className="card-head">
                  <h3 style={{ margin: 0 }}>{meta.title}</h3>
                  <Pill tone={policy.success ? "pass" : "fail"}>
                    {policy.success ? "inside gate" : "outside gate"}
                  </Pill>
                </div>
                <p className="small">{meta.note}</p>
                <VideoFigure
                  src={policy.video}
                  poster={policy.zoom}
                  caption={
                    <>
                      Final error <b>{cm(policy.final_error)}</b>, best{" "}
                      {cm(policy.min_error)} in this episode. The zoom is the last frame
                      cropped and enlarged 3×.
                    </>
                  }
                />
                <div style={{ marginTop: 12 }}>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={`${process.env.NEXT_PUBLIC_BASE_PATH || ""}/${policy.zoom}`}
                    alt={`Final frame, zoomed, for ${meta.title}`}
                    style={{
                      width: "100%",
                      border: "1px solid var(--line)",
                      borderRadius: 8,
                      display: "block",
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </Section>

      <Section
        title="The reach as a sequence"
        intro="Five timestamps per policy, rendered at 320×240. The arm is the dark object; the target is the green sphere."
      >
        <Figure
          src="media/v3-gate/contact_sheet.png"
          alt="Contact sheet: four policy rows, five timestamps each, labelled with final error"
          caption={
            <>
              <b>0, 2.5, 5, 7.5 and 10 seconds.</b> The oracle and the selected interior
              point settle on the target. The collapsed checkpoint stops short/offset.
              The success-only control is the most accurate in this episode.
            </>
          }
          source="visualize_policies.py, seed 42, cap 0.3 rad/s"
        />
      </Section>

      <Section title="Distance over time and the tool-tip path">
        <div className="grid two">
          <Figure
            src="media/v3-gate/error_vs_time.png"
            alt="Position error in centimetres over the episode for all four policies, with the 5 cm gate line"
            caption={
              <>
                <b>Error versus time.</b> The dashed red line is the 5 cm gate. The
                collapsed checkpoint flattens just above it; the others finish well
                inside.
              </>
            }
          />
          <Figure
            src="media/v3-gate/trajectory_2d.png"
            alt="Tool-tip paths in the x-z and x-y planes for all four policies"
            caption={
              <>
                <b>Tool-tip path.</b> Two projections of the same trajectories, target
                as a red star. All policies take different routes; the gate only judges
                where they stop.
              </>
            }
          />
        </div>
      </Section>

      <Section title="Read this before drawing conclusions from one clip">
        <Callout tone="blocked" label="Scope" title="Illustration, not evidence">
          <p>
            These four episodes share one target. A single rollout can make a policy look
            better or worse than it is. The claims on this site use 64-episode validation
            slices and 128-episode paired held-out sets, with bootstrap intervals; that is
            where the samples live. Here, the point is that you can see the failure mode —
            an arm that stops short — rather than infer it from a table.
          </p>
          <p className="small" style={{ marginBottom: 0 }}>
            The renderer runs on CPU at 320×240; the zoom crop exists for that reason.{" "}
            <Link href="/evidence">Held-out distributions →</Link>
          </p>
        </Callout>
      </Section>
    </>
  );
}
