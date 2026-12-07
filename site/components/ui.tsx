import type { ReactNode } from "react";

import { asset } from "../lib/data";

export function PageHead({
  kicker,
  title,
  lead,
  children,
}: {
  kicker: string;
  title: string;
  lead: ReactNode;
  children?: ReactNode;
}) {
  return (
    <header className="page-head">
      <div className="kicker">
        <span>{kicker}</span>
      </div>
      <h1>{title}</h1>
      <p className="lead">{lead}</p>
      {children}
    </header>
  );
}

export function Section({
  id,
  title,
  intro,
  children,
}: {
  id?: string;
  title: string;
  intro?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="section" id={id}>
      <h2>{title}</h2>
      {intro ? <p className="section-intro">{intro}</p> : null}
      {children}
    </section>
  );
}

export function Figure({
  src,
  alt,
  caption,
  source,
  maxWidth,
}: {
  src: string;
  alt: string;
  caption: ReactNode;
  source?: string;
  maxWidth?: number;
}) {
  return (
    <figure style={maxWidth ? { maxWidth } : undefined}>
      <div className="figure-frame">
        {/* Plain img keeps the static export dependency-free. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={asset(src)} alt={alt} loading="lazy" />
      </div>
      <figcaption>{caption}</figcaption>
      {source ? <div className="sources">{source}</div> : null}
    </figure>
  );
}

export function VideoFigure({
  src,
  poster,
  caption,
  source,
}: {
  src: string;
  poster?: string;
  caption: ReactNode;
  source?: string;
}) {
  return (
    <figure>
      <div className="figure-frame">
        <video
          controls
          preload="metadata"
          playsInline
          poster={poster ? asset(poster) : undefined}
          src={asset(src)}
        />
      </div>
      <figcaption>{caption}</figcaption>
      {source ? <div className="sources">{source}</div> : null}
    </figure>
  );
}

export function Stat({
  kicker,
  value,
  label,
  sub,
  tone = "neutral",
}: {
  kicker?: string;
  value: ReactNode;
  label: ReactNode;
  sub?: ReactNode;
  tone?: "pass" | "fail" | "blocked" | "neutral";
}) {
  return (
    <div className={`stat ${tone}`}>
      {kicker ? <div className="stat-kicker">{kicker}</div> : null}
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {sub ? <div className="stat-sub">{sub}</div> : null}
    </div>
  );
}

const PILL_ICON: Record<string, string> = {
  pass: "✓",
  fail: "✕",
  blocked: "○",
  neutral: "·",
};

export function Pill({
  tone = "neutral",
  children,
}: {
  tone?: "pass" | "fail" | "blocked" | "neutral";
  children: ReactNode;
}) {
  return (
    <span className={`pill ${tone}`}>
      <span aria-hidden="true" className="pill-icon">
        {PILL_ICON[tone]}
      </span>{" "}
      {children}
    </span>
  );
}

/** Collapsible "go deeper" block: summary stays visible, body opens on demand. */
export function Disclosure({
  summary,
  children,
  open = false,
}: {
  summary: string;
  children: ReactNode;
  open?: boolean;
}) {
  return (
    <details className="disclosure" open={open}>
      <summary>{summary}</summary>
      <div className="disclosure-body">{children}</div>
    </details>
  );
}

export function Callout({
  tone = "neutral",
  label,
  title,
  children,
}: {
  tone?: "pass" | "fail" | "blocked" | "neutral";
  label?: string;
  title?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className={`callout ${tone}`}>
      {label ? <span className="label">{label}</span> : null}
      {title ? <h3>{title}</h3> : null}
      {children}
    </div>
  );
}
