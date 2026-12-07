import type { Metadata } from "next";
import type { ReactNode } from "react";

import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { site } from "../lib/data";
import "./globals.css";

export const metadata: Metadata = {
  title: {
    default: "UR5e multi-objective reaching · experiment record",
    template: "%s · UR5e MORL record",
  },
  description:
    "A visual, data-driven record of state-based multi-objective reinforcement learning on a UR5e: the reaching benchmark, the training pipeline, and a register of nine rejected hypotheses.",
  authors: [
    {
      name: "Rahat",
      url: "mailto:rahat728@gmail.com",
    },
  ],
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="site-header">
          <div className="header-inner">
            <a className="brand" href={`${process.env.NEXT_PUBLIC_BASE_PATH || ""}/`}>
              <span className="brand-mark">UR5e · MORL</span>
              <span className="brand-sub">experiment record</span>
            </a>
            <Nav />
            <span className="provenance">
              {site.meta.commit} · {site.meta.generated_at}
            </span>
          </div>
        </header>
        <main>{children}</main>
        <Footer />
      </body>
    </html>
  );
}
