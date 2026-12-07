"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Overview" },
  { href: "/task", label: "The task" },
  { href: "/falsifications", label: "Findings" },
  { href: "/evidence", label: "Evidence" },
  { href: "/pipeline", label: "Method" },
  { href: "/timeline", label: "Research record" },
  { href: "/gallery", label: "Rollouts" },
  { href: "/glossary", label: "Glossary" },
];

export default function Nav() {
  const pathname = (usePathname() || "/").replace(/\/+$/, "") || "/";

  return (
    <nav className="top-nav" aria-label="Sections">
      {LINKS.map((link) => {
        const active =
          link.href === "/" ? pathname === "/" : pathname === link.href || pathname.startsWith(`${link.href}/`);
        return (
          <Link
            key={link.href}
            href={link.href}
            aria-current={active ? "page" : undefined}
          >
            {link.label}
          </Link>
        );
      })}
    </nav>
  );
}
