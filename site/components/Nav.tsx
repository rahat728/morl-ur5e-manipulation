"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Overview" },
  { href: "/task", label: "Task" },
  { href: "/pipeline", label: "How it works" },
  { href: "/timeline", label: "Timeline" },
  { href: "/falsifications", label: "Falsifications" },
  { href: "/gallery", label: "Gallery" },
  { href: "/evidence", label: "Evidence" },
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
