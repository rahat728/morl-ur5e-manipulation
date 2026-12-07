"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Overview" },
  { href: "/task", label: "The task" },
  { href: "/pipeline", label: "How it works" },
  { href: "/falsifications", label: "What failed" },
  { href: "/gallery", label: "Watch it" },
  { href: "/evidence", label: "Evidence" },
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
