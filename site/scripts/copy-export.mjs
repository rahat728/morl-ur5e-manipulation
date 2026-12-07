/**
 * Copy the static export into `docs/site/` so the built site is committed and
 * survives `/tmp` cleanups. Run from `site/` after `npm run build`.
 */
import { cpSync, existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const source = resolve(here, "..", "out");
const target = resolve(here, "..", "..", "docs", "site");

if (!existsSync(source)) {
  console.error(`No static export at ${source}. Run \`npm run build\` first.`);
  process.exit(1);
}

rmSync(target, { recursive: true, force: true });
mkdirSync(target, { recursive: true });
cpSync(source, target, { recursive: true });

// GitHub Pages should serve the folder verbatim; skip Jekyll processing.
writeFileSync(join(target, ".nojekyll"), "");

const pages = readdirSync(target).filter((name) => !name.startsWith("."));
console.log(`Copied ${pages.length} entries to ${target}`);
