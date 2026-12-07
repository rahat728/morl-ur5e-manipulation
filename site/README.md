# Companion site

A static, data-driven record of the UR5e multi-objective reaching experiments.
It answers two questions: **what has been done** (timeline, falsifications,
evidence tables) and **how it is done** (task, pipeline, rollouts).

The deployed copy is `https://rahat728.github.io/morl-ur5e-manipulation/`, built
and deployed by CI on every push. There is **no committed build**: `site/out` is
a local artifact and `docs/site/` no longer exists, so the published site can
never disagree with the source.

## Layout

```
site/
  app/                 Next.js app router pages (one folder per section)
  components/          Nav, Footer, Figure/Stat/Callout primitives
  lib/data.ts          typed access to the generated JSON + asset/base-path helper
  data/site-data.json  GENERATED: every number used on the site
  data/train-diagnostics.json  GENERATED: per-iteration critic explained variance
  public/figures/      GENERATED: matplotlib figures
  public/media/        GENERATED: rollouts copied from docs/visuals
  scripts/build_data.py   reads the evaluation logs, writes data + figures
  scripts/extract_train_diagnostics.py  parses train stdout logs -> diagnostics JSON
```

## Regenerate data and figures

From the repository root:

```bash
python3 site/scripts/build_data.py
```

System Python with `numpy`, `matplotlib` and `Pillow` is enough; no simulator,
no mjlab, no GPU. The script reads
`/home/rahat/log/rsl_rl/ur5e_eval/**/*.json` (override with the constant at the
top of the file if the log root moves), computes the paired percentile
bootstrap intervals (2,000 resamples, seed 0, matching
`sim/ur5e_mjlab/analyze_bc_baselines.py`), renders the figures, copies the four
rollout clips and writes `site/data/site-data.json`.

Critic explained variance is not in the evaluator JSONs, so one extra step parses
the trainer's stdout logs. It is only needed when a new training run is added:

```bash
python3 site/scripts/extract_train_diagnostics.py   # -> site/data/train-diagnostics.json
python3 site/scripts/build_data.py                  # merges it into site-data.json
```

The generated files are **committed** on purpose: CI has no access to the
experiment logs, so it builds from `data/`, `public/figures/` and
`public/media/`. Rerun the generator and commit the diff whenever new
evaluations land.

## Build and preview locally

```bash
cd site
npm install
npm run build          # static export -> site/out
python3 -m http.server 8082 --directory out
```

Then open <http://127.0.0.1:8082/>. `npm run dev` also works for live editing.
The local build uses an empty base path, so it serves from the root.

## Deployment

`.github/workflows/pages.yml` rebuilds the export on every push that touches
`site/` or `docs/visuals/` and deploys it with GitHub Pages. Pages must be set to
**GitHub Actions** as the source (it is, once the workflow has run).

A project page is served from `/<repository>/`, not `/`, so the CI build sets
`NEXT_BASE_PATH=/<repository>`; `next.config.mjs` feeds that into
`basePath`/`assetPrefix`, and `lib/data.ts:asset()` prefixes raw `<img>`/`<video>`
URLs. The local build intentionally uses an empty base path so it works at the
server root. The two builds have identical content, only different URL prefixes.

## Editing rules

- **This site is a rendering, not a source of truth.** It presents `docs/STATE.md` (current
  state), `docs/RECORD.md` (the record) and `docs/FALSIFIED.md` (rejected hypotheses). If a claim
  is not in one of those files, it does not belong on the site.
- **Numbers come from `site-data.json`.** Do not type a success rate, mean or
  interval into a page. Add it to the generator instead.
- **Prose can be authored.** Dates, hypotheses, commands and interpretations are
  written in the page files; they are the part a human has to curate.
- **Keep the negative results.** The record's value is that every rejected
  hypothesis stays visible with its acceptance rule.
- New section: add `app/<name>/page.tsx` and one entry in `components/Nav.tsx`.

## Media

`public/media/v3-gate/` is copied from `docs/visuals/2026-12-07-v3-gate/`
(4 policies × MP4 + zoom + five frames, contact sheet, error trace, trajectory).
The single-target rollouts are illustrative; the 64/128-episode distributions in
`public/figures/` are the evidence.
