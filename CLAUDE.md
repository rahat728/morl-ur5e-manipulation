# CLAUDE.md

Instructions for any LLM agent (or human) working in this repo.

## Read order — this is the whole point of the repo layout

1. **`docs/STATE.md`** — current state, blockers, the single next action. Read first, every session.
2. **`docs/INDEX.md`** — routes a question to a file + section. Use it instead of searching.

Then open **only** the target file/section you need.

**Do not read `docs/RECORD.md` front to back.** It is a 1,881-line frozen archive; reading it
costs a full context window and returns almost nothing for the current task. Grep it, or go
through `docs/INDEX.md`.

## Hard rules

- **Never retry a falsified experiment.** Check `docs/FALSIFIED.md` before proposing a run.
  CPU residual finetuning, the λ grid, the gate-aligned success penalty, and `RAD` variants are
  all closed at the scales already tried.
- **No hypervolume / Pareto front exists.** Do not derive ideal/nadir or HV from any existing run,
  and do not describe the anchored CPU vertices as a front.
- **There is no CUDA device in this environment.** Do not propose 2048-env runs as if they can run
  here; they require a GPU the user must provide.
- **Validation selects, held-out reports.** Never select a checkpoint on the episodes that produce
  the claim. The training seed is the unit of analysis; `n=1` is not evidence.
- **Pre-register before running.** Write the claim, the arm, the pass threshold, and the
  consequence of failure into `docs/FALSIFIED.md` (or the record) *before* the run. Negative
  results with a pre-registered criterion are the repo's most valuable asset.
- **Never claim 100% success.** The honest baseline is `0.9625` with 3/80 timeout misses.

## Update protocol

| When | Do |
| --- | --- |
| State changes | **Rewrite** `docs/STATE.md`. Never append. Old detail goes to the record. |
| An experiment fails | Add one row to `docs/FALSIFIED.md` with its pre-registered criterion. |
| You had to grep for something | Add one row to `docs/INDEX.md` pointing at where it was. |
| A decision is made | Record it in `docs/RECORD.md` §24 or a new file indexed in `docs/INDEX.md`. |
| Housekeeping | Commit or stash the tree *before* an experiment so the run's diff is clean. |

`docs/STATE.md` must stay around one page. If it grows, that is a signal that history is being
written into it instead of the record.

## The website

`site/` is a **rendering of the record, not a second copy of it.**

- Landing page ≈ `docs/STATE.md` (three headline claims, including what is *not* claimed).
  Deep routes ≈ `docs/INDEX.md` (drill-down). Numbers are generated from the eval JSONs into
  `site/data/site-data.json`; never type a metric into a page.
- **Claims are authored once, in `docs/RECORD.md` or `docs/FALSIFIED.md`.** If a claim is not in
  one of those files, it does not ship. The falsifications page and `docs/FALSIFIED.md` are
  parallel prose today — when one changes, change both.
- **There is no committed build.** `docs/site/` was removed; CI (`.github/workflows/pages.yml`)
  builds `site/out` and deploys it on push. Do not reintroduce a committed build, and do not add
  a script that copies the export into the repo — it recreates the drift it was removed to fix.
- Preview locally with `npm run build` in `site/`, then
  `python3 -m http.server 8082 --directory out`.

## Two workstreams, one repo

Research (`sim/`, `algorithms/`, eval logs under `/home/rahat/log/`) and the site (`site/`) share
one repo on purpose: the site is downstream of the research and reads its evaluation JSONs. Do not
split them into separate repos and do not clone — the streams are already separated by folder, by
CI trigger, and by commit boundary (history has zero mixed `sim/`+`site/` commits; keep it that way).

- **One uncommitted stream at a time.** Stage by path (`git add sim/ docs/`), never `git add -A`,
  while both streams have work. Two streams of WIP in one tree makes a research run's diff
  unreviewable.
- **Site work is event-driven, not continuous.** Refresh it when new eval JSONs land or when a claim
  changes in `RECORD.md` / `FALSIFIED.md` — otherwise you are gold-plating a view whose numbers are
  already generated. Research is the bottleneck; the site is unblocked, so it will silently absorb
  all available time.
- `pages.yml` fires only on `site/**` and `docs/visuals/**`, so a research commit never republishes
  the site.
- Truly concurrent work (e.g. a long run while editing pages): `git worktree add ../morl-site -b
  site-work`. Same history, separate directory, no clone. It needs its own `npm install`; the data
  generator reads the shared absolute log root, so it still works.

## Layout

```text
docs/STATE.md      current state (hot, small, rewritten)
docs/INDEX.md      question -> file + section (router)
docs/FALSIFIED.md  negative results (append-only)
docs/RECORD.md     frozen full record, old README numbering (archive, lookup only)
docs/4-month-plan.md  schedule, milestones, venue
docs/momdp_spec.md    objectives, preference space, CMDP bounds
sim/ur5e_mjlab/    environment, MORL plumbing, scripts, tests
site/              Next.js companion site, numbers generated from eval JSONs
```

Run commands from `sim/ur5e_mjlab/`. Tests:
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with mjlab --with pytest python -m pytest tests -q`

Source comments reference `docs/RECORD.md §27.x`; numbering is unchanged from the old `README.md`,
so older `README §27.x` references resolve to the same section.
