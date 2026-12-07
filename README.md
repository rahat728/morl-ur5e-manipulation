# Vision-Guided MORL for UR5e Manipulation

4-month fast-track: DP3 point-cloud encoder → multi-head MO critic (GCR-PPO-style) → preference-conditioned diffusion policy → UR5e, CMDP safety.

Companion site (visual record): <https://rahat728.github.io/morl-ur5e-manipulation/>

---

## Start here

| If you want to... | Read |
| --- | --- |
| Know where the project stands **today** | [`docs/STATE.md`](docs/STATE.md) — one page, rewritten each time state changes |
| Know **what not to retry** | [`docs/FALSIFIED.md`](docs/FALSIFIED.md) — append-only register of dead ends |
| Find **any detail** (reward math, CLI flags, tensor shapes) | [`docs/INDEX.md`](docs/INDEX.md) — routes a question to a file and section |
| Understand **why** a design decision was made | [`docs/RECORD.md`](docs/RECORD.md) §8, §24, §27 |
| Read the **full experiment history** | [`docs/RECORD.md`](docs/RECORD.md) — the frozen record (1,881 lines) |
| Read the **schedule** | [`docs/4-month-plan.md`](docs/4-month-plan.md) |
| Run something **right now** | [`docs/INDEX.md`](docs/INDEX.md) → "commands" row |

`docs/STATE.md` and `docs/INDEX.md` are the only files you need to open at the start of a session. `docs/RECORD.md` is an archive: look things up in it, do not read it front to back.

> **Section references.** Source comments say `docs/RECORD.md §27.4`. Section numbering in `docs/RECORD.md` is identical to the old `README.md` numbering, so older references (`README §27.4`) resolve to the same place. `docs/RECORD.md` is frozen; new findings go to `docs/FALSIFIED.md` or a new file indexed in `docs/INDEX.md`.

---

## Repo structure

```text
algorithms/rsl_rl_gcr_ppo/   Vendored GCR-PPO (BSD-3-Clause); not yet wired into mjlab
calibration/                 Real-robot calibration YAML
docs/                        STATE, INDEX, FALSIFIED, RECORD, plan, MOMDP spec
  visuals/                   Comparison figures
  site/                      Committed static build of the companion site
sim/ur5e_mjlab/              mjlab UR5e environment, MORL plumbing, training/eval scripts
  morl/                      Multi-head PPO, vector GAE, preference command, runner
  mdp/                       Rewards (success/energy/smooth), observations, actions
  tests/                     Unit + integration tests
site/                        Next.js source for the companion site (generated from eval JSONs);
                             built and deployed by CI on push, no committed build
```

Logs and checkpoints live under `/home/rahat/log/rsl_rl/` and are gitignored. Evaluation
results are JSON under `/home/rahat/log/rsl_rl/ur5e_eval/<date>/`; the site and the record
tables are generated from those, not hand-typed.

---

## Conventions

- One active unit of work at a time; its definition of done lives in `docs/STATE.md`.
- Negative results are results: record them in `docs/FALSIFIED.md` with a pre-registered
  criterion, or they will be re-run.
- Never let `docs/STATE.md` grow into a log. When state changes, rewrite it; the old detail
  moves to the record.
