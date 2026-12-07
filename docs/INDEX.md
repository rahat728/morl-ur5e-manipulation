# Index

Routes a question to the one file and section that answers it. Open this when you need a detail,
then open **only** the target — not the whole record.

`RECORD.md` is the frozen archive (old `README.md`, identical section numbering). Line numbers are
stable because the file is frozen.

## Orientation

| Question | Go to |
| --- | --- |
| Where does the project stand right now? | [`STATE.md`](STATE.md) |
| What has already been proven false? | [`FALSIFIED.md`](FALSIFIED.md) |
| What is the repo layout / how do I start? | [`../README.md`](../README.md) |
| What is the schedule and what is the target venue? | [`4-month-plan.md`](4-month-plan.md) |
| What are the objectives, preference space, safety bounds? | [`momdp_spec.md`](momdp_spec.md) |

## Design and math

| Question | Go to |
| --- | --- |
| Why is the design the way it is? | `RECORD.md` §8 (L547) |
| PPO advantage / loss math, per-head weights | `RECORD.md` §27.3 (L1192) |
| PCGrad / conflicting-gradient projection | `RECORD.md` §27.4 (L1203) |
| λ injection into actor + critic (24→27) | `RECORD.md` §27.2 (L1184), §27.5 (L1214) |
| Reward scaling and per-head weights (E2) | `RECORD.md` §27.6 (L1222), §27.11 (L1369) |
| Tensor shapes through the pipeline | `RECORD.md` §19 (L887) |
| Environment step lifecycle | `RECORD.md` §20 (L912) |
| GCR-PPO integration map | `RECORD.md` §21 (L942) |
| CMDP safety specification | `RECORD.md` §22 (L990) |
| Immutable implementation contract (round 2) | `RECORD.md` §27 (L1170) |
| Open decisions and their leanings | `RECORD.md` §24 (L1022) |

## Reward terms

| Question | Go to |
| --- | --- |
| Success / energy / smooth formula as implemented | `sim/ur5e_mjlab/mdp/rewards.py`; overview `RECORD.md` §3 (L112) |
| Which direction is better, and what `R_energy` measures | [`FALSIFIED.md`](FALSIFIED.md) sign-convention note; `mdp/rewards.py` `r_energy_force_sq` |
| Which seeds are training / validation / held-out | [`FALSIFIED.md`](FALSIFIED.md) seed-label note; `RECORD.md` §27.17 (L1633) |
| Why E1's smooth term was invalid, what replaced it | `RECORD.md` §27.15 (L1523); [`FALSIFIED.md`](FALSIFIED.md) |
| Gate-aligned success penalty (`--success-gate-*`) | `RECORD.md` §27.21 (L1737) |

## Running things

| Question | Go to |
| --- | --- |
| Exact CLI arguments for every script | `RECORD.md` §18 (L802) |
| Copy-paste command reference | `RECORD.md` §11 (L581) |
| Parameter inventory (defaults, why each value) | `RECORD.md` §12 (L643) |
| Evaluation protocol (episodes, seeds, λ grid) | `RECORD.md` §26.4 (L1132), §18 (L802) |
| Checkpoint selection rule | `sim/ur5e_mjlab/select_checkpoint.py`, `RECORD.md` §27.15 (L1523) |
| Which checkpoints exist and what they score | `RECORD.md` §7 (L528) |
| Log / TensorBoard / checkpoint anatomy | `RECORD.md` §15 (L722) |

## Results

| Question | Go to |
| --- | --- |
| Headline numbers (success baseline, gates) | `RECORD.md` §5 (L426) |
| Full experiment history, one campaign per subsection | `RECORD.md` §27.12–§27.22 (L1387–L1802) |
| Which baselines and how hypervolume is computed | `RECORD.md` §27.8 (L1278) |
| Caveats and limitations to state in the paper | `RECORD.md` §17 (L789) |
| Why the λ result is "not established" rather than failed | [`FALSIFIED.md`](FALSIFIED.md) F6 + note; `RECORD.md` §27.18 (L1654), §27.21 (L1737) |
| Glossary of terms and symbols | `RECORD.md` §16 (L768) |
| Reproduction provenance / environment versions | `RECORD.md` §14 (L700) |

## Data and artifacts

| Question | Go to |
| --- | --- |
| Raw evaluation JSONs | `/home/rahat/log/rsl_rl/ur5e_eval/<date>/` |
| How the site's numbers are generated | `site/scripts/build_data.py`; `site/README.md` |
| Figures used in the record | `docs/visuals/` |

---

## Adding to this index

One row per question you actually asked. If you looked something up and had to grep for it, add a
row. That is the only maintenance this file needs, and it stays small because questions are stable
while prose is not.

Corollary: do **not** add a row that points at another index, and do not paste content here.
