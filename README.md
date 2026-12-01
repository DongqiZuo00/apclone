# apclone

**Counterfactual policy clones for measuring what training helps a robot active-perception policy.**

An active-perception policy moves a camera until the evidence needed to answer
a question is in view, then stops. Policies fail for different reasons: they
lose the target, never reach an evidence viewpoint, or reach one and do not
stop. This repository asks whether the best *next* training intervention
depends on the failure type, and measures it causally: a resettable world
plus a cloneable learner lets one learner state be split into copies, each
trained with a different lesson under the same budget and evaluated on the
same probes.

> 中文概要：本仓库实现了 RSS 2027 研究方案《诊断驱动的主动感知训练》的完整实验流水线：
> Study 0（测量工具）、Study 1（效应地图，H1/H2）、Study 2（等预算闭环，H3）、
> Study 3（真机协议，H4）。本地验证使用纯 numpy 的玩具环境；E3VS-Bench 与 VLM 后端是
> 接口一致的适配层，需要 GPU 和受限数据，尚未运行验证。

> **Current design:** this README mostly describes an earlier toy and E3VS
> pipeline. The current methodology and status, and corrections to this README, are in
> **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**. 当前的方法论、进展和对本页的更正见该文档。

## What maps to what

| Study | Question | Hypothesis | Code | Output |
| --- | --- | --- | --- | --- |
| 0 | Is the instrument trustworthy? (determinism, proxy validity, A/A noise floor, positive and negative controls) | gates | `studies/study0.py` | `study0/results.json` |
| 1 | Does the best lesson depend on the failure type? Does the diagnosis beat success rate for choosing? | H1, H2 | `studies/study1.py` | `study1/results.json`, branch log |
| 2 | Does diagnosis-driven allocation beat the best fixed schedule and a learning-progress bandit at equal budget? | H3 (headroom-gated) | `studies/study2.py` | `study2/results.json`, robot policies |
| 3 | Does the ordering hold on a real arm? | H4 | `studies/study3.py` | run sheet, `study3/results.json` |

## Quick start (CPU, about 2 minutes)

```bash
pip install -e ".[dev]"
pytest -q
python -m apclone run --config configs/smoke.json --out runs/smoke
```

`runs/smoke/REPORT.md` summarises gates and hypothesis decisions. Each study
also writes `results.json` and a JSONL log with one row per branch.

`python -m apclone power` prints the per-failure-type sample size for the H1
contrast (2(z₀.₉₇₅ + z₀.₈₀)² σ_d² / Δ²).

## Design

**Branching protocol.** `Learner.snapshot()` captures weights, optimiser
state and everything that affects updates; `restore()` loads it. For one
(snapshot, replicate) every lesson starts from the same restored state with
the same training seed, and all branches are evaluated on the same probes,
whose seeds fix start pose, policy sampling and observation noise (common
random numbers). The learner draws a fixed number of random numbers per step
so streams stay aligned.

**Lesson menu** (`lessons.py`). Same update rule everywhere (on-policy
lookahead relabelling, then a fixed number of gradient steps); lessons differ
in where the learner practises and which head is supervised.

| Lesson | Practice starts | Supervision | Targets |
| --- | --- | --- | --- |
| L0 | task starts | full | none (control) |
| L0p | as L0, independent random stream | full | negative control |
| L1 | states where the learner lost the target; starts turned to the edge of view | full | losing the target |
| L2 | near an answerable viewpoint, pushed farther as the lesson proceeds | full | not reaching the evidence pose |
| L3 | the learner's own trajectories | stop head only | not stopping |

**Budget.** `units` = rendered frames + labeler queries, rollout frames
included, so every lesson buys the same compute; `labeled_states` equalises
labelled states instead. Every branch logs renders, queries, labelled states,
episodes and gradient steps.

**Outcome vs labels.** The primary outcome is geometric: the stop pose lies
within (r, φ) of an annotated answerable viewpoint. The labeler that creates
training targets is never used to judge outcomes. Study 0 checks the proxy
against ground truth (toy) or human labels (an annotation CSV is exported).

**Diagnosis** (`diagnostics.py`). On teaching probes, disjoint from the
evaluation probes, each episode is classified in order: success,
reached-no-stop, lost-target (visibility below a threshold for k steps),
never-reached. The profile is the share of each failure type; the mode is the
most frequent one.

**Statistics** (`stats.py`). Units are snapshots (Study 1), initial seeds
(Study 2) and start poses (Study 3); probes inside one branch are never
treated as independent. Cluster bootstrap CIs (cluster = training seed),
exact sign-flip or permutation p-values, an intersection-union test for
crossover, TOST for equivalence with margin Δ_min, and Holm correction. H1
contrasts are pre-registered in the config; all other contrasts are reported
as exploratory.

**Splits.** By scene. Train scenes give lesson tasks and teaching tasks
(disjoint); validation scenes give the Study 0/1 evaluation probes and the
Study 2 headroom check; test scenes are touched only by Study 2's final
evaluation.

## Backends

| Component | Toy (CPU) | E3VS-Bench / VLM |
| --- | --- | --- |
| Environment | `env/toy.py`, verified | `env/e3vs.py`, written against the repo API, **not run** |
| Learner | `policy/linear.py` (softmax + logistic heads, Adam), verified | `policy/vlm.py` (VLM + LoRA via transformers/peft), **not run** |
| Labeler | `labeler.ToyLabeler`, verified | `labeler.VLMAnswerabilityLabeler`, **not run** |

The toy world copies E3VS-Bench's structure (target in view at the start,
answer on one face, 0.25 m / 30° actions, 25 steps, 90° field of view,
annotated answerable viewpoints), not its images. Numbers from toy runs test
the pipeline; they are not evidence for the paper.

## Local validation (toy backend)

Run on a laptop CPU (Windows 11, Python 3.12, numpy only); the full report
is in `docs/smoke_report_example.md`.

* `pytest`: 22 tests pass, including an end-to-end micro run of Studies 0-3
  and the E3VS adapter against a fake package that follows the documented API.
* `configs/smoke.json`: all four studies in 135 s, 0.46 s and about 4,000
  budget units per branch. All five Study 0 gates pass:

| Gate | Result |
| --- | --- |
| Determinism | same seed gives identical branches; branching never changes the parent |
| Proxy validity | kappa 0.73 against ground truth on 150 stop frames |
| A/A | sigma_branch 0.083; unit-level false-positive rate 0.035 (6 snapshots x 3 seeds) |
| Positive control | interaction +0.129, 95% CI [0.056, 0.203] (8 success-matched base pairs) |
| Negative control | L0 - L0p = -0.065, 95% CI [-0.143, 0.030] |

* The A/A run also shows why probes must not be the unit of analysis: a
  probe-level paired test rejects the true null 72% of the time.
* On naturally trained toy learners Study 1 finds no crossover (L0 is best
  for both observed failure types; H1 inconclusive at n = 4 per type), and
  Study 2's headroom gate (0.024 < 0.05) correctly stops the H3 test.

Two toy-world properties were needed before the positive control could pass,
and both are worth checking on E3VS: (1) the answer must be legible only
from a narrow region, otherwise a learner that never stops hovers there and
still succeeds; (2) states labelled answerable get no move target, otherwise
the move head learns to hover. The earlier version of the negative control
also exposed that a cluster bootstrap with two clusters is far too narrow;
CIs now fall back to a t interval on cluster means below 10 clusters.

## Running on E3VS-Bench

1. Install E3VS-Bench and its CUDA stack (Python 3.12, gsplat 1.5.3) and get
   the SceneSplat++ and ScanNet++ data. See `docs/E3VS_INTERFACE.md`.
2. Copy `configs/e3vs_template.json`, fill paths, the policy backbone and a
   labeler from a different model family.
3. Check the adapters on a handful of episodes (render, `next_pose`,
   `render_at` restoring the pose, snapshot/restore round trip) before any study.
4. Run Study 0 first. Real backends have no ground-truth answerability:
   annotate `study0/annotation_sheet.csv` blind, then compute kappa.
5. Freeze thresholds and analysis code, then run Studies 1 and 2. Use the
   official GPT judge only for Study 2's final test evaluation.
6. For Study 3, run `study3/robot_run_sheet.csv` on the arm, set
   `study3.filled_sheet` in the config and rerun with `--studies 3`.

## Layout

```
apclone/
  env/         toy world, E3VS adapter, backend contract
  policy/      learner contract, numpy learner, VLM+LoRA scaffold
  labeler.py   labelers and lookahead relabelling
  lessons.py   lesson menu and budget accounting
  branching.py counterfactual branches
  snapshots.py natural pool and constructed deficits
  teachers.py  diagnosis rule, fixed, uniform, LP bandit
  stats.py     tests, CIs, power
  studies/     Study 0-3 runners and shared analysis
configs/       smoke, toy_full, e3vs_template
tests/         unit tests and an end-to-end micro run
```
