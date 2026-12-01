# Methodology

*Last updated: 2026-12-01. This is the current study design. It replaces the
design in the main README, which covers an earlier toy and E3VS pipeline.*

> **中文概要：** 我们想知道：**下一步最该怎么训练一个策略，是否取决于它现在主要怎么失败。**
> 方法是反事实策略克隆：保存策略的某个快照，多次精确恢复，每个副本用相同预算接受一种不同的训练，
> 再在同一批留出任务上比较。任务是 TVRBench 的目标视角复现，成败由仿真器的精确位姿判定，
> 训练标签来自最短路径，都不用模型打分。
> **目前没有支持任何假设的结果。** 第一版预热训练没有达到门槛，H1–H4 都还没有在 TVRBench 上检验。

> **Status.** No hypothesis has been tested on TVRBench, and no result supports
> one. The TVRBench code for this design is not in this repository yet. The rules
> below are not frozen, and this file is **not a pre-registration**: it was
> published after the first warm-up results (see [Section 10](#10-status-and-what-changed)).
> The H1, H2 and Study 0 decision rules were written before any TVRBench
> warm-up result. **After** those results, we changed the policy input and the
> checkpoint from which the control learners start.

Contents:
[1 Question](#1-question) ·
[2 What we estimate](#2-what-we-estimate) ·
[3 Task and labels](#3-task-and-labels) ·
[4 Failure types](#4-failure-types) ·
[5 Interventions](#5-interventions) ·
[6 Branching protocol](#6-branching-protocol) ·
[7 Data separation](#7-data-separation) ·
[8 Study 0: gates and controls](#8-study-0-gates-and-controls) ·
[9 Hypotheses and decision rules](#9-hypotheses-and-decision-rules) ·
[10 Status and what changed](#10-status-and-what-changed) ·
[11 Limits and open decisions](#11-limits-and-open-decisions) ·
[12 Corrections to the README](#12-corrections-to-the-readme)

## 1. Question

Success rate says how often a policy fails, but not *how*. It is tempting to
find the main failure and practise that skill. That only improves the choice
if different failure types call for **different** lessons. When the same
lesson suits all policies, or success rate already points to the right one,
diagnosing failures adds nothing.

Comparing separately trained policies cannot settle this, because their
training histories differ too. We compare **copies of the same policy state**
that differ only in their next training intervention.

## 2. What we estimate

* A **snapshot** θ holds the trainable weights, the optimizer state and the
  random-number states. All other randomness comes from named seeds.
* U_a(θ, ξ) is the policy after training θ with intervention *a* and training
  randomness ξ, at a fixed cost. V is the share of a fixed
  held-out task set that it solves.
* The **effect** of *a* relative to *b* on one snapshot is
  δ_ab(θ) = E_ξ[V(U_a(θ, ξ)) − V(U_b(θ, ξ))].
* M(θ) is the snapshot's dominant failure type, measured on separate scenes.
* Δ_ab(m) is the mean of δ_ab(θ) over snapshots with M(θ) = m. Snapshots come
  from a fixed rule (training seeds and checkpoints), and claims apply only to
  policies produced by that rule.

Write a(m) for the lesson aimed at failure type m. Types m and m′ show a
**full crossover** if

* Δ_{a(m),a(m′)}(m) > 0, **and**
* Δ_{a(m),a(m′)}(m′) < 0.

**A positive interaction is not enough.** The interaction is the first effect
minus the second. It can be positive even when one intervention is better for
both types, and then the best choice does not change.

**What this can show.** Every copy starts from the same state, so any
difference between copies comes from the lesson or from training noise, which
the A/A control measures. Failure type is not randomized. It is an *effect
modifier*: effects may differ between policies that fail in different ways,
but that would not show that the failure itself causes the difference.

## 3. Task and labels

**Task.** Target viewpoint reproduction on
[TVRBench](https://github.com/aim-uofa/TVRBench) (iTHOR and ProcTHOR scenes).
Given its current image and a target image, the policy has to bring the camera
to the exact target pose and then choose Stop.

| Item | Rule |
| --- | --- |
| Actions | Four moves (ahead, back, left, right), 45° turns both ways, 30° looks up and down, and Stop |
| Positions | 0.25 m grid. At a diagonal heading, moves go to the diagonal neighbour |
| Blocked action | The pose does not change, but the step counts |
| Step limit, Stop included | 30 (iTHOR), 40 (ProcTHOR) |
| Success (official rule) | Stop less than 0.01 m from the target position, and less than 1° from its heading and its tilt |

`evaluate_episode` in TVRBench's `metrics.py` ignores Stop, so we do not use
it for success.

**Policy inputs.** The policy receives:

* the current image and the target image;
* the text history of its actions (the most recent 48);
* **the valid actions at this step, plus Stop, in the official order.** They
  come from the same graph that gives the labels. Nothing prevents the policy
  from choosing another action.

Two differences from the official setup remain. Official models also see
their earlier images, and their images carry CURRENT and TARGET badges.

**Policy.** Gemma 4 E4B with LoRA (rank 16) on the attention projections of
its language layers. The vision encoder is frozen. The policy scores nine
answer letters, one per action, and training uses cross-entropy on soft labels.
**Evaluation is greedy**, which is also the official default. We do not sample
actions to pass a gate.

**Labels.** Each scene has a graph of its reachable poses. A breadth-first
search gives the number of actions from every pose to the target. When several actions lie on
shortest paths, each gets the same label probability. Once the agent is at the
target pose, the only label is Stop. No model creates labels or judges success. TVRBench's
`bfs_distance` ignores turns and looks, so it is not the number of actions
needed, and we do not use it as one.

**Images.** The official order renders the target image right after loading a
new scene. In CPU rendering tests, both ProcTHOR scenes we checked gave
one image on that first render and a different one on later renders at the
same pose. One no-op (`Pass`) step after loading removed the difference. We therefore:

1. take one `Pass` step after loading a scene;
2. store one image per pose, with a checksum;
3. use that same image in every branch.

These tests do not show a flaw in TVRBench or in its published scores. A
sensitivity analysis in the official order is planned, but not yet
implemented.

## 4. Failure types

Each failed episode gets exactly one type. The first matching row applies:

| Order | Type | Rule |
| --- | --- | --- |
| 1 | **Stop** | *Missed stop:* it passed through the exact target pose without stopping there. *False stop:* it stopped, but had never been at that pose |
| 2 | **Align** | It ran out of steps. At some point it stood at the target position, but never with the right view |
| 3 | **Reach** | It ran out of steps and never stood at the target position |

* M(θ) is the commonest type. A tie means there is no dominant type: H1
  excludes that snapshot, which we report, and the diagnosis rule uses the
  best fixed lesson.
* We report the full failure profile, and missed and false stops separately.
* A false stop counts as a stop failure even when it happens far from the
  target. We plan to check how the results change when false stops form their
  own group.

## 5. Interventions

Every lesson uses exactly the same number of rendered views, labelled samples
and gradient steps. In the development settings these are 4,096 views and
4,096 labels, with batches of 16 (256 steps).

| Lesson | States used for practice | What the labels teach | Designed for |
| --- | --- | --- | --- |
| **L0** standard | States met while the policy runs normal tasks | Every shortest-path action, including Stop | Reference |
| **L1** reach | States the policy visits before it reaches the target position | Actions towards the target position, with any view there | Reach |
| **L2** align | Starts at the target position with the wrong view, for up to 8 steps. Only states still at that position with the wrong view are used | Shortest-path actions to the exact target view | Align |
| **L3** stop | 50% at the exact target pose, 50% one or two actions from it | Only Stop against all other actions | Stop |

L2 and L3 place the agent close to the target. They show it the action history
of a random shortest path from the task's start, so an unusually short history
does not reveal the lesson. The history is text only, so it needs no extra
views. In L2, the policy's own actions are then added.

## 6. Branching protocol

Supervised warm-up on shortest paths, with several training seeds, produces
snapshots. For each snapshot:

1. **Diagnose** it on the diagnosis scenes to get M(θ).
2. **Restore** it exactly, once for each lesson.
3. **Train** each copy with one lesson, using the same named random seeds for
   every lesson.
4. **Evaluate** every copy on the same selection tasks.

* **Primary outcome:** the official success rate. Only this is used to judge
  the hypotheses.
* **Secondary outcomes:** the actions still needed at the end, each failure
  rate, missed and false stops, and the share of blocked steps.
* **Hardware:** branches compared with each other run in one job on one GPU,
  using only the math attention kernel. The GPU type and driver are recorded.
  **Repeatability across jobs and machines has not been tested.**
* **Run folders:** each one stores its configuration and a fingerprint of the
  study code that affects results. A run is refused if either has changed.
  Installed libraries are not part of the fingerprint.
* **Crashes:** a crashed run continues from its last finished result or
  restarts with the same seed. No run is dropped, rerun or replaced because of
  its score.

## 7. Data separation

All splits are **by scene**. TVRBench has no validation set, so its RL scenes
are divided with a fixed split seed (20261130), and each part is half iTHOR and half
ProcTHOR.

| Purpose | Source | Scenes |
| --- | --- | --- |
| Warm-up training | SFT pool (1,600 tasks) | 40 |
| Lesson practice | RL pool | 72 |
| Failure diagnosis | RL pool | 16 |
| Effects and rule selection | RL pool | 16 |
| Headroom test before H3 | RL pool | 16 |
| **Sealed final test, used once** | Eval pool (500 tasks) | 80 |

* The RL pool has 4,800 tasks, 40 per scene. Two tasks in the SFT or RL pools
  do not fit the simulator's positions. They were found at rendering and are
  removed before training.
* Current stages read only the SFT and RL pools. The loader refuses the Eval
  file, and the current stages refuse the headroom scenes.
* **Development data never support a hypothesis.** Confirmation needs new
  training seeds, after the rules are frozen.

## 8. Study 0: gates and controls

Study 1 starts only if every gate passes **and** every exact rerun matches. If
reruns do not match exactly, the plan first needs a tolerance set on
independent data. If that is not possible, we stop.

### Warm-up gate

Each training seed needs at least one checkpoint with **10–90% success** on
the diagnosis scenes. Otherwise its later stages do not run. Near 0% or 100%,
lessons have little room to show a difference.

### A/A control (identical lessons)

One lesson is trained several times from a single snapshot, each time with a
different training seed, and one run is repeated exactly. Pairs of these runs are then treated as different
lessons and tested at the seed level, 2,000 times. The false-positive rate must
be at most α plus two Monte Carlo standard errors (about 6%).

### Positive control

The positive control checks whether the method can detect a crossover that we
try to create.

1. From one warm-up snapshot, train learners with **some** alignment or
   stopping labels removed. They keep 10% or 30% of the usual share; other
   skills fill the rest. Labels and gradient
   steps are equal for all learners. Some labels always stay, because success also requires
   learning to stop.
2. Using **diagnosis results only**, choose one learner of each kind. Each
   must be 10–90% successful and have the intended dominant failure, and their
   success rates must be at most 5 percentage points apart. The closest pair
   is used. If there is none, the seed is reported as unmatched.
3. Train copies of both learners with L2 and L3.

The control is judged only when every planned seed has a result, including
unmatched seeds (the development plan has 8 seeds). At least 3 seeds must have
a matched pair. It passes only if **all** of these hold:

* Align-deficient learners gain more from L2 than from L3, and stop-deficient
  learners gain more from L3 than from L2. Both one-sided tests must have
  p < 0.05.
* Both mean gaps are at least Δ_min.
* The 95% interval for the interaction is entirely above zero.

Development seeds set the design, and new seeds confirm it once. If
that confirmation fails, Study 1 does not start, and those seeds are never
used for tuning. A redesigned control has to be confirmed on fresh seeds.

## 9. Hypotheses and decision rules

**Δ_min = 5 percentage points of success** (provisional until the freeze), and
α = 0.05. Anything that meets neither criterion below is **inconclusive**.
Failing to find a significant difference does not show that there is none.

| | Claim | Supported if | Refuted at this margin if |
| --- | --- | --- | --- |
| **H1** | The best lesson changes with the failure type | For at least one of the three failure pairs, both directions of the crossover pass after Holm correction, and both gaps are at least Δ_min | The 90% interval for the interaction lies within ±Δ_min in **all three** pairs |
| **H2** | Diagnosis chooses better than success rate | On held-out seeds, the diagnosis rule beats the success-rate rule by at least Δ_min/2 on average, and the 95% interval is above 0 | The upper end of the 95% interval is below Δ_min/2 |
| **H3** | Diagnosis still helps over several training rounds | On the sealed test, its lead over each of the three baselines is at least Δ_min and passes its Holm-adjusted test | There was enough headroom, but against every baseline the upper bound of its lead is below Δ_min |
| **H4** | The simulated ranking transfers to a robot | On the robot, the diagnosis rule and the best fixed lesson differ in the same direction as in simulation, and the interval does not include 0 | They differ in the other direction, and the interval does not include 0 |

**H1.** The pairs are reach/align (L1 against L2), reach/stop (L1 against L3)
and align/stop (L2 against L3).

* Both directions must hold, so each pair uses the **larger** of its two
  one-sided p-values. Holm's correction then covers all three planned pairs.
* A pair needs at least 3 training seeds for **each** of its two dominant
  failure types. Otherwise it is untestable: it counts as p = 1 in the
  correction, it is reported, and H1 cannot be refuted.

**H2.** One training seed is held out at a time, and both rules learn from
the same remaining snapshots.

* The *diagnosis rule* picks the best lesson for each dominant failure type.
* The *success-rate rule* picks the best lesson for each third of snapshots,
  split by success rate on the diagnosis scenes.
* Both use the best fixed lesson when a group is empty. The diagnosis rule
  also does so for ties.

Each snapshot's best observed lesson comes from noisy results. It is reported
only as a description, not as an upper bound.

**H3 (planned, not implemented for TVRBench).** All methods share their
starting snapshots, their number of rounds and their cost. The baselines
are the best fixed lesson, the success-rate rule and a learning-progress
bandit. Each round includes the same diagnosis episodes for all methods.

A **headroom test** comes first: an oracle's lesson choices, made with the
selection scenes, are scored on the headroom scenes. If their lead over the
best fixed lesson is less than Δ_min, there is too little room to test H3. H3
then counts as **untested, not refuted**, and we do not open the final test.

**H4 (planned, not implemented for TVRBench).** The plan is to use a mobile base
that carries a pan-tilt camera. Pose tolerances will be set from its measured
repeatability and frozen before any policy trial. Trials will use matched
starting poses in random order, and the operator will not know which policy is
running. H4 is tested only after Study 2, and only if the diagnosis rule and the best
fixed lesson differ in the sealed simulation test, with an interval that does
not include zero.

**Order.** Testing starts with H1. It moves on to H2, and then to H3, only
when the previous hypothesis is supported, and each test uses α = 0.05. If the
sequence ends early, the final test stays sealed. H4 is outside this sequence.

### Independent units and intervals

* **The unit for H1, H2 and the Study 0 controls is the warm-up training
  seed.** Results are averaged within each seed first. H3 will use the initial
  training seed, and H4 will pair trials by starting pose.
* Individual tasks do **not** count as separate training runs. The toy
  re-check (seeds 101–105) compared identical lessons. Treating every task as
  independent wrongly reported a difference 44–72% of the time. Testing at the
  snapshot level did so 1.5–3.5% of the time.
* H1, H2 and the Study 0 controls use t intervals on seed means. When two
  groups are compared, the degrees of freedom are the smaller number of seeds
  minus one, which is the cautious choice. At least 3 seeds are needed.

### Sample size

An estimated gap falls below the true one about as often as above it. If the
truth is exactly the required gap, a study of any size will therefore miss the
requirement about half the time. For planning, we assume effects of twice the
requirement: 10 points per direction in H1, 10 points against each H3
baseline, and 5 points in H2. **This assumption is not a forecast, and the
decision rules stay the same.**

Development seeds will show how much results vary. With that variance, we will
simulate every step of the decision procedure and pick a number of seeds that
gives at least 80% power. The same simulation will show how often the
equivalence tests would succeed if there were no interaction. If this needs
too many seeds, we will cut failure pairs **before** the freeze. If that is
not enough, Study 1 will not start. No seeds are added after seeing results.

### Study order

| Study | Purpose | TVRBench code (not in this repository yet) |
| --- | --- | --- |
| 0 | Environment, rendering, cloning, A/A and positive control | Written; controls have not produced a result |
| 1 | Effects of all four lessons; H1, then H2 | Written; not run |
| 2 | Headroom test; H3 | Not written |
| 3 | Robot; H4 | Not written |

## 10. Status and what changed

**The earlier toy positive control was not good enough.** Across ten seeds
that were not used for tuning, all ten interaction estimates were positive,
but **none showed a full crossover**. Five seeds used the tuned small
configuration, and two of them passed every Study 0 gate. The other five used
a larger configuration, and all failed the positive control. The earlier gate
required only a positive interaction. The TVRBench control therefore requires
a full crossover. Toy results test the pipeline and are not evidence for any
hypothesis.

**The first TVRBench warm-up (version 1) failed its gate.** These are
development data. Both seeds that ran stayed below 10%: their best checkpoints
reached 5.8% and 8.9%. The stages that depend on the warm-up cannot run for
those seeds, and the other six seeds have not run. At every checkpoint, reach
was the dominant failure.

A diagnosis of the last checkpoint of one seed, with no further training,
found:

* The best-scoring action was optimal in about 82% of states in new scenes.
  With another current or target image, this fell to 40–44%.
* In closed loop, about 80% of greedy steps were blocked, and over 90% of
  episodes ended by circling among a few poses.

For this checkpoint, poor generalization and ignored images are therefore
unlikely to be the main causes. The most likely cause is that **version 1 left
out the valid-action list that the official prompt shows at every step. This
is not proven**, and only one checkpoint was diagnosed.

**Version 2 (has not run on a GPU)** adds that list. Its recipe test uses two
new test seeds that are not used anywhere else, only SFT tasks and diagnosis
scenes, and runs **no branches**:

| Recipe | Change from version 1 |
| --- | --- |
| **A** | Valid actions only |
| **B** | Valid actions. The last pass over the expert paths is also replaced by two rounds of states the policy visits itself, with the same number of gradient steps. In half of these states, the policy acts alone. In the other half, a random shortest-path action replaces each of its actions with probability 1/2. All labels are shortest-path labels |

In both recipes, the control learners start from the last warm-up checkpoint.
Version 1 used the first one, where reach failures dominate and a matched pair
is unlikely.

**Selection rule, written before the test:** use the simplest recipe (A before
B) for which both seeds pass the warm-up gate **and** both get a matched pair
under the unchanged rules. If neither does, we find out why before starting
all 8 seeds. Lesson effects are never used to choose a recipe. A chosen recipe
gets a new run name and new results.

## 11. Limits and open decisions

* **Stop failures may be too rare.** In version 1 they were at most 0.5% of
  episodes. At the target pose, the current and target images are the same
  stored image, which may make stopping too easy; this has not been tested.
  If stop failures stay rare, the control may have no matched pair, and H1
  pairs that involve stopping may be untestable.
* Failure types follow the order of the task and may not match causes inside
  the model. A dominant type can also hide mixed failures, and a lesson can
  improve more than one skill.
* The task has discrete actions, indoor scenes and exact simulator poses.
  Results may not carry over to continuous control, manipulation or other
  training methods.
* **Before the freeze, we still need to set:** the final Δ_min, the number of
  seeds, the number of training repeats per branch, the image-token budget,
  how to handle the official rendering order, and the robot protocol.

## 12. Corrections to the README

The main README still describes the earlier design, and three of its
statements are wrong or incomplete:

1. **"All five Study 0 gates pass"** needs context. This was a tuned result:
   on seed 0, some gates first failed. We then changed the toy world, the
   labelling rule, the confidence intervals, the success radius, the lesson
   budget and the sample sizes, and reran the **same seed** until all five
   passed. It is not independent evidence. Section 10 describes later seeds.
2. **The headroom gate did not stop the H3 test.** In that version, the
   sealed toy test still ran after the gate failed. Only the H3 conclusion was
   withheld.
3. **Test scenes were not used only for Study 2's final evaluation.** In that
   version, Study 2's failure diagnosis and Study 3 also used them.

The E3VS pipeline is no longer the main line, because this project cannot use
ScanNet++.
