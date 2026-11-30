"""Training interventions (the lesson menu) under an equal budget.

All lessons share the same update rule (on-policy lookahead relabelling, then
``grad_steps`` optimiser steps). They differ only in WHERE the learner
practises and WHICH head is supervised:

* L0  standard practice: uniform task starts, full labels (the control);
* L0p negative control: L0 with an independent random stream (same
      distribution, different samples); its effect versus L0 is zero by design;
* L1  keep-the-target: starts from states where the learner itself lost the
      target, or from starts turned so the target sits at the edge of view;
* L2  evidence pose: starts near an answerable viewpoint, pushed farther
      away as the lesson proceeds (shortened-start curriculum);
* L3  stopping: the learner's own trajectories, stop head supervised only.

Budget: ``units`` counts rendered frames plus labeler queries (rollout frames
included), so every lesson buys the same compute. ``labeled_states`` instead
equalises the number of labelled states. Both record the full breakdown.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .labeler import label_cost, label_state
from .policy.base import LabeledData
from .rollout import rollout
from .seeding import derive_seed


@dataclass
class Budget:
    kind: str = "units"  # "units" or "labeled_states"
    amount: int = 3000
    grad_steps: int = 100

    def __post_init__(self) -> None:
        if self.kind not in ("units", "labeled_states"):
            raise ValueError(f"unknown budget kind {self.kind!r}")


@dataclass
class Usage:
    renders: int = 0
    queries: int = 0
    labeled: int = 0
    episodes: int = 0
    grad_steps: int = 0

    @property
    def units(self) -> int:
        return self.renders + self.queries

    def to_dict(self) -> dict:
        d = asdict(self)
        d["units"] = self.units
        return d


class Lesson:
    name = "L?"
    full_labels = True

    def start(self, env, tasks, rng: np.random.Generator, frac: float):
        task = tasks[int(rng.integers(len(tasks)))]
        return task, task.start_pose

    def observe_episode(self, env, task, ep) -> None:
        pass

    def apply(self, learner, env, labeler, tasks, budget: Budget, rng: np.random.Generator,
              label_temperature: float = 0.03) -> Usage:
        data = LabeledData()
        use = Usage()
        cost = label_cost(len(env.moves), self.full_labels)
        episode_cost = env.max_steps + 1

        def spent() -> int:
            return use.units if budget.kind == "units" else use.labeled

        while True:
            left = budget.amount - spent()
            if budget.kind == "units" and left < episode_cost + cost:
                break
            if budget.kind == "labeled_states" and left <= 0:
                break
            if use.episodes > 100_000:  # safety valve
                break
            task, pose = self.start(env, tasks, rng, frac=spent() / budget.amount)
            ep = rollout(env, learner, task, pose, rng, noise_seed=int(rng.integers(2**31)))
            use.renders += ep.n_renders
            use.episodes += 1
            self.observe_episode(env, task, ep)
            for obs in ep.observations:
                left = budget.amount - spent()
                if (budget.kind == "units" and left < cost) or (budget.kind == "labeled_states" and left <= 0):
                    break
                lab = label_state(env, labeler, task, obs, rng, self.full_labels, label_temperature)
                use.renders += lab.renders
                use.queries += lab.queries
                use.labeled += 1
                data.add(learner.featurize(obs), lab.y_move, lab.y_stop)
        if len(data):
            learner.fit(data, budget.grad_steps, rng)
            use.grad_steps = budget.grad_steps
        return use


class L0(Lesson):
    name = "L0"


class L0Prime(L0):
    name = "L0p"

    def apply(self, learner, env, labeler, tasks, budget, rng, label_temperature=0.03):
        alt = np.random.default_rng(derive_seed("L0p", int(rng.integers(2**31))))
        return super().apply(learner, env, labeler, tasks, budget, alt, label_temperature)


class L1(Lesson):
    """Keep / recover the target."""

    name = "L1"

    def __init__(self, vis_thr: float = 0.05, queue_size: int = 200) -> None:
        self.vis_thr = vis_thr
        self.queue_size = queue_size
        self.queue: list = []

    def start(self, env, tasks, rng, frac):
        if self.queue and rng.random() < 0.7:
            return self.queue.pop(int(rng.integers(len(self.queue))))
        task = tasks[int(rng.integers(len(tasks)))]
        pose = task.start_pose
        turn = "turn_left" if rng.random() < 0.5 else "turn_right"
        for _ in range(int(rng.integers(1, 3))):  # target pushed to / past the edge of view
            pose = env.next_pose(pose, turn)
        return task, pose

    def observe_episode(self, env, task, ep):
        vis = ep.visibility
        for i in range(1, len(vis)):
            if vis[i] is not None and vis[i - 1] is not None and vis[i] < self.vis_thr <= vis[i - 1]:
                self.queue.append((task, ep.poses[i - 1]))
                self.queue.append((task, ep.poses[i]))
                break
        del self.queue[: max(0, len(self.queue) - self.queue_size)]


class L2(Lesson):
    """Reach the evidence pose, starting close and moving the start away."""

    name = "L2"

    def __init__(self, max_cycles: int = 4) -> None:
        self.max_cycles = max_cycles

    def start(self, env, tasks, rng, frac):
        task = tasks[int(rng.integers(len(tasks)))]
        pose = task.answerable_poses[int(rng.integers(len(task.answerable_poses)))]
        lateral, turn = ("move_left", "turn_right") if rng.random() < 0.5 else ("move_right", "turn_left")
        cycles = 1 + int(frac * (self.max_cycles - 1) + rng.random())
        for _ in range(cycles):  # orbit away while keeping the target roughly centred
            pose = env.next_pose(env.next_pose(pose, lateral), lateral)
            pose = env.next_pose(pose, turn)
        return task, pose


class L3(Lesson):
    """Stopping: supervise only the stop head on the learner's own trajectories."""

    name = "L3"
    full_labels = False


LESSONS = {"L0": L0, "L0p": L0Prime, "L1": L1, "L2": L2, "L3": L3}


def make_lesson(name: str) -> Lesson:
    try:
        return LESSONS[name]()
    except KeyError as exc:
        raise ValueError(f"unknown lesson {name!r}; known: {sorted(LESSONS)}") from exc
