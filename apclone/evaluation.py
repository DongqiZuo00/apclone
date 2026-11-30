"""Probe sets and evaluation with common random numbers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .outcome import OutcomeSpec, near_answerable
from .rollout import rollout
from .seeding import derive_seed
from .types import Probe, Task


def make_probes(tasks: list[Task], n: int, seed: int) -> list[Probe]:
    """n probes over ``tasks``; each probe carries its own fixed seed."""
    if not tasks:
        raise ValueError("cannot make probes from an empty task list")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tasks), size=n, replace=n > len(tasks))
    return [Probe(task_id=tasks[i].task_id, seed=derive_seed("probe", seed, k)) for k, i in enumerate(idx)]


@dataclass
class EvalResult:
    outcomes: np.ndarray  # 0/1 per probe, in probe order (paired across branches)
    episodes: list = field(default_factory=list)  # (task, episode) if requested

    @property
    def V(self) -> float:
        return float(self.outcomes.mean()) if len(self.outcomes) else float("nan")


def evaluate(learner, env, probes: list[Probe], tasks_by_id: dict[str, Task], spec: OutcomeSpec,
             keep_episodes: bool = False) -> EvalResult:
    """Run the learner once per probe without updating it.

    Each probe fixes the start pose, the policy's sampling stream and the
    observation noise, so two learners evaluated on the same probes differ
    only because the learners differ.
    """
    outcomes, episodes = [], []
    for p in probes:
        task = tasks_by_id[p.task_id]
        start = task.start_pose if p.start_pose is None else p.start_pose
        rng = np.random.default_rng(p.seed)
        ep = rollout(env, learner, task, start, rng, noise_seed=derive_seed("noise", p.seed), keep_obs=False)
        outcomes.append(1.0 if near_answerable(env, task, ep.final_pose, spec) else 0.0)
        if keep_episodes:
            episodes.append((task, ep))
    return EvalResult(np.array(outcomes, dtype=float), episodes)
