"""Failure diagnosis D(theta) and dominant failure type M(theta).

Each episode on the teaching probes is classified with fixed rules, in this
order:

1. success          stop pose is near an annotated answerable viewpoint;
2. reached_no_stop  some visited pose was near one, the stop pose is not;
3. lost_target      visibility stayed below ``vis_thr`` for ``lost_k`` steps;
4. never_reached    otherwise (target mostly kept, evidence pose never reached).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .evaluation import evaluate
from .outcome import OutcomeSpec, near_answerable

FAILURE_TYPES = ("lost_target", "never_reached", "reached_no_stop")


def classify_episode(env, task, ep, spec: OutcomeSpec, lost_k: int = 3, vis_thr: float = 0.05) -> str:
    if near_answerable(env, task, ep.final_pose, spec):
        return "success"
    if any(near_answerable(env, task, p, spec) for p in ep.poses):
        return "reached_no_stop"
    run = 0
    for v in ep.visibility:
        if v is None:
            run = 0
            continue
        run = run + 1 if v < vis_thr else 0
        if run >= lost_k:
            return "lost_target"
    return "never_reached"


@dataclass
class Diagnosis:
    n: int
    success_rate: float
    counts: dict
    profile: dict  # fraction of ALL episodes in each failure type
    mode: str | None  # most frequent failure type (None if no failures)
    renders: int

    def to_dict(self) -> dict:
        return asdict(self)


def diagnose(learner, env, probes, tasks_by_id, spec: OutcomeSpec, lost_k: int = 3, vis_thr: float = 0.05) -> Diagnosis:
    r0 = env.render_count
    res = evaluate(learner, env, probes, tasks_by_id, spec, keep_episodes=True)
    labels = [classify_episode(env, t, ep, spec, lost_k, vis_thr) for t, ep in res.episodes]
    n = len(labels)
    counts = {k: labels.count(k) for k in ("success",) + FAILURE_TYPES}
    profile = {k: counts[k] / n for k in FAILURE_TYPES}
    failures = [k for k in FAILURE_TYPES if counts[k] > 0]
    mode = max(failures, key=lambda k: (counts[k], -FAILURE_TYPES.index(k))) if failures else None
    return Diagnosis(n, counts["success"] / n, counts, profile, mode, env.render_count - r0)
