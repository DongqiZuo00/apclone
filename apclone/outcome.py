"""Primary outcome: geometric evidence acquisition.

An episode succeeds when the stop pose (or the last pose at the step limit)
lies within (r_m, phi_deg) of an annotated answerable viewpoint. It is cheap,
deterministic and independent of the training labeler. Study 0 validates it
against human (or ground-truth) answerability with Cohen's kappa.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import Task


@dataclass(frozen=True)
class OutcomeSpec:
    r_m: float = 0.35
    phi_deg: float = 35.0


def near_answerable(env, task: Task, pose, spec: OutcomeSpec) -> bool:
    for ap in task.answerable_poses:
        d, r = env.pose_distance(pose, ap)
        if d <= spec.r_m and r <= spec.phi_deg:
            return True
    return False
