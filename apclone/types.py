"""Core data types shared by every backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Task:
    """One question-guided active-perception episode specification.

    Poses are opaque to the pipeline; only the environment backend interprets
    them (a 3-vector [x, y, yaw] in the toy world, a 4x4 camera-to-world
    matrix in E3VS-Bench).
    """

    task_id: str
    scene_id: str
    question: str
    start_pose: Any
    answerable_poses: list
    unanswerable_poses: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Probe:
    """A fixed evaluation unit: task, start pose and the random seed used for
    the policy's sampling and the observation noise. Re-using the same probes
    for every branch gives common random numbers."""

    task_id: str
    seed: int
    start_pose: Any = None  # None means "use task.start_pose"


@dataclass
class Episode:
    task_id: str
    poses: list  # pose at every observation (len = number of observations)
    visibility: list  # target visibility / IoU at every observation (None if unknown)
    observations: list  # raw observation dicts (empty when keep_obs=False)
    actions: list  # actions taken; ends with "stop" if the policy stopped
    stopped: bool
    n_renders: int

    @property
    def final_pose(self) -> Any:
        return self.poses[-1]

    @property
    def n_steps(self) -> int:
        return len(self.poses) - 1
