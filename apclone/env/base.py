"""Environment backend contract.

The pipeline only needs a resettable camera world. Observation dicts must
contain at least:

* ``pose``        the camera pose after the observation
* ``visibility``  target visibility / instance IoU in [0, 1], or None
* ``question``    the task question
* ``task_id``

plus backend-specific payloads (``features`` for the toy world, ``image``
for rendered backends).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..types import Task


class EnvBackend(ABC):
    actions: list[str]  # all actions, "stop" last
    moves: list[str]  # actions without "stop"
    max_steps: int
    render_count: int = 0  # every rendered frame increments this

    @abstractmethod
    def tasks(self, split: str) -> list[Task]:
        """Tasks of a split ("train", "val" or "test"). Splits are by scene."""

    @abstractmethod
    def reset(self, task: Task, start_pose: Any, noise_seed: int) -> dict:
        """Load the task, place the camera at ``start_pose`` and render."""

    @abstractmethod
    def step(self, action: str) -> dict:
        """Apply a move action (never "stop") and render."""

    @abstractmethod
    def pose(self) -> Any:
        """Current camera pose (a copy)."""

    @abstractmethod
    def next_pose(self, pose: Any, action: str) -> Any:
        """Pose reached by applying ``action`` at ``pose``; no rendering."""

    @abstractmethod
    def render_at(self, pose: Any) -> dict:
        """Render the current task at ``pose`` without moving the camera."""

    @abstractmethod
    def pose_distance(self, a: Any, b: Any) -> tuple[float, float]:
        """(translation in metres, rotation in degrees) between two poses."""

    def ground_truth_answerable(self, task: Task, pose: Any) -> bool | None:
        """Ground-truth answerability, if the backend knows it (toy world only).
        Real backends return None; Study 0 then exports frames for human labels."""
        return None
