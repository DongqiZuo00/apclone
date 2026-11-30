"""Learner contract.

A learner is a policy plus its optimiser. Branching never deep-copies a live
model: it calls ``snapshot()`` once, then ``restore()`` before each branch.
That works the same for a 1 kB linear policy and an 8B VLM with LoRA, whose
snapshot is the LoRA weights, the optimiser state and the RNG state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class LabeledData:
    """Supervision collected by a lesson. ``y_move`` is a distribution over
    move actions or None; ``y_stop`` is 0/1 or None (masked out)."""

    def __init__(self) -> None:
        self.x: list[Any] = []
        self.y_move: list[np.ndarray | None] = []
        self.y_stop: list[float | None] = []

    def add(self, x: Any, y_move: np.ndarray | None, y_stop: float | None) -> None:
        self.x.append(x)
        self.y_move.append(y_move)
        self.y_stop.append(y_stop)

    def __len__(self) -> int:
        return len(self.x)


class Learner(ABC):
    moves: list[str]

    @abstractmethod
    def act(self, obs: dict, rng: np.random.Generator) -> str:
        """Return a move action name or "stop". Must draw a fixed number of
        random numbers per call so branches stay aligned (CRN)."""

    @abstractmethod
    def featurize(self, obs: dict) -> Any:
        """What a labelled example stores for this observation."""

    @abstractmethod
    def fit(self, data: LabeledData, grad_steps: int, rng: np.random.Generator) -> dict:
        """Run exactly ``grad_steps`` optimiser steps on ``data``."""

    @abstractmethod
    def snapshot(self) -> Any:
        """Full state: parameters, optimiser state, anything that affects updates."""

    @abstractmethod
    def restore(self, state: Any) -> None:
        """Load a state produced by ``snapshot()`` (independent copy)."""
