"""Lesson-allocation rules compared in Study 2.

All teachers see the same per-round diagnosis (its cost is paid by every
arm), so budgets are equal by construction. Oracle greedy lives in
studies/study2.py because it needs branching, not just a choice.
"""

from __future__ import annotations

import math

import numpy as np


class Teacher:
    name = "teacher"

    def choose(self, diag: dict, round_idx: int, rng: np.random.Generator) -> str:
        raise NotImplementedError

    def feedback(self, lesson: str, before: dict, after: dict) -> None:
        pass


class FixedTeacher(Teacher):
    def __init__(self, lesson: str, name: str = "fixed") -> None:
        self.lesson, self.name = lesson, name

    def choose(self, diag, round_idx, rng):
        return self.lesson


class CycleTeacher(Teacher):
    """Uniform mixture: every lesson equally often, in a fixed cycle."""

    def __init__(self, lessons: list[str], name: str = "uniform") -> None:
        self.lessons, self.name = list(lessons), name

    def choose(self, diag, round_idx, rng):
        return self.lessons[round_idx % len(self.lessons)]


class DiagnosisTeacher(Teacher):
    """Myopic rule: lesson with the largest estimated effect for the diagnosed mode."""

    def __init__(self, mode_to_lesson: dict, default: str, name: str = "diagnosis") -> None:
        self.mode_to_lesson, self.default, self.name = dict(mode_to_lesson), default, name

    def choose(self, diag, round_idx, rng):
        return self.mode_to_lesson.get(diag.get("mode"), self.default)


class LPBanditTeacher(Teacher):
    """Exp3 on absolute learning progress in teaching-probe success (Graves et al. 2017 style).
    Sees only success rates, never the failure profile: the H2/H3 comparator."""

    def __init__(self, lessons: list[str], gamma: float = 0.2, scale: float = 0.2, name: str = "lp_bandit") -> None:
        self.lessons, self.gamma, self.scale, self.name = list(lessons), float(gamma), float(scale), name
        self.log_w = np.zeros(len(self.lessons))
        self._last_p = None

    def _probs(self) -> np.ndarray:
        w = np.exp(self.log_w - self.log_w.max())
        return (1 - self.gamma) * w / w.sum() + self.gamma / len(self.lessons)

    def choose(self, diag, round_idx, rng):
        p = self._probs()
        self._last_p = p
        return self.lessons[int(rng.choice(len(self.lessons), p=p))]

    def feedback(self, lesson, before, after):
        i = self.lessons.index(lesson)
        reward = min(1.0, abs(after["success_rate"] - before["success_rate"]) / self.scale)
        p = self._last_p if self._last_p is not None else self._probs()
        self.log_w[i] += self.gamma * reward / (p[i] * len(self.lessons))
        if not math.isfinite(self.log_w[i]):
            self.log_w[i] = 0.0
