"""Frozen labelers and lookahead relabelling (RFL-style, re-implemented).

A labeler is used ONLY to create training labels. Outcomes are always judged
by the geometric proxy in ``outcome.py`` (or by humans / the official judge),
never by the labeler, so the training signal and the yardstick stay apart.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .types import Task


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Labeler(ABC):
    @abstractmethod
    def answerability(self, obs: dict, task: Task, rng: np.random.Generator) -> float:
        """Probability-like score that the question is answerable from obs."""

    @abstractmethod
    def progress(self, obs: dict, task: Task, rng: np.random.Generator) -> float:
        """Score of a candidate next view; higher is better."""


class ToyLabeler(Labeler):
    """Noisy geometric labeler for the toy world (stands in for a frozen VLM probe)."""

    def __init__(self, noise: float = 0.05, fov_deg: float = 90.0, region: dict | None = None) -> None:
        self.noise = float(noise)
        self.half_fov = math.radians(fov_deg) / 2.0
        self.region = region or {"face_deg": 20.0, "dist": (0.55, 1.05), "bearing_deg": 30.0}

    def soft_answerable(self, tr: dict) -> float:
        if tr["vis"] <= 0:
            return 0.0
        reg = self.region
        b = math.degrees(abs(tr["bearing"]))
        return (
            _sig((reg["face_deg"] - tr["ang"]) / 4.0)
            * _sig((reg["bearing_deg"] - b) / 5.0)
            * _sig((reg["dist"][1] - tr["dist"]) / 0.06)
            * _sig((tr["dist"] - reg["dist"][0]) / 0.06)
        )

    def answerability(self, obs, task, rng) -> float:
        return float(np.clip(self.soft_answerable(obs["truth"]) + rng.normal(0.0, self.noise), 0.0, 1.0))

    def progress(self, obs, task, rng) -> float:
        tr = obs["truth"]
        v = tr["vis"]
        centred = max(0.0, 1.0 - abs(tr["bearing"]) / self.half_fov)
        value = (
            v * (1.0 - tr["ang"] / 180.0)
            + 0.1 * v * centred
            - 0.3 * abs(tr["dist"] - 0.85)
            + 0.5 * self.soft_answerable(tr)
        )
        return float(value + rng.normal(0.0, self.noise / 2.0))


class VLMAnswerabilityLabeler(Labeler):  # pragma: no cover - needs a GPU stack
    """Frozen VLM probe: P("Yes") to "can the question be answered from this image?".

    UNVERIFIED SCAFFOLD; adapt the prompt / processor call to the backbone.
    Use a different model family from the policy backbone and from any
    secondary outcome probe.
    """

    def __init__(self, model_name: str, visibility_weight: float = 0.3, device: str = "cuda", dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(model_name, torch_dtype=getattr(torch, dtype)).to(device)
        self.model.eval()
        self.device = device
        self.visibility_weight = float(visibility_weight)
        tok = self.processor.tokenizer
        self.yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        self.no_id = tok.encode("No", add_special_tokens=False)[0]

    def answerability(self, obs, task, rng) -> float:
        text = (
            f"Question: {task.question}\nCan this question be answered from this image alone? "
            "Answer Yes or No."
        )
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[obs["image"]], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0, -1, [self.yes_id, self.no_id]].float()
        return float(self.torch.softmax(logits, -1)[0])

    def progress(self, obs, task, rng) -> float:
        vis = obs.get("visibility") or 0.0
        return self.answerability(obs, task, rng) + self.visibility_weight * float(vis)


@dataclass
class LabelResult:
    y_move: np.ndarray | None
    y_stop: float
    renders: int
    queries: int


def label_cost(n_moves: int, full: bool) -> int:
    """Budget units of labelling one visited state: one unit per rendered
    candidate view and one per labeler query."""
    return (n_moves + n_moves + 1) if full else 1


def label_state(env, labeler: Labeler, task: Task, obs: dict, rng: np.random.Generator,
                full: bool, temperature: float = 0.03, stop_threshold: float = 0.5,
                mask_moves_at_evidence: bool = True) -> LabelResult:
    """Label a visited state.

    Stop label: labeler answerability of the current (already rendered) view.
    Move labels (``full=True``): render every candidate next view, score it
    with ``labeler.progress`` and turn the scores into a soft target. Where the
    stop label is 1 the correct action is STOP, so no move target is given
    (``mask_moves_at_evidence``); the move head then has no reason to hover at
    the evidence pose, and stopping has to be learned by the stop head.
    """
    y_stop = 1.0 if labeler.answerability(obs, task, rng) >= stop_threshold else 0.0
    if not full or (mask_moves_at_evidence and y_stop == 1.0):
        return LabelResult(None, y_stop, renders=0, queries=1)
    pose = obs["pose"]
    scores = np.array([labeler.progress(env.render_at(env.next_pose(pose, a)), task, rng) for a in env.moves])
    return LabelResult(_softmax(scores / temperature), y_stop, renders=len(env.moves), queries=len(env.moves) + 1)
