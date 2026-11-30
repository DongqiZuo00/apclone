"""ToyEvidenceWorld: a CPU-only stand-in for E3VS-Bench.

It reproduces the structure that matters for the causal pipeline, not the
pixels:

* the target is in view at the start (as in E3VS, median start IoU 0.93);
* the answer is written on one face of the target, so the camera must move
  around it ("change viewpoint to get evidence", not "find the object");
* actions and step sizes follow E3VS (0.25 m translation, 30 deg turns,
  25 steps, 90 deg field of view);
* each task carries a few annotated answerable / unanswerable viewpoints,
  and success is judged geometrically against the annotated ones, exactly as
  the pipeline does on E3VS.

The policy does not see the geometry directly: it gets a small feature vector
with a noisy cue about which side of the target it is on (a proxy for the
partial view of the label a VLM would see). That noise, the 30 deg turns and
the narrow field of view produce the three failure types the study cares
about: losing the target, never reaching an evidence viewpoint, and reaching
one without stopping.
"""

from __future__ import annotations

import math

import numpy as np

from ..types import Task
from .base import EnvBackend

N_FEATURES = 11


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class ToyEvidenceWorld(EnvBackend):
    ACTIONS = [
        "move_forward",
        "move_backward",
        "move_left",
        "move_right",
        "turn_left",
        "turn_right",
        "stop",
    ]
    n_features = N_FEATURES

    def __init__(
        self,
        n_scenes: int = 12,
        tasks_per_scene: int = 10,
        split_fracs: tuple[float, float, float] = (0.6, 0.2, 0.2),
        max_steps: int = 25,
        step_m: float = 0.25,
        turn_deg: float = 30.0,
        fov_deg: float = 90.0,
        obs_noise: float = 0.25,
        bearing_noise: float = 0.15,
        action_noise: tuple[float, float] = (0.0, 0.0),
        start_offset_deg: tuple[float, float] = (45.0, 110.0),
        answer_face_deg: float = 20.0,
        answer_dist: tuple[float, float] = (0.55, 1.05),
        answer_bearing_deg: float = 30.0,
        seed: int = 0,
    ) -> None:
        self.actions = list(self.ACTIONS)
        self.moves = self.actions[:-1]
        self.max_steps = int(max_steps)
        self.step_m = float(step_m)
        self.turn = math.radians(turn_deg)
        self.half_fov = math.radians(fov_deg) / 2.0
        self.obs_noise = float(obs_noise)
        self.bearing_noise = float(bearing_noise)
        self.action_noise = (float(action_noise[0]), math.radians(float(action_noise[1])))
        self.start_offset = tuple(math.radians(x) for x in start_offset_deg)
        # The label is legible only from a narrow region in front of its face.
        # Environment ground truth and the toy labeler share this definition.
        self.answer_region = {
            "face_deg": float(answer_face_deg),
            "dist": (float(answer_dist[0]), float(answer_dist[1])),
            "bearing_deg": float(answer_bearing_deg),
        }
        self.render_count = 0
        self._tasks: dict[str, list[Task]] = {"train": [], "val": [], "test": []}
        self._by_id: dict[str, Task] = {}
        self._scene_noise: dict[str, float] = {}
        self._build(n_scenes, tasks_per_scene, split_fracs, seed)
        self._task: Task | None = None
        self._pose = np.zeros(3)
        self._noise = np.random.default_rng(0)
        self._t = 0
        self._last_turn = 0.0
        self._last_lat = 0.0

    # ------------------------------------------------------------------ tasks
    @staticmethod
    def _facing_pose(target: np.ndarray, angle: float, dist: float) -> np.ndarray:
        pos = target + dist * np.array([math.cos(angle), math.sin(angle)])
        return np.array([pos[0], pos[1], wrap_angle(angle + math.pi)])

    def _build(self, n_scenes, tasks_per_scene, split_fracs, seed) -> None:
        rng = np.random.default_rng(seed)
        order = rng.permutation(n_scenes)
        n_train = max(1, int(round(split_fracs[0] * n_scenes)))
        n_val = max(1, int(round(split_fracs[1] * n_scenes)))
        for rank, s in enumerate(order):
            split = "train" if rank < n_train else ("val" if rank < n_train + n_val else "test")
            scene = f"toy{s:03d}"
            self._scene_noise[scene] = float(rng.uniform(0.7, 1.3))
            for k in range(tasks_per_scene):
                target = rng.uniform(-2.0, 2.0, size=2)
                psi = float(rng.uniform(-math.pi, math.pi))  # label-face normal
                side = 1.0 if rng.random() < 0.5 else -1.0
                delta = side * float(rng.uniform(*self.start_offset))
                dist = float(rng.uniform(0.8, 1.1))
                start = self._facing_pose(target, psi + delta, dist)
                start[2] = wrap_angle(start[2] + math.radians(float(rng.uniform(-10, 10))))
                face = self.answer_region["face_deg"]
                d_lo, d_hi = self.answer_region["dist"]
                answerable = [  # annotated viewpoints tile the legible region
                    self._facing_pose(target, psi + math.radians(o), r)
                    for r in (d_lo + 0.25 * (d_hi - d_lo), d_lo + 0.75 * (d_hi - d_lo))
                    for o in np.linspace(-0.8 * face, 0.8 * face, 5)
                ]
                unanswerable = [
                    self._facing_pose(target, psi + math.radians(o), 0.9) for o in (70, -70, 110, -110, 160, -160)
                ]
                task = Task(
                    task_id=f"{scene}/q{k:02d}",
                    scene_id=scene,
                    question=f"What is written on the labelled face of object {k} in {scene}?",
                    start_pose=start,
                    answerable_poses=answerable,
                    unanswerable_poses=unanswerable,
                    meta={"target": target, "psi": psi},
                )
                self._tasks[split].append(task)
                self._by_id[task.task_id] = task

    def tasks(self, split: str) -> list[Task]:
        return list(self._tasks[split])

    def task(self, task_id: str) -> Task:
        return self._by_id[task_id]

    # -------------------------------------------------------------- geometry
    def truth(self, task: Task, pose: np.ndarray) -> dict:
        target = task.meta["target"]
        pos = pose[:2]
        vec = target - pos
        dist = float(math.hypot(vec[0], vec[1]))
        bearing = wrap_angle(math.atan2(vec[1], vec[0]) - pose[2])  # >0: target on the left
        vis = 1.0 if (abs(bearing) <= self.half_fov and 0.15 <= dist <= 2.5) else 0.0
        iou = vis * max(0.0, 1.0 - abs(bearing) / self.half_fov) ** 0.5
        rel = wrap_angle(math.atan2(pos[1] - target[1], pos[0] - target[0]) - task.meta["psi"])
        return {
            "dist": dist,
            "bearing": bearing,
            "vis": vis,
            "iou": iou,
            "rel": rel,
            "ang": math.degrees(abs(rel)),
        }

    def ground_truth_answerable(self, task: Task, pose: np.ndarray) -> bool:
        tr = self.truth(task, pose)
        reg = self.answer_region
        return bool(
            tr["vis"] > 0
            and tr["ang"] <= reg["face_deg"]
            and reg["dist"][0] <= tr["dist"] <= reg["dist"][1]
            and math.degrees(abs(tr["bearing"])) <= reg["bearing_deg"]
        )

    def next_pose(self, pose: np.ndarray, action: str) -> np.ndarray:
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        s = self.step_m
        if action == "move_forward":
            x, y = x + s * math.cos(yaw), y + s * math.sin(yaw)
        elif action == "move_backward":
            x, y = x - s * math.cos(yaw), y - s * math.sin(yaw)
        elif action == "move_left":
            x, y = x + s * math.cos(yaw + math.pi / 2), y + s * math.sin(yaw + math.pi / 2)
        elif action == "move_right":
            x, y = x + s * math.cos(yaw - math.pi / 2), y + s * math.sin(yaw - math.pi / 2)
        elif action == "turn_left":
            yaw = wrap_angle(yaw + self.turn)
        elif action == "turn_right":
            yaw = wrap_angle(yaw - self.turn)
        else:
            raise ValueError(f"unknown move action {action!r}")
        return np.array([x, y, yaw])

    def pose_distance(self, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        d = float(math.hypot(a[0] - b[0], a[1] - b[1]))
        r = math.degrees(abs(wrap_angle(float(a[2]) - float(b[2]))))
        return d, r

    # ------------------------------------------------------------ simulation
    def reset(self, task: Task, start_pose=None, noise_seed: int = 0) -> dict:
        self._task = task
        self._pose = np.array(task.start_pose if start_pose is None else start_pose, dtype=float)
        self._noise = np.random.default_rng(noise_seed)
        self._t = 0
        self._last_turn = 0.0
        self._last_lat = 0.0
        return self._observe()

    def step(self, action: str) -> dict:
        if action not in self.moves:
            raise ValueError(f"step() takes a move action, got {action!r}")
        pose = self.next_pose(self._pose, action)
        # Execution noise is always drawn so the random stream stays aligned
        # across branches (common random numbers).
        dn = self._noise.normal(0.0, 1.0, size=3)
        pose[0] += self.action_noise[0] * dn[0]
        pose[1] += self.action_noise[0] * dn[1]
        pose[2] = wrap_angle(pose[2] + self.action_noise[1] * dn[2])
        self._pose = pose
        self._t += 1
        if action == "turn_left":
            self._last_turn = 1.0
        elif action == "turn_right":
            self._last_turn = -1.0
        elif action == "move_left":
            self._last_lat = 1.0
        elif action == "move_right":
            self._last_lat = -1.0
        return self._observe()

    def pose(self) -> np.ndarray:
        return self._pose.copy()

    def _observe(self) -> dict:
        assert self._task is not None, "reset() first"
        self.render_count += 1
        tr = self.truth(self._task, self._pose)
        scene = self._scene_noise[self._task.scene_id]
        n_rel, n_b = self._noise.normal(size=2)  # always drawn (CRN)
        rel_obs = tr["rel"] + self.obs_noise * scene * n_rel
        v = tr["vis"]
        b = tr["bearing"] + self.bearing_noise * scene * n_b
        feats = np.array(
            [
                1.0,
                v,
                v * math.sin(b),
                v * (tr["dist"] - 0.85),
                v * math.sin(rel_obs),
                v * math.cos(rel_obs),
                v * abs(math.sin(b)),
                1.0 - v,
                self._last_turn,
                self._last_lat,
                self._t / self.max_steps,
            ]
        )
        return {
            "features": feats,
            "pose": self._pose.copy(),
            "visibility": tr["iou"],
            "truth": tr,
            "question": self._task.question,
            "task_id": self._task.task_id,
        }

    def render_at(self, pose: np.ndarray) -> dict:
        assert self._task is not None, "reset() first"
        self.render_count += 1
        pose = np.asarray(pose, dtype=float)
        tr = self.truth(self._task, pose)
        return {
            "features": None,
            "pose": pose.copy(),
            "visibility": tr["iou"],
            "truth": tr,
            "question": self._task.question,
            "task_id": self._task.task_id,
        }
