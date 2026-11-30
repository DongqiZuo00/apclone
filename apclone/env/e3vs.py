"""Adapter around E3VS-Bench (https://github.com/K0uya/E3VS-BENCH).

STATUS: UNVERIFIED. Written against the repository's ``main`` branch API
(``e3vs.environments.create_env`` -> ``Environment3D``) as documented in
docs/E3VS_INTERFACE.md. It has not been executed here: it needs an NVIDIA GPU,
gsplat 1.5.3, Open3D and the gated ScanNet++ / SceneSplat++ data.

Interface facts this adapter relies on:

* ``create_env({"type": "discrete_env", **config})`` builds ``Environment3D``;
  config keys: action_coordinate, available_actions, image_width,
  image_height, action_step_size, rotation_step_size, fov_degree,
  instance_ply, gs_path (paths use ``{scene_id}`` format fields).
* ``reset_for_episode(target_instance_id=..., target_scene_id=...)`` loads a
  scene and the target instance mesh.
* ``set_pose(c2w)`` takes a 4x4 camera-to-world matrix and does not render.
* ``get_observation()`` renders and returns an ``Observation`` with
  ``image`` (PIL) and ``c2w``.
* ``step(action)`` applies a move and renders; it does not stop at max_steps.
* ``get_next_c2w(action)`` returns the next pose without moving.
* ``calculate_instance_iou()`` gives target visibility (Open3D offscreen).
* Episodes live in ``dataset/episode_info_{train,val,test}.jsonl`` with
  ``camera_pose_info.start_viewpoint.c2w`` and
  ``camera_pose_info.answerable_viewpoints.c2w`` (dict id -> 4x4).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..types import Task
from .base import EnvBackend


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


class E3VSEnv(EnvBackend):
    def __init__(
        self,
        repo_path: str,
        env_config: dict,
        dataset_dir: str | None = None,
        max_steps: int = 25,
        compute_iou: bool = True,
    ) -> None:
        repo = Path(repo_path).resolve()
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        try:
            from e3vs.environments import create_env  # imports torch, gsplat, open3d
        except ImportError as exc:  # pragma: no cover - needs the GPU stack
            raise ImportError(
                "E3VSEnv needs the E3VS-Bench repo and its CUDA dependencies "
                "(torch, gsplat==1.5.3, open3d). See docs/RUN_ON_E3VS.md."
            ) from exc
        self._env = create_env({"type": "discrete_env", **env_config})
        available = list(env_config.get("available_actions", []))
        self.moves = [a for a in available if a != "stop"]
        self.actions = self.moves + ["stop"]
        self.max_steps = int(max_steps)
        self.compute_iou = bool(compute_iou)
        self.dataset_dir = Path(dataset_dir) if dataset_dir else repo / "dataset"
        self.render_count = 0
        self._task: Task | None = None
        self._loaded: tuple | None = None
        self._cache: dict[str, list[Task]] = {}

    # ------------------------------------------------------------------ tasks
    def tasks(self, split: str) -> list[Task]:
        if split not in self._cache:
            path = self.dataset_dir / f"episode_info_{split}.jsonl"
            tasks = []
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    info = rec["camera_pose_info"]
                    tasks.append(
                        Task(
                            task_id=f"{split}:{rec['episode_index']}",
                            scene_id=str(rec["scene_id"]),
                            question=rec["question"],
                            start_pose=np.array(info["start_viewpoint"]["c2w"], dtype=float),
                            answerable_poses=[
                                np.array(v, dtype=float) for v in info["answerable_viewpoints"]["c2w"].values()
                            ],
                            unanswerable_poses=[
                                np.array(v, dtype=float)
                                for v in info.get("unanswerable_viewpoints", {}).get("c2w", {}).values()
                            ],
                            meta={
                                "instance_id": rec["instance_id"],
                                "instance_name": rec.get("instance_name"),
                                "question_type": rec.get("question_type"),
                                "answer": rec.get("answer"),
                                "episode_index": rec["episode_index"],
                            },
                        )
                    )
            self._cache[split] = tasks
        return list(self._cache[split])

    # ------------------------------------------------------------- simulator
    def _wrap(self, obs: Any) -> dict:
        self.render_count += 1
        vis = None
        if self.compute_iou:
            try:
                vis = float(self._env.calculate_instance_iou())
            except Exception:  # pragma: no cover - depends on Open3D offscreen support
                vis = None
        assert self._task is not None
        return {
            "image": obs.image,
            "pose": np.array(obs.c2w, dtype=float),
            "visibility": vis,
            "question": self._task.question,
            "task_id": self._task.task_id,
        }

    def reset(self, task: Task, start_pose=None, noise_seed: int = 0) -> dict:
        key = (task.scene_id, task.meta["instance_id"])
        if self._loaded != key:
            self._env.reset_for_episode(target_instance_id=task.meta["instance_id"], target_scene_id=task.scene_id)
            self._loaded = key
        self._task = task
        self._env.set_pose(np.array(task.start_pose if start_pose is None else start_pose, dtype=float))
        return self._wrap(self._env.get_observation())

    def step(self, action: str) -> dict:
        if action not in self.moves:
            raise ValueError(f"step() takes a move action, got {action!r}")
        return self._wrap(self._env.step(action))

    def pose(self) -> np.ndarray:
        return np.array(self._env.c2w, dtype=float)

    def next_pose(self, pose, action: str) -> np.ndarray:
        saved = self.pose()
        self._env.set_pose(np.array(pose, dtype=float))
        nxt = np.array(self._env.get_next_c2w(action), dtype=float)
        self._env.set_pose(saved)
        return nxt

    def render_at(self, pose) -> dict:
        saved = self.pose()
        self._env.set_pose(np.array(pose, dtype=float))
        out = self._wrap(self._env.get_observation())
        self._env.set_pose(saved)
        return out

    def pose_distance(self, a, b) -> tuple[float, float]:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), rotation_angle_deg(a[:3, :3], b[:3, :3])
