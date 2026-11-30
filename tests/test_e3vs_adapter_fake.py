"""The E3VS adapter against a fake ``e3vs`` package that mimics the documented
API (docs/E3VS_INTERFACE.md). This checks the adapter's own logic: dataset
parsing, pose save/restore around look-ahead and off-pose renders, action
filtering and pose distances. It does not check the real renderer."""

import json
import math
import sys
import textwrap

import numpy as np
import pytest

FAKE_ENV = textwrap.dedent(
    """
    import numpy as np
    from dataclasses import dataclass

    @dataclass
    class Observation:
        image: object
        c2w: np.ndarray

    class FakeEnv:
        def __init__(self, config):
            self.config = config
            self.c2w = np.eye(4)
            self.loaded = []
            self.renders = 0
        def reset_for_episode(self, target_instance_id=None, target_scene_id=None):
            self.loaded.append((target_scene_id, target_instance_id))
        def set_pose(self, c2w):
            c2w = np.asarray(c2w, dtype=float)
            if c2w.shape != (4, 4):
                raise ValueError("bad shape")
            self.c2w = c2w.copy()
        def get_observation(self):
            self.renders += 1
            return Observation(image="img", c2w=self.c2w.copy())
        def get_next_c2w(self, action):
            nxt = self.c2w.copy()
            if action == "move_forward":
                nxt[:3, 3] += nxt[:3, 2] * 0.25
            return nxt
        def step(self, action):
            self.c2w = self.get_next_c2w(action)
            return self.get_observation()
        def calculate_instance_iou(self, save_dir=None):
            return 0.5

    def create_env(config):
        assert config["type"] == "discrete_env"
        return FakeEnv(config)
    """
)


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    pkg = tmp_path / "repo" / "e3vs" / "environments"
    pkg.mkdir(parents=True)
    (tmp_path / "repo" / "e3vs" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text(FAKE_ENV)
    ds = tmp_path / "repo" / "dataset"
    ds.mkdir()
    pose = np.eye(4)
    goal = np.eye(4)
    goal[:3, 3] = [1.0, 0.0, 0.0]
    rec = {
        "episode_index": 7, "question_type": "text", "question": "What is written?", "answer": "A",
        "scene_id": "abc123", "instance_id": 42, "instance_name": "box", "start_viewpoint": 3,
        "sampled_goal_viewpoint": 21, "goal_viewpoints": ["21"],
        "camera_pose_info": {
            "answerable_viewpoints": {"viewpoints": ["21"], "c2w": {"21": goal.tolist()}},
            "unanswerable_viewpoints": {"viewpoints": ["03"], "c2w": {"03": pose.tolist()}},
            "start_viewpoint": {"base_viewpoint": 3, "num_random_backstep": 0, "c2w": pose.tolist(), "iou_score": 0.9},
        },
    }
    (ds / "episode_info_train.jsonl").write_text(json.dumps(rec) + "\n")
    for m in [m for m in sys.modules if m == "e3vs" or m.startswith("e3vs.")]:
        monkeypatch.delitem(sys.modules, m)
    yield tmp_path / "repo"
    for m in [m for m in sys.modules if m == "e3vs" or m.startswith("e3vs.")]:
        monkeypatch.delitem(sys.modules, m)


def test_adapter_round_trip(fake_repo):
    from apclone.env.e3vs import E3VSEnv

    env = E3VSEnv(str(fake_repo), {"available_actions": ["move_forward", "turn_left", "stop"]})
    assert env.moves == ["move_forward", "turn_left"] and env.actions[-1] == "stop"
    (task,) = env.tasks("train")
    assert task.task_id == "train:7" and task.scene_id == "abc123" and task.meta["instance_id"] == 42
    assert len(task.answerable_poses) == 1 and task.answerable_poses[0][0, 3] == 1.0

    obs = env.reset(task, None, noise_seed=0)
    assert obs["visibility"] == 0.5 and obs["question"] == "What is written?"
    start = env.pose()
    ahead = env.next_pose(start, "move_forward")
    assert np.allclose(env.pose(), start)  # look-ahead restores the pose
    assert math.isclose(ahead[2, 3], 0.25)
    env.render_at(ahead)
    assert np.allclose(env.pose(), start)  # off-pose render restores the pose
    env.step("move_forward")
    assert math.isclose(env.pose()[2, 3], 0.25)
    d, r = env.pose_distance(start, task.answerable_poses[0])
    assert math.isclose(d, 1.0) and math.isclose(r, 0.0, abs_tol=1e-6)
    env.reset(task, None, 0)
    assert env._env.loaded == [("abc123", 42)]  # same scene/instance is not reloaded
