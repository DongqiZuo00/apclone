import math

import numpy as np

from apclone.env.toy import ToyEvidenceWorld


def test_splits_are_by_scene():
    env = ToyEvidenceWorld(n_scenes=10, tasks_per_scene=3, seed=1)
    scenes = {s: {t.scene_id for t in env.tasks(s)} for s in ("train", "val", "test")}
    assert scenes["train"] and scenes["val"] and scenes["test"]
    assert not (scenes["train"] & scenes["val"]) and not (scenes["train"] & scenes["test"])
    assert not (scenes["val"] & scenes["test"])


def test_start_sees_target_but_is_not_answerable():
    env = ToyEvidenceWorld(n_scenes=6, tasks_per_scene=5, seed=2)
    for t in env.tasks("train"):
        tr = env.truth(t, t.start_pose)
        assert tr["vis"] == 1.0
        assert tr["ang"] >= 40.0
        assert not env.ground_truth_answerable(t, t.start_pose)
        assert all(env.ground_truth_answerable(t, p) for p in t.answerable_poses)


def test_kinematics_match_e3vs_step_sizes():
    env = ToyEvidenceWorld(seed=0)
    p = np.array([0.0, 0.0, 0.0])
    assert np.allclose(env.next_pose(p, "move_forward")[:2], [0.25, 0.0])
    assert math.isclose(env.next_pose(p, "turn_left")[2], math.radians(30))
    assert np.allclose(env.next_pose(p, "move_left")[:2], [0.0, 0.25], atol=1e-12)


def test_move_left_while_facing_target_reduces_positive_offset():
    env = ToyEvidenceWorld(seed=3)
    t = env.tasks("train")[0]
    psi, target = t.meta["psi"], t.meta["target"]
    pose = env._facing_pose(target, psi + math.radians(60), 0.9)
    before = env.truth(t, pose)["rel"]
    after = env.truth(t, env.next_pose(pose, "move_left"))["rel"]
    assert before > 0 and after < before


def test_render_counter_and_noise_alignment():
    env = ToyEvidenceWorld(seed=4)
    t = env.tasks("train")[0]
    o1 = env.reset(t, None, noise_seed=7)
    a = env.step("move_left")["features"].copy()
    env.reset(t, None, noise_seed=7)
    b = env.step("move_left")["features"]
    assert np.allclose(a, b)
    assert env.render_count == 4
    assert o1["features"].shape == (env.n_features,)
