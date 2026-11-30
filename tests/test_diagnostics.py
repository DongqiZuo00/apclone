import math

import numpy as np

from apclone.diagnostics import classify_episode
from apclone.env.toy import ToyEvidenceWorld
from apclone.outcome import OutcomeSpec
from apclone.types import Episode

SPEC = OutcomeSpec()


def _ep(poses, vis):
    return Episode("t", poses, vis, [], [], True, len(poses))


def _setup():
    env = ToyEvidenceWorld(seed=5)
    t = env.tasks("train")[0]
    far = env._facing_pose(t.meta["target"], t.meta["psi"] + math.radians(90), 0.9)
    good = t.answerable_poses[1]
    return env, t, far, good


def test_success():
    env, t, far, good = _setup()
    assert classify_episode(env, t, _ep([far, good], [1, 1]), SPEC) == "success"


def test_reached_no_stop():
    env, t, far, good = _setup()
    assert classify_episode(env, t, _ep([far, good, far], [1, 1, 1]), SPEC) == "reached_no_stop"


def test_lost_target():
    env, t, far, good = _setup()
    assert classify_episode(env, t, _ep([far] * 5, [1, 0, 0, 0, 1]), SPEC, lost_k=3) == "lost_target"
    assert classify_episode(env, t, _ep([far] * 5, [1, 0, 0, 1, 1]), SPEC, lost_k=3) == "never_reached"


def test_never_reached():
    env, t, far, good = _setup()
    assert classify_episode(env, t, _ep([far, far], [1, 1]), SPEC) == "never_reached"
