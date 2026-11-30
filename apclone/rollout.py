"""One episode of a learner in an environment."""

from __future__ import annotations

import numpy as np

from .types import Episode, Task


def rollout(env, learner, task: Task, start_pose, rng: np.random.Generator, noise_seed: int,
            keep_obs: bool = True) -> Episode:
    obs = env.reset(task, start_pose, noise_seed)
    n_renders = 1
    poses, vis, observations, actions = [obs["pose"]], [obs.get("visibility")], [], []
    if keep_obs:
        observations.append(obs)
    stopped = False
    for _ in range(env.max_steps):
        action = learner.act(obs, rng)
        if action == "stop":
            actions.append("stop")
            stopped = True
            break
        obs = env.step(action)
        n_renders += 1
        actions.append(action)
        poses.append(obs["pose"])
        vis.append(obs.get("visibility"))
        if keep_obs:
            observations.append(obs)
    return Episode(task.task_id, poses, vis, observations, actions, stopped, n_renders)
