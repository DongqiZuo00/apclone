# E3VS-Bench interface notes

These notes record what `apclone/env/e3vs.py` assumes about
[E3VS-Bench](https://github.com/K0uya/E3VS-BENCH). They were taken from the
repository's `main` branch (README, `e3vs/environments/{__init__,base,camera,camera_geometry,types}.py`,
`e3vs/eval/evaluator.py`, `worker.py`, `eval_with_gpt.py`, `dataset/README.md`,
`pyproject.toml`) on 2026-11-29. Re-check them against the commit you use.

## Environment

| Need | E3VS-Bench API |
| --- | --- |
| Build | `e3vs.environments.create_env({"type": "discrete_env", **config})` returns `Environment3D` |
| Config keys | `action_coordinate`, `available_actions`, `image_width`, `image_height`, `action_step_size`, `rotation_step_size`, `fov_degree`, `instance_ply`, `gs_path` (`{scene_id}` format fields) |
| Load an episode's scene + target | `reset_for_episode(target_instance_id=..., target_scene_id=...)` |
| Set the camera | `set_pose(c2w)` with a 4x4 camera-to-world matrix; does not render |
| Render | `get_observation()` returns `Observation(image, position, rotation_rpy, rotation_quaternion, c2w)` |
| Step | `step(action)` applies a move and renders; no max-step or collision check |
| Look ahead | `get_next_c2w(action)` |
| Current pose | attribute `c2w` (there is no `get_pose`) |
| Target visibility | `calculate_instance_iou()` (Open3D offscreen renderer) |

Importing `e3vs.environments` imports `gsplat`, `open3d` and `torch` at module load.

## Actions

`move_forward`, `move_backward`, `move_up`, `move_down`, `move_left`,
`move_right`, `turn_left`, `turn_right`, `look_up`, `look_down`, `stop`.
Shipped config: 0.25 m translation, 30 degree rotation, 25 steps,
512x512 images, 90 degree field of view. Unknown action names are ignored
silently by the environment. On `stop` the official evaluator takes one more
observation and a separate VQA model answers.

## Dataset

`dataset/episode_info_{train,val,test}.jsonl`, one JSON object per line with
keys `episode_index, question_type, question, answer, scene_id, instance_id,
instance_name, start_viewpoint, sampled_goal_viewpoint, goal_viewpoints,
camera_pose_info`.

* start pose: `camera_pose_info.start_viewpoint.c2w`
* answerable poses: `camera_pose_info.answerable_viewpoints.c2w` (dict id -> 4x4)
* unanswerable poses: `camera_pose_info.unanswerable_viewpoints.c2w`

## Data and dependencies

* 3DGS scenes: SceneSplat++ `scannetpp_v2_mcmc_1.5M_3dgs`; meshes from
  ScanNet++. Both are gated; request access first.
* Python 3.12, CUDA (tested with 12.8), `torch==2.9.1`, `gsplat==1.5.3`,
  `open3d==0.19.0`, `transformers==4.57.6`.
* Official judge: `eval_with_gpt.py` (OpenAI Responses API, `OPENAI_API_KEY`),
  score parsed from `Your mark: X` (1-5). Use it only for the final Study 2
  test evaluation, never inside the branching loop.
