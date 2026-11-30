import copy

import pytest

MICRO = {
    "backend": "toy",
    "seed": 0,
    "env": {"n_scenes": 6, "tasks_per_scene": 5, "obs_noise": 0.25},
    "labeler": {"noise": 0.05},
    "learner": {"lr": 0.05, "batch_size": 32},
    "budget": {"kind": "units", "amount": 600, "grad_steps": 20},
    "outcome": {"r_m": 0.35, "phi_deg": 35.0},
    "diagnostics": {"lost_k": 3, "vis_thr": 0.05},
    "splits": {"teaching_frac": 0.3},
    "probes": {"teaching": 10, "eval": 16, "test": 16},
    "pretrain": {"seeds": [0, 1], "recipes": [{"stop_weight": 0.3}, {"stop_weight": 3.0}],
                 "checkpoints": [600, 1800], "chunk_units": 600},
    "study0": {"annotation_frames": 30, "aa_snapshots": 3, "aa_seeds": 2, "pc_per_type": 2,
               "pc_lessons": ["L2", "L3"], "pc_reps": 1, "nc_snapshots": 3, "nc_reps": 1},
    "study1": {"lessons": ["L0", "L1", "L2", "L3"], "per_mode": 2, "min_per_mode": 1, "reps": 1,
               "primary_contrasts": [{"a": "L3", "b": "L2", "m1": "reached_no_stop", "m2": "never_reached"}]},
    "study2": {"seeds": 2, "rounds": 2, "init_units": 600, "oracle_seeds": 1,
               "arms": ["diagnosis", "best_fixed", "uniform", "L0_only", "lp_bandit"]},
    "study3": {"n_starts": 3, "reps": 1, "simulate": True},
    "analysis": {"alpha": 0.05, "delta_min": 0.05, "n_boot": 100, "n_perm": 200},
}


@pytest.fixture
def micro_cfg():
    return copy.deepcopy(MICRO)


@pytest.fixture
def ctx(micro_cfg, tmp_path):
    from apclone.studies.common import Context

    return Context(micro_cfg, tmp_path / "run")
